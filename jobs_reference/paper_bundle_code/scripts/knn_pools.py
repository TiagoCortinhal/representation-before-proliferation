#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Mutual k-NN and CKNNA under four candidate POOLS. Enrichment over chance is the primary column.

Restricting the pool beats excluding neighbours: if every candidate shares the scanner, the scanner
cannot be what the encoders agree about, because it is held constant by construction. Excluding
cross-scanner neighbours instead leaves open that the encoders agree by failing across scanners in
the same way.

Four pools, with **same-patient frames barred in all four** -- not optional in 2 to 4, because a
patient's frames all share a scanner and a plane, so restricting the pool CONCENTRATES siblings
rather than diluting them, and condition 4 would otherwise mostly measure near-duplicate matching:

``unrestricted``        every frame is a candidate
``within_scanner``      candidates share the row's scanner
``within_plane``        candidates share the row's plane
``within_scanner_plane``candidates share both

**Chance is k divided by the POOL, never by 12,058, and this is what makes the comparison legal.**
Within a scanner the pool is a few thousand; within a scanner and plane a few hundred, so at k = 49
chance can be ~0.07 rather than ~0.004. Raw values therefore rise sharply under restriction while
meaning less. Enrichment = raw / chance is reported as the primary column, computed PER CELL with
that cell's own pool and its own sibling counts, with raw beside it. **A table comparing raw values
across conditions would be wrong in a way that looks like a finding**, so the printed summary leads
with enrichment and labels the raw column as not cross-comparable.

Chance per cell is `mean_i k / (m - 1 - s_i)` over the cell's rows, with `m` the cell size and `s_i`
the row's same-patient count inside that cell -- averaged over rows rather than taken at the mean
pool size, because the pools are uneven and 1/x is convex.

**k is capped per cell, never silently.** A cell supports k only if every row has k admissible
candidates, so `k_cell = min_i (m - 1 - s_i)` and the effective k is `min(k, k_cell)`. Scanner-by-
plane cells are very uneven -- Voluson E6 holds 1,945 of the 2,677 brain frames -- so capping keeps
the condition alive where dropping it would lose the comparison. Every cap and every dropped cell
is listed in the output with its reason.

Cells are aggregated FRAME-WEIGHTED, so a 1,945-frame cell counts for more than a 40-frame one.
Per-cell values are retained in the JSON.

**CKNNA has no analytic chance and is not enrichment-normalised.** Mutual k-NN is a fraction of k,
so k/pool is its exact chance rate. CKNNA is a normalised HSIC over the intersected neighbour masks
with no closed-form null, so it is reported RAW with the same cross-condition caveat and no
enrichment column invented for it. Measures are Huh et al. 2024, vendored and validated to 5.6e-17.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.matched_floor import MatchedFloor
from representation_analysis.space import ReleaseSpace

KS = (1, 3, 11, 27, 49)
SPACES = ("pc150_unwhitened", "pc150_whitened")
FULL_WIDTH_SENTINEL = 10 ** 9


def top_k_local(gram: np.ndarray, k: int, barred: list) -> np.ndarray:
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    for row, columns in enumerate(barred):
        work[row, columns] = -np.inf
    return np.argsort(-work, axis=1, kind="stable")[:, :k]


def shared_support(first: np.ndarray, second: np.ndarray, k: int) -> tuple:
    rows_out, cols_out = [], []
    left = np.sort(first[:, :k], axis=1)
    right = np.sort(second[:, :k], axis=1)
    for row in range(first.shape[0]):
        common = np.intersect1d(left[row], right[row], assume_unique=True)
        if len(common):
            rows_out.append(np.full(len(common), row, dtype=np.int64))
            cols_out.append(common.astype(np.int64))
    if not rows_out:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(rows_out), np.concatenate(cols_out)


def transpose_in_support(rows: np.ndarray, cols: np.ndarray, n: int) -> np.ndarray:
    linear = rows.astype(np.int64) * n + cols
    sorted_linear = np.sort(linear, kind="stable")
    transposed = cols.astype(np.int64) * n + rows
    position = np.clip(np.searchsorted(sorted_linear, transposed), 0, len(sorted_linear) - 1)
    return sorted_linear[position] == transposed


def sparse_hsic(values_left, values_right, rows, cols, n, symmetric) -> float:
    if len(rows) == 0 or n < 4:
        return 0.0
    total_left, total_right = float(values_left.sum()), float(values_right.sum())
    elementwise = float(np.dot(values_left[symmetric], values_right[symmetric]))
    col_left = np.zeros(n)
    np.add.at(col_left, cols, values_left)
    row_right = np.zeros(n)
    np.add.at(row_right, rows, values_right)
    return ((elementwise + total_left * total_right / ((n - 1) * (n - 2))
             - 2.0 * float(np.dot(col_left, row_right)) / (n - 2)) / (n * (n - 3)))


def cknna_local(gram_a, gram_b, knn_a, knn_b, k) -> float:
    n = gram_a.shape[0]

    def term(first_gram, second_gram, first_knn, second_knn):
        rows, cols = shared_support(first_knn, second_knn, k)
        return sparse_hsic(first_gram[rows, cols], second_gram[rows, cols], rows, cols, n,
                           transpose_in_support(rows, cols, n))

    cross = term(gram_a, gram_b, knn_a, knn_b)
    left = term(gram_a, gram_a, knn_a, knn_a)
    right = term(gram_b, gram_b, knn_b, knn_b)
    denominator = np.sqrt(left * right)
    return float(cross / (denominator + 1e-6)) if denominator > 0 else float("nan")


def mutual_knn_local(knn_a, knn_b, k) -> float:
    left = np.sort(knn_a[:, :k], axis=1)
    right = np.sort(knn_b[:, :k], axis=1)
    shared = sum(len(np.intersect1d(left[r], right[r], assume_unique=True))
                 for r in range(len(left)))
    return float(shared) / (len(left) * k)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ks", type=int, nargs="*", default=list(KS))
    ap.add_argument("--spaces", nargs="*", default=list(SPACES))
    ap.add_argument("--conditions", nargs="*",
                    default=["unrestricted", "within_scanner", "within_plane",
                             "within_scanner_plane"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    keep = np.asarray(cohort.keep)
    stored = np.load(config.paths.data / "fp_emb" / "fp_labels.npz", allow_pickle=True)
    patient = np.asarray(stored["patient"])[keep]
    machine = np.asarray(stored["machine"])[keep].astype(int)
    plane = np.asarray(stored["plane"])[keep].astype(int)
    machine_names = [str(x) for x in stored["mach_names"]]
    plane_names = [str(x) for x in stored["plane_names"]]
    floor = MatchedFloor(config)
    cache = Path(args.cache)
    n_total = int(keep.sum())

    encoders = sorted(floor.table)
    missing = [e for e in encoders if not (cache / ("E_%s.npy" % e)).exists()]
    if missing:
        raise SystemExit("REFUSING: no cache for %s" % missing)
    pairs = list(itertools.combinations(encoders, 2))
    same_arch = {p for p in pairs if floor.table[p[0]] == floor.table[p[1]]}

    def cells_for(condition: str) -> dict:
        if condition == "unrestricted":
            return {"all": np.arange(n_total)}
        if condition == "within_scanner":
            return {machine_names[v]: np.flatnonzero(machine == v) for v in np.unique(machine)}
        if condition == "within_plane":
            return {plane_names[v]: np.flatnonzero(plane == v) for v in np.unique(plane)}
        return {"%s|%s" % (machine_names[a], plane_names[b]):
                np.flatnonzero((machine == a) & (plane == b))
                for a in np.unique(machine) for b in np.unique(plane)
                if ((machine == a) & (plane == b)).any()}

    record = {"design": __doc__, "ks": list(args.ks), "n_rows": n_total,
              "scanners": {machine_names[v]: int((machine == v).sum())
                           for v in np.unique(machine)},
              "planes": {plane_names[v]: int((plane == v).sum()) for v in np.unique(plane)},
              "measure_source": "Huh et al. 2024 metrics.py, vendored; validated to 5.6e-17",
              "cknna_note": "CKNNA has no analytic chance rate, carries NO enrichment column, and is reported RAW PER CONDITION ONLY -- no cross-condition statement is licensed until the per-condition permutation calibration lands",
              "spaces": {}}

    # Cell geometry, independent of space: pool sizes, sibling counts, k caps, drops.
    geometry = {}
    for condition in args.conditions:
        geometry[condition] = {}
        for label, rows in cells_for(condition).items():
            member = {index: position for position, index in enumerate(rows)}
            local_siblings = []
            groups: dict = {}
            for index in rows:
                groups.setdefault(patient[index], []).append(member[index])
            for index in rows:
                family = groups[patient[index]]
                local_siblings.append(np.array([j for j in family if j != member[index]],
                                               dtype=np.int64))
            counts = np.array([len(s) for s in local_siblings])
            usable = (len(rows) - 1) - counts
            geometry[condition][label] = {
                "rows": rows, "siblings": local_siblings,
                "size": int(len(rows)), "min_usable": int(usable.min()) if len(rows) else 0,
                "mean_usable": float(usable.mean()) if len(rows) else 0.0,
            }
        print("\ncondition %s: %d cells" % (condition, len(geometry[condition])), flush=True)
        print("  %-28s %8s %12s %12s" % ("cell", "size", "min usable", "mean usable"), flush=True)
        for label, info in sorted(geometry[condition].items(),
                                  key=lambda kv: -kv[1]["size"]):
            print("  %-28s %8d %12d %12.1f"
                  % (label, info["size"], info["min_usable"], info["mean_usable"]), flush=True)

    record["cell_geometry"] = {
        condition: {label: {"size": info["size"], "min_usable": info["min_usable"],
                            "mean_usable": info["mean_usable"]}
                    for label, info in cells.items()}
        for condition, cells in geometry.items()}

    caps, drops = [], []

    for space in args.spaces:
        whitened = space.endswith("whitened") and not space.endswith("unwhitened")
        full = space.startswith("full")
        builder = ReleaseSpace(config, width=FULL_WIDTH_SENTINEL if full else 150,
                               prescale="standardise")
        print("\n================ %s" % space, flush=True)
        matrices = {}
        for name in encoders:
            block = np.load(cache / ("E_%s.npy" % name))
            built = builder.build(name, block[keep] if len(block) == len(keep) else block)
            matrices[name] = np.ascontiguousarray(
                built.whitened if whitened else built.unwhitened, dtype=np.float64)
            del block, built
        print("  %d spaces built, width %d" % (len(matrices), matrices[encoders[0]].shape[1]),
              flush=True)
        space_entry = {"conditions": {}}

        for condition in args.conditions:
            cond_entry = {"cells": {}, "aggregate": {}}
            for label, info in geometry[condition].items():
                rows, siblings, size = info["rows"], info["siblings"], info["size"]
                if info["min_usable"] < 1 or size < 5:
                    drops.append({"space": space, "condition": condition, "cell": label,
                                  "size": size, "min_usable": info["min_usable"],
                                  "reason": "a row has no admissible candidate once its siblings "
                                            "are barred" if info["min_usable"] < 1
                                            else "fewer than 5 frames"})
                    continue
                grams, knn = {}, {}
                effective = {k: min(k, info["min_usable"]) for k in args.ks}
                for k, k_eff in effective.items():
                    if k_eff < k:
                        caps.append({"space": space, "condition": condition, "cell": label,
                                     "k_requested": k, "k_used": k_eff, "size": size,
                                     "min_usable": info["min_usable"]})
                top = max(effective.values())
                for name in encoders:
                    local = matrices[name][rows]
                    grams[name] = local @ local.T
                    knn[name] = top_k_local(grams[name], top, siblings)

                cell_out = {"size": size, "ks": {}}
                for k in args.ks:
                    k_eff = effective[k]
                    usable = (size - 1) - np.array([len(s) for s in siblings])
                    chance = float(np.mean(k_eff / usable))
                    mk_cross, mk_same, ck_cross, ck_same = [], [], [], []
                    for left, right in pairs:
                        mk = mutual_knn_local(knn[left], knn[right], k_eff)
                        ck = (cknna_local(grams[left], grams[right], knn[left], knn[right], k_eff)
                              if k_eff >= 2 else None)
                        if (left, right) in same_arch:
                            mk_same.append(mk)
                            if ck is not None:
                                ck_same.append(ck)
                        else:
                            mk_cross.append(mk)
                            if ck is not None:
                                ck_cross.append(ck)
                    cell_out["ks"][str(k)] = {
                        "k_used": k_eff, "chance": chance,
                        "mutual_knn_cross_raw": float(np.mean(mk_cross)),
                        "mutual_knn_cross_enrichment": float(np.mean(mk_cross) / chance),
                        "mutual_knn_same_raw": float(np.mean(mk_same)),
                        "mutual_knn_same_enrichment": float(np.mean(mk_same) / chance),
                        "cknna_cross_raw": float(np.mean(ck_cross)) if ck_cross else None,
                        "cknna_same_raw": float(np.mean(ck_same)) if ck_same else None,
                    }
                cond_entry["cells"][label] = cell_out
                del grams, knn
                gc.collect()

            # Frame-weighted aggregate over cells.
            for k in args.ks:
                weights, bucket = [], {"mutual_knn_cross_enrichment": [],
                                       "mutual_knn_same_enrichment": [],
                                       "mutual_knn_cross_raw": [], "mutual_knn_same_raw": [],
                                       "cknna_cross_raw": [], "cknna_same_raw": [],
                                       "chance": []}
                for label, cell in cond_entry["cells"].items():
                    entry = cell["ks"][str(k)]
                    weights.append(cell["size"])
                    for field in bucket:
                        bucket[field].append(entry[field])
                if not weights:
                    continue
                weight = np.asarray(weights, dtype=np.float64)
                aggregate = {"n_cells": len(weights), "frames": int(weight.sum()),
                             "k_used_min": min(cell["ks"][str(k)]["k_used"]
                                               for cell in cond_entry["cells"].values()),
                             "k_used_max": max(cell["ks"][str(k)]["k_used"]
                                               for cell in cond_entry["cells"].values())}
                for field, values in bucket.items():
                    usable = [(w, v) for w, v in zip(weight, values) if v is not None]
                    aggregate[field] = (float(sum(w * v for w, v in usable)
                                              / sum(w for w, _ in usable))
                                        if usable else None)
                # TWO enrichment definitions, both reported, because they differ by 1.8x under
                # restriction and agree exactly when there is one cell.
                #
                #   ratio_of_means  = (frame-weighted mean raw) / (frame-weighted mean chance)
                #   mean_of_ratios  = frame-weighted mean of the per-cell ratios
                #
                # `mean_of_ratios` is NOT a frame-weighted enrichment: chance_c is proportional to
                # 1/m_c, so weighting raw_c/chance_c by m_c weights each cell by m_c SQUARED and
                # lets one large cell carry the result. The headline uses ratio_of_means, which is
                # also what the single-cell unrestricted condition already computes.
                for block_name in ("cross", "same"):
                    raws = [(w, v) for w, v in zip(
                        weight, bucket["mutual_knn_%s_raw" % block_name]) if v is not None]
                    chances = [(w, v) for w, v in zip(weight, bucket["chance"]) if v is not None]
                    ratio_of_means = (sum(w * v for w, v in raws) / sum(w for w, _ in raws)) / (
                        sum(w * v for w, v in chances) / sum(w for w, _ in chances))
                    aggregate["mutual_knn_%s_enrichment_ratio_of_means" % block_name] = float(
                        ratio_of_means)
                    aggregate["mutual_knn_%s_enrichment_mean_of_ratios" % block_name] = (
                        aggregate["mutual_knn_%s_enrichment" % block_name])
                    aggregate["mutual_knn_%s_enrichment" % block_name] = float(ratio_of_means)
                aggregate["enrichment_definition"] = (
                    "ratio_of_means: (frame-weighted mean raw)/(frame-weighted mean chance); "
                    "mean_of_ratios retained beside it and is size-squared weighted")
                cond_entry["aggregate"][str(k)] = aggregate
            space_entry["conditions"][condition] = cond_entry

            print("\n  --- %s / %s, frame-weighted over cells" % (space, condition), flush=True)
            print("  %-4s %6s %10s %12s %14s %12s %12s"
                  % ("k", "k_used", "chance", "mknn raw", "ENRICHMENT", "mknn same", "CKNNA raw"),
                  flush=True)
            for k in args.ks:
                a = cond_entry["aggregate"].get(str(k))
                if not a:
                    continue
                print("  %-4d %6s %10.6f %12.6f %14.1fx %12.6f %12s"
                      % (k, ("%d" % a["k_used_min"] if a["k_used_min"] == a["k_used_max"]
                             else "%d-%d" % (a["k_used_min"], a["k_used_max"])),
                         a["chance"], a["mutual_knn_cross_raw"],
                         a["mutual_knn_cross_enrichment"], a["mutual_knn_same_raw"],
                         "%.6f" % a["cknna_cross_raw"] if a["cknna_cross_raw"] is not None
                         else "undefined"), flush=True)

        record["spaces"][space] = space_entry
        del matrices
        gc.collect()

    record["k_caps"] = caps
    record["dropped_cells"] = drops
    print("\n================ capped cells: %d" % len(caps))
    for cap in caps[:40]:
        print("  %-20s %-26s k %d -> %d (size %d, min usable %d)"
              % (cap["condition"], cap["cell"], cap["k_requested"], cap["k_used"],
                 cap["size"], cap["min_usable"]))
    if len(caps) > 40:
        print("  ... %d more, all in k_caps in the JSON" % (len(caps) - 40))
    print("\n================ dropped cells: %d" % len(drops))
    for drop in drops:
        print("  %-20s %-26s size %d: %s"
              % (drop["condition"], drop["cell"], drop["size"], drop["reason"]))

    print("\n================ THE DECIDING TABLE: mutual k-NN enrichment, RATIO OF MEANS")
    print("  (raw values are NOT comparable across conditions; this enrichment is)")
    print("  definition: (frame-weighted mean raw) / (frame-weighted mean chance)")
    print("  %-20s %-12s %s" % ("condition", "space",
                                " ".join("k=%-7d" % k for k in args.ks)))
    for condition in args.conditions:
        for space in args.spaces:
            cells = record["spaces"][space]["conditions"][condition]["aggregate"]
            print("  %-20s %-12s %s"
                  % (condition, space,
                     " ".join("%-9.1f" % cells[str(k)]["mutual_knn_cross_enrichment"]
                              if str(k) in cells else "%-9s" % "-" for k in args.ks)))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("KNN_POOLS_DONE")


if __name__ == "__main__":
    main()
