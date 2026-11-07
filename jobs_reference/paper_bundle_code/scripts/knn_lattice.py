#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The restriction LATTICE at a fixed neighbourhood FRACTION, not a fixed k.

**The rungs are a chain crossed with an orthogonal factor, not five parallel conditions.** The
nesting audit found operator NESTED inside scanner over named operators (0 of 3 operators span a
scanner; 3 operators across 2 scanners), so:

    unrestricted  >  same scanner  >  same operator          (a chain)
                                  x  plane                   (orthogonal, crosses all of them)

giving `same scanner + plane > same operator + plane`. **The scanner -> operator step removes
operator-level variation WITHIN a scanner, so a drop there means something different from the
unrestricted -> scanner step**, which removes between-scanner variation. A reader shown five rungs
in a column will read five parallel conditions; the caption has to say otherwise.

**k is a FIXED FRACTION of the pool, not a fixed count.** `k = round(f * pool)` for f = 0.004 and
f = 0.010, the two conventions in the literature. Our unrestricted k = 49 at n = 12,058 is 0.4064%,
so the unrestricted rung already sits on the first convention and stays comparable without
adjustment.

**Cells that cannot carry the fraction are EXCLUDED, never capped.** Capping k turns a small cell
into a large-fraction neighbourhood averaged into a mean of small-fraction ones: the 33-frame
scanner+plane cell capped to k = 30 was a 91% neighbourhood sitting inside a mean of 0.4%
neighbourhoods, which is a different statistic wearing the same label. A cell is usable when
`round(f * pool) >= 2`, since CKNNA is undefined below k = 2. Every exclusion is listed with its
size, and the FRAME COVERAGE of each rung is printed beside every value.

**f = 0.010 is the headline for the lattice; f = 0.004 is for the literature comparison.** At 0.004
the two plane-crossed rungs rest on 86% and 74% of frames and they are not the same frames, so
comparing them compares different data. At 0.010 coverage is 98% and 97%, close enough to compare.
Both fractions are reported at every rung and never pooled as if the denominators matched.

Same-patient frames are barred throughout. Enrichment is the ratio of frame-weighted means --
`(frame-weighted mean raw) / (frame-weighted mean chance)` -- because the mean of per-cell ratios
weights each cell by its size SQUARED (chance is proportional to 1/m) and lets the largest cell
carry the result.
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
    ap.add_argument("--spaces", nargs="*", default=list(SPACES))
    ap.add_argument("--conditions", nargs="*",
                    default=["unrestricted", "within_scanner", "within_operator",
                             "within_scanner_plane", "within_operator_plane"])
    ap.add_argument("--fractions", type=float, nargs="*", default=[0.004, 0.010])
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
    operator = np.asarray(stored["operator"])[keep].astype(int)
    operator_names = [str(x) for x in stored["op_names"]]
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
        if condition == "within_operator":
            # The `Other` bucket is NOT one operator, so it is not a cell: restricting candidates
            # to "same unlabelled bucket" would restrict to a mixture of operators and scanners.
            return {operator_names[v]: np.flatnonzero(operator == v)
                    for v in np.unique(operator) if operator_names[v] != "Other"}
        if condition == "within_operator_plane":
            return {"%s|%s" % (operator_names[a], plane_names[b]):
                    np.flatnonzero((operator == a) & (plane == b))
                    for a in np.unique(operator) for b in np.unique(plane)
                    if operator_names[a] != "Other" and ((operator == a) & (plane == b)).any()}
        return {"%s|%s" % (machine_names[a], plane_names[b]):
                np.flatnonzero((machine == a) & (plane == b))
                for a in np.unique(machine) for b in np.unique(plane)
                if ((machine == a) & (plane == b)).any()}

    TENSION = (
        "READS AS A CONTRADICTION AND IS NOT. Two findings stand together: (a) the consensus "
        "directions of the 50-dimensional shared subspace are dominated by brightness and "
        "acquisition -- corrected margins brightness +0.2347, scanner +0.1654, operator +0.1654, "
        "plane +0.0999, sub-plane +0.0486; and (b) about half the neighbourhood agreement survives "
        "with scanner and plane held constant by construction -- 17.88x to 9.78x enrichment at "
        "f=0.010. These measure different things. (a) is what a LINEAR PROBE reads out of the "
        "shared basis, i.e. which global axes of the consensus carry label information. (b) is "
        "FINE-GRAINED SIMILARITY INSIDE A HOMOGENEOUS CELL, where the acquisition axes are constant "
        "by construction and therefore cannot contribute. A representation can be globally "
        "organised by acquisition and still place anatomically similar frames near each other "
        "within one scanner and plane. Neither result weakens the other and neither should be "
        "quoted without the other.")

    record = {"design": __doc__, "interpretation": TENSION,
              "fractions": list(args.fractions), "n_rows": n_total,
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
                usable = (size - 1) - np.array([len(s) for s in siblings])
                cell_out = {"size": size, "min_usable": int(usable.min()),
                            "fractions": {}}
                grams, knn = None, None
                for fraction in args.fractions:
                    k = int(round(fraction * size))
                    # EXCLUDED, not capped. Two independent reasons, both reported.
                    if k < 2:
                        drops.append({"condition": condition, "cell": label, "size": size,
                                      "fraction": fraction, "k_requested": k,
                                      "reason": "round(f*pool) < 2; CKNNA undefined below k=2"})
                        continue
                    if k > usable.min():
                        drops.append({"condition": condition, "cell": label, "size": size,
                                      "fraction": fraction, "k_requested": k,
                                      "min_usable": int(usable.min()),
                                      "reason": "a row has fewer than k admissible candidates "
                                                "once its same-patient frames are barred"})
                        continue
                    if grams is None:
                        grams, knn = {}, {}
                        top = max(int(round(f * size)) for f in args.fractions
                                  if int(round(f * size)) >= 2)
                        for name in encoders:
                            local = matrices[name][rows]
                            grams[name] = local @ local.T
                            knn[name] = top_k_local(grams[name], top, siblings)
                    chance = float(np.mean(k / usable))
                    mk_cross, mk_same, ck_cross, ck_same = [], [], [], []
                    for left, right in pairs:
                        mk = mutual_knn_local(knn[left], knn[right], k)
                        ck = cknna_local(grams[left], grams[right], knn[left], knn[right], k)
                        if (left, right) in same_arch:
                            mk_same.append(mk)
                            ck_same.append(ck)
                        else:
                            mk_cross.append(mk)
                            ck_cross.append(ck)
                    cell_out["fractions"]["%.3f" % fraction] = {
                        "k": k, "realised_fraction": k / size, "chance": chance,
                        "pool": size,
                        "mutual_knn_cross_raw": float(np.mean(mk_cross)),
                        "mutual_knn_same_raw": float(np.mean(mk_same)),
                        "cknna_cross_raw": float(np.mean(ck_cross)),
                        "cknna_same_raw": float(np.mean(ck_same))}
                    print("  %-26s f=%.3f k=%-4d pool=%-5d chance %.6f  mknn cross %.6f  "
                          "CKNNA cross %.6f"
                          % (label, fraction, k, size, chance, np.mean(mk_cross),
                             np.mean(ck_cross)), flush=True)
                if cell_out["fractions"]:
                    cond_entry["cells"][label] = cell_out
                del grams, knn
                gc.collect()

            # Frame-weighted aggregate per FRACTION, ratio of means, with coverage.
            for fraction in args.fractions:
                tag = "%.3f" % fraction
                members = [(label, cell) for label, cell in cond_entry["cells"].items()
                           if tag in cell["fractions"]]
                if not members:
                    continue
                weight = np.asarray([cell["size"] for _, cell in members], dtype=np.float64)
                def weighted(field):
                    values = np.asarray([cell["fractions"][tag][field]
                                         for _, cell in members], dtype=np.float64)
                    return float(weight @ values / weight.sum())
                covered = int(weight.sum())
                total = int(sum(info["size"] for info in geometry[condition].values()))
                cond_entry["aggregate"][tag] = {
                    "n_cells_used": len(members),
                    "n_cells_total": len(geometry[condition]),
                    "frames_covered": covered, "frames_total": total,
                    "coverage": covered / total,
                    "chance": weighted("chance"),
                    "mutual_knn_cross_raw": weighted("mutual_knn_cross_raw"),
                    "mutual_knn_same_raw": weighted("mutual_knn_same_raw"),
                    "cknna_cross_raw": weighted("cknna_cross_raw"),
                    "cknna_same_raw": weighted("cknna_same_raw"),
                    "mutual_knn_cross_enrichment": (weighted("mutual_knn_cross_raw")
                                                    / weighted("chance")),
                    "mutual_knn_same_enrichment": (weighted("mutual_knn_same_raw")
                                                   / weighted("chance")),
                    "enrichment_definition": "ratio of frame-weighted means",
                    "k_range": [min(cell["fractions"][tag]["k"] for _, cell in members),
                                max(cell["fractions"][tag]["k"] for _, cell in members)]}
                a = cond_entry["aggregate"][tag]
                print("  >> %-22s f=%s  %d/%d cells, %d/%d frames (%.1f%%), k %d-%d, "
                      "ENRICHMENT %.2fx, CKNNA %.6f"
                      % (condition, tag, a["n_cells_used"], a["n_cells_total"],
                         a["frames_covered"], a["frames_total"], 100 * a["coverage"],
                         a["k_range"][0], a["k_range"][1],
                         a["mutual_knn_cross_enrichment"], a["cknna_cross_raw"]), flush=True)

            # Frame-weighted aggregate over cells.
            space_entry["conditions"][condition] = cond_entry

        record["spaces"][space] = space_entry
        del matrices
        gc.collect()

    record["dropped_cells"] = drops
    print("\n================ EXCLUDED cells: %d (excluded, never capped)" % len(drops))
    print("  %-22s %-26s %7s %7s %6s %s"
          % ("condition", "cell", "size", "f", "k", "reason"))
    for drop in drops:
        print("  %-22s %-26s %7d %7.3f %6d %s"
              % (drop["condition"], drop["cell"], drop["size"], drop["fraction"],
                 drop["k_requested"], drop["reason"]))

    print("\n================ THE LATTICE. enrichment = ratio of frame-weighted means.")
    print("  the chain is unrestricted > scanner > operator; plane crosses it")
    for space in args.spaces:
        print("\n  space: %s" % space)
        print("  %-24s %6s %8s %10s %12s %14s %12s"
              % ("rung", "f", "k range", "coverage", "chance", "ENRICHMENT", "CKNNA raw"))
        for condition in args.conditions:
            for fraction in args.fractions:
                tag = "%.3f" % fraction
                a = (record["spaces"][space]["conditions"][condition]["aggregate"].get(tag))
                if not a:
                    print("  %-24s %6s %8s %10s %12s %14s %12s"
                          % (condition, tag, "-", "0%", "-", "no usable cell", "-"))
                    continue
                print("  %-24s %6s %4d-%-4d %9.1f%% %12.6f %13.2fx %12.6f"
                      % (condition, tag, a["k_range"][0], a["k_range"][1],
                         100 * a["coverage"], a["chance"],
                         a["mutual_knn_cross_enrichment"], a["cknna_cross_raw"]))
        print("  f=0.010 is the lattice headline; f=0.004 is for the literature comparison.")
        print("  coverage differs between rungs -- never pool across rungs as if it did not.")

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("KNN_POOLS_DONE")


if __name__ == "__main__":
    main()
