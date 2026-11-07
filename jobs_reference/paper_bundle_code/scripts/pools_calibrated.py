#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""CKNNA and Procrustes calibrated WITHIN each candidate pool, so they become cross-comparable.

CKNNA has no analytic chance rate, so raw CKNNA rising from 0.186 unrestricted to 0.228 within
scanner-and-plane is open to exactly the artefact already flagged for raw mutual k-NN: the pool
shrinks, every candidate gets more similar, and the number rises for reasons that are not agreement.
Mutual k-NN escapes this because `k / pool` is its exact chance rate. CKNNA needs a null supplied.

`calibrated_similarity.calibrate` supplies it, and the null is drawn **inside the condition's own
pool**: rows are permuted only among the cell's members, so tau measures what the measure returns
when correspondence is destroyed AT THAT POOL SIZE AND COMPOSITION. A calibration drawn from the
full cohort would not do this -- it would compare a restricted observation against an unrestricted
null and reintroduce the artefact one level up. Calibrated values are therefore comparable across
conditions in a way the raw ones are not.

Procrustes goes through the same wrapper for the same reason: it is a spectral measure whose level
also depends on the sample, and the Aristotelian comparison needs both families calibrated or
neither.

**Coverage is capped and named, not silent.** Calibration costs K+1 evaluations per pair per measure
per cell. The full scanner-by-plane condition has 18 cells; calibrating all of them at K = 100 would
be 18 x 120 x 2 x 101 evaluations. So within each condition the cells are taken in descending size
until `--coverage` of the condition's frames is reached, each capped to `--rows` members by a seeded
draw, and the report states which cells were used and what fraction of frames they cover. A capped
calibration that says so is usable; one that reads as complete is not.

Mutual k-NN is calibrated too, at no extra conceptual cost, because having it on the same footing
lets the enrichment and the calibration be checked against each other: they should agree in ordering
even though they are different normalisations.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.matched_floor import MatchedFloor
from representation_analysis.space import ReleaseSpace


def procrustes_similarity(left: np.ndarray, right: np.ndarray) -> float:
    first = left - left.mean(0, keepdims=True)
    second = right - right.mean(0, keepdims=True)
    scale = np.linalg.norm(first) * np.linalg.norm(second)
    if scale <= 0:
        return float("nan")
    return float(np.linalg.svd(first.T @ second, compute_uv=False).sum() / scale)


def block_stats(values) -> dict:
    array = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(array):
        return {}
    return {"n": int(len(array)), "mean": float(array.mean()),
            "median": float(np.median(array)), "sd": float(array.std(ddof=1)) if len(array) > 1
            else 0.0, "min": float(array.min()), "max": float(array.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--k", type=int, default=49)
    ap.add_argument("--rows", type=int, default=600, help="per-cell row cap for calibration")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--coverage", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--space", default="pc150_unwhitened")
    ap.add_argument("--conditions", nargs="*",
                    default=["unrestricted", "within_scanner", "within_plane",
                             "within_scanner_plane"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import calibrated_similarity as cs
    from reference_metrics import AlignmentMetrics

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
    pairs = list(itertools.combinations(encoders, 2))
    same_arch = {p for p in pairs if floor.table[p[0]] == floor.table[p[1]]}
    whitened = args.space.endswith("whitened") and not args.space.endswith("unwhitened")
    builder = ReleaseSpace(config, width=150, prescale="standardise")

    matrices = {}
    for name in encoders:
        block = np.load(cache / ("E_%s.npy" % name))
        built = builder.build(name, block[keep] if len(block) == len(keep) else block)
        matrices[name] = np.ascontiguousarray(
            built.whitened if whitened else built.unwhitened, dtype=np.float64)
        del block, built
    print("%d matrices in %s, n=%d, k=%d" % (len(matrices), args.space, n_total, args.k),
          flush=True)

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

    record = {"design": __doc__, "space": args.space, "k": args.k,
              "rows_cap": args.rows, "draws": args.draws, "alpha": args.alpha,
              "coverage_target": args.coverage, "n_rows_full": n_total,
              "conditions": {}}
    rng = np.random.default_rng(args.seed)

    for condition in args.conditions:
        cells = cells_for(condition)
        order = sorted(cells.items(), key=lambda kv: -len(kv[1]))
        frames_total = sum(len(v) for v in cells.values())
        used, covered = [], 0
        for label, rows in order:
            if covered / frames_total >= args.coverage:
                break
            used.append((label, rows))
            covered += len(rows)
        print("\n================ %s: %d of %d cells, %d/%d frames (%.1f%%)"
              % (condition, len(used), len(cells), covered, frames_total,
                 100 * covered / frames_total), flush=True)

        cond_entry = {"cells_used": [label for label, _ in used],
                      "cells_total": len(cells),
                      "frames_covered": int(covered), "frames_total": int(frames_total),
                      "coverage": float(covered / frames_total), "per_cell": {}}

        for label, rows in used:
            take = rows if len(rows) <= args.rows else np.sort(
                rng.choice(rows, size=args.rows, replace=False))
            local_patient = patient[take]
            m = len(take)
            siblings = np.array([int((local_patient == who).sum()) - 1 for who in local_patient])
            k_eff = min(args.k, int(((m - 1) - siblings).min()))
            if k_eff < 2:
                cond_entry["per_cell"][label] = {"skipped": "k_eff < 2 at m=%d" % m}
                continue
            tensors = {name: torch.from_numpy(np.ascontiguousarray(matrices[name][take]))
                       for name in encoders}
            chance = float(np.mean(k_eff / ((m - 1) - siblings)))

            sims = {
                "mutual_knn": lambda a, b: AlignmentMetrics.mutual_knn(a, b, topk=k_eff),
                "cknna": lambda a, b: AlignmentMetrics.cknna(a, b, topk=k_eff),
                "procrustes": lambda a, b: procrustes_similarity(a.numpy(), b.numpy()),
            }
            cell_out = {"size_full": int(len(rows)), "size_used": m, "k_used": k_eff,
                        "chance": chance, "measures": {}}
            for measure, sim in sims.items():
                raw_cross, raw_same, cal_cross, cal_same = [], [], [], []
                for index, (left, right) in enumerate(pairs):
                    generator = torch.Generator().manual_seed(
                        args.seed * 100003 + index + abs(hash(label)) % 9973)
                    scal, _p, _tau = cs.calibrate(
                        tensors[left], tensors[right], sim, K=args.draws, alpha=args.alpha,
                        smax=1.0, generator=generator)
                    raw = float(sim(tensors[left], tensors[right]))
                    if (left, right) in same_arch:
                        raw_same.append(raw)
                        cal_same.append(float(scal))
                    else:
                        raw_cross.append(raw)
                        cal_cross.append(float(scal))
                cell_out["measures"][measure] = {
                    "raw_cross": block_stats(raw_cross), "raw_same": block_stats(raw_same),
                    "calibrated_cross": block_stats(cal_cross),
                    "calibrated_same": block_stats(cal_same),
                    "n_cross_to_zero": int(sum(1 for v in cal_cross if v <= 0.0))}
                print("  %-26s %-12s raw %.6f -> cal %.6f  (%d/%d -> 0)"
                      % (label, measure, np.mean(raw_cross), np.mean(cal_cross),
                         cell_out["measures"][measure]["n_cross_to_zero"], len(cal_cross)),
                      flush=True)
            cond_entry["per_cell"][label] = cell_out
            del tensors
            gc.collect()

        # Frame-weighted aggregate over the cells actually calibrated, ratio-of-means for the
        # enrichment column so it matches the definition the pools job now headlines.
        aggregate = {}
        for measure in ("mutual_knn", "cknna", "procrustes"):
            weights, raws, cals, chances = [], [], [], []
            for label, cell in cond_entry["per_cell"].items():
                if "measures" not in cell or measure not in cell["measures"]:
                    continue
                block = cell["measures"][measure]
                if not block["raw_cross"]:
                    continue
                weights.append(cell["size_used"])
                raws.append(block["raw_cross"]["mean"])
                cals.append(block["calibrated_cross"]["mean"])
                chances.append(cell["chance"])
            if not weights:
                continue
            weight = np.asarray(weights, dtype=np.float64)
            entry = {"n_cells": len(weights),
                     "raw_cross_frame_weighted": float(weight @ np.asarray(raws) / weight.sum()),
                     "calibrated_cross_frame_weighted": float(
                         weight @ np.asarray(cals) / weight.sum())}
            if measure == "mutual_knn":
                entry["enrichment_ratio_of_means"] = float(
                    (weight @ np.asarray(raws) / weight.sum())
                    / (weight @ np.asarray(chances) / weight.sum()))
            aggregate[measure] = entry
        cond_entry["aggregate"] = aggregate
        record["conditions"][condition] = cond_entry

    print("\n================ CALIBRATED, cross-architecture, frame-weighted over cells used")
    print("  this is the column that IS comparable across conditions")
    print("  %-22s %14s %14s %14s %10s"
          % ("condition", "mknn cal", "CKNNA cal", "Procrustes cal", "coverage"))
    for condition in args.conditions:
        block = record["conditions"].get(condition, {})
        aggregate = block.get("aggregate", {})
        print("  %-22s %14s %14s %14s %9.0f%%"
              % (condition,
                 "%.6f" % aggregate["mutual_knn"]["calibrated_cross_frame_weighted"]
                 if "mutual_knn" in aggregate else "-",
                 "%.6f" % aggregate["cknna"]["calibrated_cross_frame_weighted"]
                 if "cknna" in aggregate else "-",
                 "%.6f" % aggregate["procrustes"]["calibrated_cross_frame_weighted"]
                 if "procrustes" in aggregate else "-",
                 100 * block.get("coverage", 0)))
    print("\n  raw, for contrast -- NOT comparable across conditions")
    print("  %-22s %14s %14s %14s" % ("condition", "mknn raw", "CKNNA raw", "Procrustes raw"))
    for condition in args.conditions:
        aggregate = record["conditions"].get(condition, {}).get("aggregate", {})
        print("  %-22s %14s %14s %14s"
              % (condition,
                 "%.6f" % aggregate["mutual_knn"]["raw_cross_frame_weighted"]
                 if "mutual_knn" in aggregate else "-",
                 "%.6f" % aggregate["cknna"]["raw_cross_frame_weighted"]
                 if "cknna" in aggregate else "-",
                 "%.6f" % aggregate["procrustes"]["raw_cross_frame_weighted"]
                 if "procrustes" in aggregate else "-"))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("POOLS_CALIBRATED_DONE")


if __name__ == "__main__":
    main()
