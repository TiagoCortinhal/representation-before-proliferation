#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Random-against-TRAINED mutual k-NN, and the float16 asymmetry, from one set of Grams.

**Item 2: the published 0.036 is random-against-trained.** A randomly initialised ViT-L sharing
0.036 with the TRAINED models is not the same quantity as two random networks sharing neighbours
with each other. Our random-against-random value is 0.175221 over 139 twin pairs with a range of
[0.006936, 0.790555] -- a mean over a hundredfold range, which describes nothing and is reported
with its spread and its own label, never as the comparator.

**Item 1: the float16 asymmetry, and why it gates every twin comparison.** The trained caches are
stored float16; the twins float32. CKA tolerates that -- it is a smooth function of inner products.
Mutual k-NN does not: it depends on the exact ORDERING of distances, and float16 has ~3 decimal
digits of mantissa, so near-ties reorder. Every twin-versus-trained number crosses that boundary.

So each twin is measured twice -- as stored (float32) and cast to float16 and back -- and the report
gives the maximum shift in mutual k-NN across all pairs, plus the fraction of neighbour SLOTS that
change identity. The slot fraction is the mechanism and the value shift is the consequence; a small
value shift with a large slot churn would mean the measure is robust to reordering rather than that
no reordering happened, and the two are reported separately so that cannot be confused.

The cast is `astype(float16).astype(float64)` on the CACHE, before the space is built, because that
is where the trained caches lost their precision -- casting after the PCA would measure something
else.

Job 5527531 attempted this and TIMED OUT at 2 h having loaded only its subject. This replaces it
with a direct measurement on the quantity that matters rather than a general dtype sweep.
"""

from __future__ import annotations

import gc
import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.matched_floor import AVAILABLE_UNTRAINED, MatchedFloor
from representation_analysis.space import ReleaseSpace

PUBLISHED_RANDOM_VS_TRAINED = 0.036
"""Tayebi Arasteh et al.: a randomly initialised ViT-L shares 0.036 with the trained models."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--twins", required=True)
    ap.add_argument("--k", type=int, default=49)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from knn_measures import top_k_indices, mutual_knn_sparse

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    keep = np.asarray(cohort.keep)
    floor = MatchedFloor(config)
    builder = ReleaseSpace(config, width=150, prescale="standardise")
    cache, twins = Path(args.cache), Path(args.twins)
    n_total = int(keep.sum())
    k = args.k

    trained = sorted(floor.table)
    missing = [e for e in trained if not (cache / ("E_%s.npy" % e)).exists()]
    if missing:
        raise SystemExit("REFUSING: no trained cache for %s" % missing)

    def twin_path(key: str):
        for pattern in (key, key.replace("random_", ""), key.replace("-random_s", "_s")):
            candidate = twins / ("E_%s.npy" % pattern)
            if candidate.exists():
                return candidate
        return None

    twin_files, twin_arch = {}, {}
    for key, arch in sorted(AVAILABLE_UNTRAINED.items()):
        path = twin_path(key)
        if path is not None:
            twin_files[key] = path
            twin_arch[key] = arch
    print("%d trained, %d twins, k=%d (%.4f%% of n=%d)"
          % (len(trained), len(twin_files), k, 100 * k / n_total, n_total), flush=True)

    def neighbours(path: Path, name: str, as_float16: bool):
        block = np.load(path)
        if as_float16:
            # The cast is on the CACHE, before the space is built: that is where the trained
            # caches lost precision, and casting after the PCA would measure something else.
            block = block.astype(np.float16).astype(np.float64)
        built = builder.build(name, block[keep] if len(block) == len(keep) else block)
        matrix = np.ascontiguousarray(built.unwhitened, dtype=np.float64)
        gram = matrix @ matrix.T
        index = top_k_indices(gram, k)
        del block, built, matrix, gram
        gc.collect()
        return index

    # Trained encoders: stored float16 already, used as they are.
    trained_knn = {}
    for name in trained:
        trained_knn[name] = neighbours(cache / ("E_%s.npy" % name), name, False)
        print("  trained  %-16s neighbours built" % name, flush=True)

    record = {"design": __doc__, "k": k, "n_rows": n_total,
              "neighbourhood_fraction": k / n_total,
              "published_random_vs_trained": PUBLISHED_RANDOM_VS_TRAINED,
              "trained": trained, "twins": sorted(twin_files),
              "twin_architecture": twin_arch, "arms": {}}

    # Hoisted OUT of the arm loop. It was initialised inside it, so the float32 arm stored its
    # neighbour sets into a dict that the float16 arm then re-created empty -- the churn was never
    # measured and the report printed no churn lines rather than failing. The shift numbers were
    # unaffected (they come from the per-arm `cells`), but half the measurement was silently absent.
    stored_neighbours: dict = {}
    for dtype_label, as_float16 in (("twin_float32_as_stored", False),
                                    ("twin_float16_cast", True)):
        print("\n================ %s" % dtype_label, flush=True)
        cross, matched, cells = [], [], {}
        for key, path in sorted(twin_files.items()):
            twin_index = neighbours(path, key, as_float16)
            if not as_float16:
                stored_neighbours[key] = twin_index.copy()
            else:
                reference = stored_neighbours.get(key)
                if reference is not None:
                    changed = float((np.sort(reference, axis=1)
                                     != np.sort(twin_index, axis=1)).mean())
                    record.setdefault("slot_churn_float16", {})[key] = changed
            for name in trained:
                value = mutual_knn_sparse(trained_knn[name], twin_index, k)
                cells["%s|%s" % (name, key)] = value
                if twin_arch[key] == floor.table[name]:
                    matched.append(value)
                else:
                    cross.append(value)
            del twin_index
            gc.collect()
            print("  twin %-26s paired with %d trained" % (key, len(trained)), flush=True)

        array_cross = np.asarray(cross)
        entry = {"n_cross_pairs": len(cross), "n_matched_pairs": len(matched),
                 "cross_mean": float(array_cross.mean()),
                 "cross_sd": float(array_cross.std(ddof=1)),
                 "cross_median": float(np.median(array_cross)),
                 "cross_min": float(array_cross.min()),
                 "cross_max": float(array_cross.max()),
                 "cross_q10": float(np.quantile(array_cross, 0.10)),
                 "cross_q90": float(np.quantile(array_cross, 0.90)),
                 "matched_mean": float(np.mean(matched)) if matched else None,
                 "cells": cells}
        entry["vs_published"] = entry["cross_mean"] - PUBLISHED_RANDOM_VS_TRAINED
        record["arms"][dtype_label] = entry
        print("  random-vs-trained, architecture-MISMATCHED: mean %.6f sd %.6f "
              "median %.6f [%.6f, %.6f] over %d pairs"
              % (entry["cross_mean"], entry["cross_sd"], entry["cross_median"],
                 entry["cross_min"], entry["cross_max"], entry["n_cross_pairs"]), flush=True)
        print("  random-vs-trained, architecture-MATCHED:    mean %s over %d pairs"
              % ("%.6f" % entry["matched_mean"] if matched else "n/a", len(matched)), flush=True)
        print("  vs published 0.036: %+.6f" % entry["vs_published"], flush=True)

    # The float16 asymmetry, per pair and at its worst.
    stored = record["arms"]["twin_float32_as_stored"]["cells"]
    cast = record["arms"]["twin_float16_cast"]["cells"]
    shifts = {key: cast[key] - stored[key] for key in stored}
    absolute = np.array([abs(v) for v in shifts.values()])
    worst = max(shifts, key=lambda key: abs(shifts[key]))
    churn = record.get("slot_churn_float16", {})
    record["float16_shift"] = {
        "max_abs_shift": float(absolute.max()), "worst_pair": worst,
        "worst_pair_stored": stored[worst], "worst_pair_cast": cast[worst],
        "mean_abs_shift": float(absolute.mean()),
        "median_abs_shift": float(np.median(absolute)),
        "q90_abs_shift": float(np.quantile(absolute, 0.90)),
        "n_pairs": int(len(absolute)),
        "mean_slot_churn": float(np.mean(list(churn.values()))) if churn else None,
        "max_slot_churn": float(np.max(list(churn.values()))) if churn else None,
        "per_pair": shifts}
    print("\n================ float16 asymmetry: twin cast to float16 vs stored float32")
    print("  pairs measured            %d" % record["float16_shift"]["n_pairs"])
    print("  MAXIMUM |shift|           %.6f   (%s: %.6f -> %.6f)"
          % (record["float16_shift"]["max_abs_shift"], worst, stored[worst], cast[worst]))
    print("  mean |shift|              %.6f" % record["float16_shift"]["mean_abs_shift"])
    print("  median |shift|            %.6f" % record["float16_shift"]["median_abs_shift"])
    print("  90th percentile |shift|   %.6f" % record["float16_shift"]["q90_abs_shift"])
    if churn:
        print("  neighbour SLOTS changed   mean %.4f%%, max %.4f%%"
              % (100 * record["float16_shift"]["mean_slot_churn"],
                 100 * record["float16_shift"]["max_slot_churn"]))
        print("  (slot churn is the mechanism; the shift is the consequence -- a small shift with")
        print("   large churn means the MEASURE is robust to reordering, not that none happened)")

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("RANDOM_VS_TRAINED_DONE")


if __name__ == "__main__":
    main()
