#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Orthogonal Procrustes at full n, and permutation-null calibration of all four measures.

**Part A, Procrustes.** The second spectral measure in the Aristotelian comparison, which we had
none of. Orthogonal Procrustes fits a rotation between the two component matrices, so it is
undefined at mismatched widths -- the common 150-component space is REQUIRED for it, not merely
convenient. Reported as the nuclear-norm form

    S(X, Y) = ||X^T Y||_* / (||X||_F ||Y||_F)

for column-centred X, Y, which is the similarity whose complement is the squared Procrustes
distance `||X||_F^2 + ||Y||_F^2 - 2||X^T Y||_*` under unit Frobenius normalisation, and which is
bounded in [0, 1] so it can be fed to a calibrator with `smax = 1`. Ding, Denain & Steinhardt found
PWCCA fails specificity where Procrustes performs consistently against functional benchmarks, which
is why Procrustes replaced the PWCCA arm. Full n, both spaces, block-wise, raw.

**Part B, calibration.** `calibrated_similarity.calibrate` is exactly the wrapper this needs: it
permutes one side's rows K times, takes tau as the (1-alpha) order statistic of the combined
observed-plus-null distribution, and returns `clamp((s_obs - tau) / (smax - tau), 0, 1)`, which is 0
under the null at that alpha. Applied to all four measures so the comparison with the reference
panel is like for like: in their panel the SPECTRAL measures collapse under calibration while the
LOCAL ones hold, and this reports whether ours does the same.

CKA, mutual k-NN and CKNNA come from the vendored `reference_metrics.py`, not from our own fast
paths, so the calibrated numbers are the literature's measures end to end. Our paths were validated
against it to 5.6e-17, so this is a provenance choice rather than a correctness one.

**The calibration runs at reduced n, and that is a stated limit rather than a hidden one.** A
calibration needs K+1 evaluations per pair per measure per space; at K = 200 that is 201 x 120 x 4 x
2 = 193k evaluations, and mutual k-NN alone costs an n x n sort each. So calibration uses a seeded
row subsample (`--calib-rows`), and the RAW value is reported at both full n and the subsample so
the reader can see what the subsample costs. Calibration is a statement about the subsample; the raw
columns are the full-cohort numbers.

**Part C, the reference k.** Huh et al. score at `topk = 10` -- their stored matrices are
`mutual_knn_k10.npy` and both README examples pass `topk=10`. So k = 10 is reported by name. One
caveat the report carries rather than buries: their subset is `wit_1024`, n = 1024, so their k = 10
is a neighbourhood of 0.98% of the sample while our k = 10 at n = 12,058 is 0.08%. k = 118 is the
fraction-matched point and is reported beside it, because "matched k" and "matched neighbourhood
fraction" are different comparisons and only one of them is what the reader assumes.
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

REFERENCE_K = 10
"""Huh et al. 2024 score at topk=10: `mutual_knn_k10.npy`, and `topk=10` in both README examples."""

FRACTION_MATCHED_K = 118
"""k giving our n the same neighbourhood FRACTION as their k=10 at n=1024: 12058 * 10/1024."""


def procrustes_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Nuclear-norm orthogonal-Procrustes similarity in [0, 1]. Requires equal widths."""
    if left.shape[1] != right.shape[1]:
        raise ValueError("Procrustes is undefined at mismatched widths: %d vs %d"
                         % (left.shape[1], right.shape[1]))
    first = left - left.mean(0, keepdims=True)
    second = right - right.mean(0, keepdims=True)
    scale = np.linalg.norm(first) * np.linalg.norm(second)
    if scale <= 0:
        return float("nan")
    return float(np.linalg.svd(first.T @ second, compute_uv=False).sum() / scale)


def block_stats(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(len(array)), "mean": float(array.mean()),
            "median": float(np.median(array)), "sd": float(array.std(ddof=1)),
            "min": float(array.min()), "max": float(array.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--calib-rows", type=int, default=1500)
    ap.add_argument("--draws", type=int, default=200, help="K for calibrate()")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spaces", nargs="*", default=["pc150_unwhitened", "pc150_whitened"])
    ap.add_argument("--measures", nargs="*",
                    default=["cka", "procrustes", "mutual_knn", "cknna"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from reference_metrics import AlignmentMetrics
    from knn_measures import (top_k_indices as knn_top_k, mutual_knn_sparse as knn_mutual,
                              cknna_sparse as knn_cknna)

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    keep = np.asarray(cohort.keep)
    floor = MatchedFloor(config)
    cache = Path(args.cache)
    builder = ReleaseSpace(config, width=150, prescale="standardise")

    encoders = sorted(floor.table)
    missing = [e for e in encoders if not (cache / ("E_%s.npy" % e)).exists()]
    if missing:
        raise SystemExit("REFUSING: no cache for %s" % missing)
    pairs = list(itertools.combinations(encoders, 2))
    same_arch = {p for p in pairs if floor.table[p[0]] == floor.table[p[1]]}
    n_total = int(keep.sum())
    print("%d encoders, %d pairs (%d same, %d cross), n=%d"
          % (len(encoders), len(pairs), len(same_arch), len(pairs) - len(same_arch), n_total),
          flush=True)

    rng = np.random.default_rng(args.seed)
    subsample = np.sort(rng.choice(n_total, size=min(args.calib_rows, n_total), replace=False))
    print("calibration subsample: %d rows, seed %d, K=%d, alpha=%.3f"
          % (len(subsample), args.seed, args.draws, args.alpha), flush=True)

    record = {"design": __doc__, "n_rows_full": n_total,
              "n_rows_calibration": int(len(subsample)),
              "draws": args.draws, "alpha": args.alpha,
              "reference_k": REFERENCE_K, "fraction_matched_k": FRACTION_MATCHED_K,
              "reference_k_provenance": "Huh et al. 2024: stored scores are mutual_knn_k10.npy "
                                        "and both README examples pass topk=10; their subset is "
                                        "wit_1024 so n=1024 there against %d here" % n_total,
              "procrustes_form": "||X^T Y||_* / (||X||_F ||Y||_F), column-centred, width 150",
              "measure_source": "reference_metrics.py (vendored Huh et al.) for cka/mutual_knn/"
                                "cknna; Procrustes implemented here",
              "spaces": {}}

    for space in args.spaces:
        whitened = space.endswith("whitened") and not space.endswith("unwhitened")
        print("\n================ %s" % space, flush=True)
        matrices = {}
        for name in encoders:
            block = np.load(cache / ("E_%s.npy" % name))
            built = builder.build(name, block[keep] if len(block) == len(keep) else block)
            matrices[name] = np.ascontiguousarray(
                built.whitened if whitened else built.unwhitened, dtype=np.float64)
            del block, built
        print("  %d matrices, width %d" % (len(matrices), matrices[encoders[0]].shape[1]),
              flush=True)

        # ---- Part A: Procrustes raw at FULL n ----
        procrustes_cross, procrustes_same, procrustes_cells = [], [], {}
        for left, right in pairs:
            value = procrustes_similarity(matrices[left], matrices[right])
            procrustes_cells["%s|%s" % (left, right)] = value
            (procrustes_same if (left, right) in same_arch
             else procrustes_cross).append(value)
        entry = {"procrustes_full_n": {
            "cross_architecture": block_stats(procrustes_cross),
            "same_architecture": block_stats(procrustes_same),
            "cells": procrustes_cells}}
        print("  Procrustes (full n)  cross %.6f  same %.6f"
              % (entry["procrustes_full_n"]["cross_architecture"]["mean"],
                 entry["procrustes_full_n"]["same_architecture"]["mean"]), flush=True)

        # ---- Parts B and C: calibration on the subsample, plus the reference k ----
        tensors = {name: torch.from_numpy(
            np.ascontiguousarray(matrices[name][subsample])) for name in encoders}

        def make_sim(measure: str, topk: int):
            if measure == "cka":
                return lambda a, b: AlignmentMetrics.unbiased_cka(a, b)
            if measure == "procrustes":
                return lambda a, b: procrustes_similarity(a.numpy(), b.numpy())
            if measure == "mutual_knn":
                return lambda a, b: AlignmentMetrics.mutual_knn(a, b, topk=topk)
            if measure == "cknna":
                return lambda a, b: AlignmentMetrics.cknna(a, b, topk=topk)
            raise ValueError(measure)

        import calibrated_similarity as cs

        calibration = {}
        for measure in args.measures:
            topk = REFERENCE_K
            sim = make_sim(measure, topk)
            raw_cross, raw_same, cal_cross, cal_same, cells = [], [], [], [], {}
            for index, (left, right) in enumerate(pairs):
                generator = torch.Generator().manual_seed(args.seed * 100003 + index)
                scal, p_value, tau = cs.calibrate(
                    tensors[left], tensors[right], sim, K=args.draws, alpha=args.alpha,
                    smax=1.0, generator=generator)
                raw = float(sim(tensors[left], tensors[right]))
                cells["%s|%s" % (left, right)] = {
                    "raw_subsample": raw, "calibrated": float(scal),
                    "p_value": float(p_value), "tau": float(tau)}
                if (left, right) in same_arch:
                    raw_same.append(raw)
                    cal_same.append(float(scal))
                else:
                    raw_cross.append(raw)
                    cal_cross.append(float(scal))
            calibration[measure] = {
                "topk": topk if measure in ("mutual_knn", "cknna") else None,
                "raw_subsample": {"cross_architecture": block_stats(raw_cross),
                                  "same_architecture": block_stats(raw_same)},
                "calibrated": {"cross_architecture": block_stats(cal_cross),
                               "same_architecture": block_stats(cal_same)},
                "n_cross_calibrated_to_zero": int(sum(1 for v in cal_cross if v <= 0.0)),
                "n_same_calibrated_to_zero": int(sum(1 for v in cal_same if v <= 0.0)),
                "mean_tau_cross": float(np.mean([cells[k]["tau"] for k in cells])),
                "cells": cells}
            print("  %-12s raw(sub) cross %.6f same %.6f | CALIBRATED cross %.6f same %.6f "
                  "| %d/%d cross -> 0"
                  % (measure, np.mean(raw_cross), np.mean(raw_same),
                     np.mean(cal_cross), np.mean(cal_same),
                     calibration[measure]["n_cross_calibrated_to_zero"], len(cal_cross)),
                  flush=True)
        entry["calibration"] = calibration

        # Reference k and the fraction-matched k, raw at FULL n, for the local measures.
        at_k = {}
        for k in (REFERENCE_K, FRACTION_MATCHED_K):
            # The SPARSE path, not the vendored reference, and the reason is cost not preference:
            # `reference_metrics.hsic_unbiased` computes `torch.mm(K_tilde, L_tilde)`, which is
            # O(n^3) -- 1.75e12 flops at n = 12,058, minutes per call, 480 calls here. The sparse
            # path is the same statistic (validated to 5.6e-17 against this very reference) in
            # O(n*k). The CALIBRATION above still runs on the vendored reference, where n is small.
            grams = {name: matrices[name] @ matrices[name].T for name in encoders}
            knn = {name: knn_top_k(grams[name], k) for name in encoders}
            mk_cross, mk_same, ck_cross, ck_same = [], [], [], []
            for left, right in pairs:
                mk = knn_mutual(knn[left], knn[right], k)
                ck = knn_cknna(grams[left], grams[right], knn[left], knn[right], k)
                if (left, right) in same_arch:
                    mk_same.append(mk)
                    ck_same.append(ck)
                else:
                    mk_cross.append(mk)
                    ck_cross.append(ck)
            at_k[str(k)] = {
                "label": ("reference k (Huh et al.)" if k == REFERENCE_K
                          else "fraction-matched k (their 10/1024 at our n)"),
                "chance": k / (n_total - 1),
                "estimator": "sparse path, validated to 5.6e-17 against reference_metrics",
                "mutual_knn": {"cross_architecture": block_stats(mk_cross),
                               "same_architecture": block_stats(mk_same),
                               "cross_enrichment": float(np.mean(mk_cross)
                                                         / (k / (n_total - 1)))},
                "cknna": {"cross_architecture": block_stats(ck_cross),
                          "same_architecture": block_stats(ck_same)}}
            print("  k=%-4d (%s) mknn cross %.6f (%.1fx chance) | CKNNA cross %.6f"
                  % (k, at_k[str(k)]["label"], np.mean(mk_cross),
                     at_k[str(k)]["mutual_knn"]["cross_enrichment"], np.mean(ck_cross)),
                  flush=True)
            del grams, knn
            gc.collect()
        entry["at_reference_k"] = at_k

        record["spaces"][space] = entry
        del matrices, tensors
        gc.collect()

    print("\n================ raw vs calibrated, by measure and block")
    print("  %-12s %-18s %12s %12s %12s %10s"
          % ("measure", "space", "raw(sub)", "calibrated", "ratio", "n->0"))
    for space in args.spaces:
        for measure in args.measures:
            block = record["spaces"][space]["calibration"][measure]
            raw = block["raw_subsample"]["cross_architecture"]["mean"]
            cal = block["calibrated"]["cross_architecture"]["mean"]
            print("  %-12s %-18s %12.6f %12.6f %12s %10s"
                  % (measure, space, raw, cal,
                     "%.3f" % (cal / raw) if raw > 0 else "-",
                     "%d/%d" % (block["n_cross_calibrated_to_zero"],
                                block["raw_subsample"]["cross_architecture"]["n"])))
    print("\n  spectral = cka, procrustes;  local = mutual_knn, cknna")
    print("  the reference panel's pattern is SPECTRAL COLLAPSES / LOCAL HOLDS")

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("PROCRUSTES_CALIBRATED_DONE")


if __name__ == "__main__":
    main()
