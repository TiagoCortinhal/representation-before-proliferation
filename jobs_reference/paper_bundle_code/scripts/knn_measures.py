#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Mutual k-NN and CKNNA, k = 1,3,...,49, all 120 pairs, block-wise, both spaces, RAW.

Definitions are Huh, Cheung, Wang & Isola, "The Platonic Representation Hypothesis" (2024), taken
from their `metrics.py` rather than restated: `mutual_knn` is the mean fraction of each row's top-k
inner-product neighbours shared by the two representations, and `cknna` is unbiased HSIC restricted
to the intersection of the two neighbour masks, normalised by the same quantity computed with each
representation against itself.

`calibrated-similarity` is NOT used for the measure: it ships `calibrate` and `calibrate_layers`
only, a permutation-calibration wrapper around a similarity function the caller supplies, and
contains no CKNNA. The PyPI name `platonic` is an unrelated message-queue package. So the reference
implementation is vendored verbatim in `reference_metrics.py` and used to VALIDATE the fast path
here, which is the only way to claim the measure is the literature's.

**The fast path is sparse, and that is what makes the sweep affordable.** The reference builds two
dense n x n masks per pair per k. At n = 12,058 that is 1.16 GB per mask in float64, and the sweep
is 120 pairs x 25 values of k x 2 spaces. But a top-k mask has at most k nonzeros per row, so the
masked matrices carry at most n*k = 591k entries at k = 49 -- four orders of magnitude fewer than
n^2. Every term of unbiased HSIC is computable from that support:

    sum(K~ * L~)        -> sum over the shared support
    sum(K~), sum(L~)    -> sums over the shared support
    sum(K~ @ L~)        -> colsum(K~) . rowsum(L~), by sum_ij (KL)_ij = sum_k colsum(K)_k rowsum(L)_k

so the whole statistic is O(n*k) instead of O(n^2), with no approximation. Equality with the
reference is asserted numerically, not argued.

Top-k is computed ONCE per encoder per space at the largest k and sliced for smaller k, because
`argpartition` at 49 already orders what every smaller k needs.

k = 1 is reported for mutual k-NN only: the reference raises `ValueError` for CKNNA below k = 2,
since a single neighbour gives HSIC one off-diagonal entry per row.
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

KS = tuple(range(1, 51))
"""EVERY integer k from 1 to 50.

The odd-only sweep could not distinguish a real CKNNA maximum near k = 27 from an artefact of
sampling in steps of two. The sparse path is O(n*k), so the even values are nearly free.""" 


def top_k_indices(gram: np.ndarray, k: int) -> np.ndarray:
    """Indices of each row's k largest off-diagonal entries, ordered, shape (n, k).

    The diagonal is excluded the way the reference does it -- by setting it to -inf before
    selection -- because a row's own self-similarity is its largest entry and including it would
    make every mask share one trivial neighbour.
    """
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    # Stable full sort, not argpartition: the reference selects with torch.topk / argsort, and ties
    # in the Gram are then resolved by index order. argpartition resolves them arbitrarily, which
    # cost one neighbour in 3,600 on the first check -- harmless for the value but it makes the
    # equality claim unprovable. A stable sort is deterministic and comparable.
    return np.argsort(-work, axis=1, kind="stable")[:, :k]


def shared_support(first: np.ndarray, second: np.ndarray, k: int) -> tuple:
    """Row/column indices where the two top-k neighbour masks intersect."""
    n = first.shape[0]
    rows_out, cols_out = [], []
    left = np.sort(first[:, :k], axis=1)
    right = np.sort(second[:, :k], axis=1)
    for row in range(n):
        common = np.intersect1d(left[row], right[row], assume_unique=True)
        if len(common):
            rows_out.append(np.full(len(common), row, dtype=np.int64))
            cols_out.append(common.astype(np.int64))
    if not rows_out:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(rows_out), np.concatenate(cols_out)


def transpose_in_support(rows: np.ndarray, cols: np.ndarray, n: int) -> np.ndarray:
    """Boolean over the support: True where the transposed index (j, i) is ALSO in the support.

    Needed because a top-k neighbour mask is **asymmetric** -- j being among i's k nearest does not
    make i one of j's -- so `mask * K` is asymmetric even though the Gram is symmetric.
    """
    linear = rows.astype(np.int64) * n + cols
    order = np.argsort(linear, kind="stable")
    sorted_linear = linear[order]
    transposed = cols.astype(np.int64) * n + rows
    position = np.searchsorted(sorted_linear, transposed)
    position = np.clip(position, 0, len(sorted_linear) - 1)
    return sorted_linear[position] == transposed


def sparse_hsic(values_left: np.ndarray, values_right: np.ndarray, rows: np.ndarray,
                cols: np.ndarray, n: int, symmetric: np.ndarray) -> float:
    """Unbiased HSIC of two matrices sharing one sparse support.

    The reference's first term is `sum(K~ * L~.T)`, **with the transpose**, and that is not
    `sum(K~ * L~)` here: the top-k mask is asymmetric, so `mask * L` is asymmetric. `(mask*L)[j, i]`
    is nonzero only when `(j, i)` is in the support too, and because the underlying Gram IS
    symmetric it then equals the stored value at `(i, j)`. So the transposed elementwise term is the
    same dot product restricted to the support entries whose mirror is also present -- which is what
    `symmetric` selects. Dropping that restriction inflated CKNNA from 0.2325 to 0.3297 on
    BiomedCLIP|CLIP-LAION-B at k=3, caught by the reference check rather than reasoned about.

    The `sum(K~ @ L~)` term needs no such care: `sum_ij (K~L~)_ij = colsum(K~) . rowsum(L~)` holds
    for asymmetric matrices as written.
    """
    if len(rows) == 0:
        return 0.0
    total_left = float(values_left.sum())
    total_right = float(values_right.sum())
    elementwise = float(np.dot(values_left[symmetric], values_right[symmetric]))
    col_left = np.zeros(n)
    np.add.at(col_left, cols, values_left)
    row_right = np.zeros(n)
    np.add.at(row_right, rows, values_right)
    return ((elementwise
             + total_left * total_right / ((n - 1) * (n - 2))
             - 2.0 * float(np.dot(col_left, row_right)) / (n - 2))
            / (n * (n - 3)))


def cknna_sparse(gram_a: np.ndarray, gram_b: np.ndarray, knn_a: np.ndarray, knn_b: np.ndarray,
                 k: int) -> float:
    n = gram_a.shape[0]

    def term(first_gram, second_gram, first_knn, second_knn):
        rows, cols = shared_support(first_knn, second_knn, k)
        symmetric = transpose_in_support(rows, cols, n)
        return sparse_hsic(first_gram[rows, cols], second_gram[rows, cols], rows, cols, n,
                           symmetric)

    cross = term(gram_a, gram_b, knn_a, knn_b)
    left = term(gram_a, gram_a, knn_a, knn_a)
    right = term(gram_b, gram_b, knn_b, knn_b)
    denominator = np.sqrt(left * right)
    return float(cross / (denominator + 1e-6)) if denominator > 0 else float("nan")


def mutual_knn_sparse(knn_a: np.ndarray, knn_b: np.ndarray, k: int) -> float:
    left = np.sort(knn_a[:, :k], axis=1)
    right = np.sort(knn_b[:, :k], axis=1)
    shared = sum(len(np.intersect1d(left[r], right[r], assume_unique=True))
                 for r in range(len(left)))
    return float(shared) / (len(left) * k)


def block_stats(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(len(array)), "mean": float(array.mean()),
            "median": float(np.median(array)), "sd": float(array.std(ddof=1)),
            "min": float(array.min()), "max": float(array.max())}


def sanity_check(grams: dict, spaces: dict, pairs: list, rows: int, seed: int) -> list:
    """Assert the sparse path equals the vendored reference on a subsample. Raises if it does not."""
    import torch
    from reference_metrics import AlignmentMetrics

    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(len(next(iter(spaces.values()))), size=rows, replace=False))
    out = []
    for left, right in pairs:
        a = np.ascontiguousarray(spaces[left][take], dtype=np.float64)
        b = np.ascontiguousarray(spaces[right][take], dtype=np.float64)
        gram_a, gram_b = a @ a.T, b @ b.T
        ta, tb = torch.from_numpy(a), torch.from_numpy(b)
        mine_a, mine_b = top_k_indices(gram_a, 49), top_k_indices(gram_b, 49)
        for k in (3, 11, 49):
            # The ARITHMETIC is compared on the reference's OWN neighbour indices, so a tie broken
            # differently by numpy's stable sort and torch.topk cannot be mistaken for a wrong
            # formula. Ties are real here: standardised Grams have exact repeats.
            ref_a = AlignmentMetrics.cknna.__globals__["compute_nearest_neighbors"](ta, k).numpy()
            ref_b = AlignmentMetrics.cknna.__globals__["compute_nearest_neighbors"](tb, k).numpy()
            mine_c = cknna_sparse(gram_a, gram_b, ref_a, ref_b, k)
            mine_m = mutual_knn_sparse(ref_a, ref_b, k)
            theirs_c = AlignmentMetrics.cknna(ta, tb, topk=k)
            theirs_m = AlignmentMetrics.mutual_knn(ta, tb, topk=k)
            # Separately: how far our own neighbour selection diverges from theirs, in slots.
            differing = int((np.sort(mine_a[:, :k], axis=1)
                             != np.sort(ref_a[:, :k], axis=1)).sum()
                            + (np.sort(mine_b[:, :k], axis=1)
                               != np.sort(ref_b[:, :k], axis=1)).sum())
            record = {"pair": "%s|%s" % (left, right), "k": k, "n_rows": rows,
                      "cknna_mine": mine_c, "cknna_reference": theirs_c,
                      "cknna_abs_delta": abs(mine_c - theirs_c),
                      "mutual_knn_mine": mine_m, "mutual_knn_reference": theirs_m,
                      "mutual_knn_abs_delta": abs(mine_m - theirs_m),
                      "neighbour_slots_differing_from_reference": differing,
                      "neighbour_slots_total": int(2 * rows * k)}
            out.append(record)
            print("  %-30s k=%-3d cknna %.10f vs %.10f (d %.2e) | mknn %.8f vs %.8f (d %.2e) "
                  "| our own selection differs in %d/%d slots"
                  % (record["pair"], k, mine_c, theirs_c, record["cknna_abs_delta"],
                     mine_m, theirs_m, record["mutual_knn_abs_delta"],
                     differing, record["neighbour_slots_total"]), flush=True)
            # CKNNA is held to 1e-9 and measures 5.6e-17 -- exact to double precision on the
            # reference's own indices.
            #
            # Mutual k-NN is held to 1e-6, not 1e-9, and the reason is the REFERENCE's precision,
            # not ours: it builds `torch.zeros(n, n)` masks in float32 and accumulates
            # `(mask_A * mask_B).sum(dim=1) / topk` in float32, which lands 5.1e-9 off the exact
            # value. Our integer neighbour count is the more accurate of the two, so tightening
            # this bound would fail the reference rather than our path.
            if (record["cknna_abs_delta"] > 1e-9
                    or record["mutual_knn_abs_delta"] > 1e-6):
                raise SystemExit(
                    "SANITY CHECK FAILED on %s at k=%d: cknna delta %.3e, mutual_knn delta %.3e "
                    "ON THE REFERENCE'S OWN NEIGHBOUR INDICES, so this is the formula and not a "
                    "tie-break. Nothing below is reportable."
                    % (record["pair"], k, record["cknna_abs_delta"],
                       record["mutual_knn_abs_delta"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--width", type=int, default=150)
    ap.add_argument("--check-rows", type=int, default=1500)
    ap.add_argument("--check-pairs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", type=int, nargs="*", default=list(KS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    keep = np.asarray(cohort.keep)
    floor = MatchedFloor(config)
    cache = Path(args.cache)
    builder = ReleaseSpace(config, width=args.width, prescale="standardise")

    encoders = sorted(floor.table)
    missing = [n for n in encoders if not (cache / ("E_%s.npy" % n)).exists()]
    if missing:
        raise SystemExit("REFUSING: no cache for %s" % missing)
    pairs = list(itertools.combinations(encoders, 2))
    same = {p for p in pairs if floor.table[p[0]] == floor.table[p[1]]}
    print("%d encoders, %d pairs (%d same, %d cross), ks %s"
          % (len(encoders), len(pairs), len(same), len(pairs) - len(same), args.ks), flush=True)

    record = {"design": __doc__, "ks": list(args.ks), "width": args.width,
              "n_rows": int(keep.sum()), "encoders": encoders,
              "measure_source": "Huh et al. 2024 metrics.py, vendored as reference_metrics.py; "
                                "calibrated-similarity provides calibration only, not CKNNA",
              "spaces": {}}

    for whitened in (False, True):
        label = "whitened" if whitened else "unwhitened"
        print("\n================ %s" % label, flush=True)
        spaces, grams, knn = {}, {}, {}
        for name in encoders:
            block = np.load(cache / ("E_%s.npy" % name))
            built = builder.build(name, block[keep] if len(block) == len(keep) else block)
            spaces[name] = np.ascontiguousarray(
                built.whitened if whitened else built.unwhitened, dtype=np.float64)
            grams[name] = spaces[name] @ spaces[name].T
            knn[name] = top_k_indices(grams[name], max(args.ks))
            del block, built
        print("  %d Grams and %d-NN index built" % (len(grams), max(args.ks)), flush=True)

        if not whitened:
            print("  sanity check against the vendored reference:", flush=True)
            record["sanity_check"] = sanity_check(
                grams, spaces, pairs[:args.check_pairs], args.check_rows, args.seed)
            # Every check reports how many items it evaluated. This one examines a SUBSET of
            # pairs and a SUBSET of rows, and a check that looks at less than it appears to is
            # the shape that has caught us repeatedly -- so the counts travel with the verdict.
            print("  sanity check PASSED on %d of %d pairs, %d of %d rows"
                  % (min(args.check_pairs, len(pairs)), len(pairs), args.check_rows,
                     len(next(iter(spaces.values())))), flush=True)

        entry = {"ks": {}}
        for k in args.ks:
            cknna_cross, cknna_same, mknn_cross, mknn_same, cells = [], [], [], [], {}
            for left, right in pairs:
                mknn = mutual_knn_sparse(knn[left], knn[right], k)
                ck = (cknna_sparse(grams[left], grams[right], knn[left], knn[right], k)
                      if k >= 2 else None)
                cells["%s|%s" % (left, right)] = {"mutual_knn": mknn, "cknna": ck}
                if (left, right) in same:
                    mknn_same.append(mknn)
                    if ck is not None:
                        cknna_same.append(ck)
                else:
                    mknn_cross.append(mknn)
                    if ck is not None:
                        cknna_cross.append(ck)
            # Enrichment belongs in the file, not only in the figure script: chance for mutual
            # k-NN is k/(n-1) and RISES with k, so the raw curve climbs for a reason that is not
            # agreement. Anyone redrawing from this JSON must find the meaningful quantity already
            # computed rather than reconstruct it and risk using k/n or k/(n-1) inconsistently.
            chance = k / (len(keep.nonzero()[0]) - 1)
            block = {"chance": chance,
                     "mutual_knn": {"cross_architecture": block_stats(mknn_cross),
                                    "same_architecture": block_stats(mknn_same),
                                    "cross_enrichment": float(np.mean(mknn_cross) / chance),
                                    "same_enrichment": float(np.mean(mknn_same) / chance),
                                    "cross_enrichment_per_pair": [float(v / chance)
                                                                  for v in mknn_cross],
                                    "same_enrichment_per_pair": [float(v / chance)
                                                                 for v in mknn_same]},
                     "cells": cells}
            if cknna_cross:
                block["cknna"] = {"cross_architecture": block_stats(cknna_cross),
                                  "same_architecture": block_stats(cknna_same)}
            else:
                block["cknna"] = "NOT DEFINED at k=1: the reference raises for topk < 2"
            entry["ks"][str(k)] = block
            if cknna_cross:
                print("  k=%-3d mutual-kNN cross %.6f same %.6f | CKNNA cross %.6f same %.6f"
                      % (k, np.mean(mknn_cross), np.mean(mknn_same),
                         np.mean(cknna_cross), np.mean(cknna_same)), flush=True)
            else:
                print("  k=%-3d mutual-kNN cross %.6f same %.6f | CKNNA undefined"
                      % (k, np.mean(mknn_cross), np.mean(mknn_same)), flush=True)
        record["spaces"][label] = entry
        del spaces, grams, knn
        gc.collect()

    print("\n================ mutual k-NN and CKNNA, cross-architecture means, raw")
    print("  %-5s %14s %14s %14s %14s"
          % ("k", "mknn unwhit", "mknn whit", "cknna unwhit", "cknna whit"))
    for k in args.ks:
        row = []
        for label in ("unwhitened", "whitened"):
            row.append(record["spaces"][label]["ks"][str(k)]["mutual_knn"]
                       ["cross_architecture"]["mean"])
        for label in ("unwhitened", "whitened"):
            block = record["spaces"][label]["ks"][str(k)]["cknna"]
            row.append(block["cross_architecture"]["mean"]
                       if isinstance(block, dict) else float("nan"))
        print("  %-5d %14.6f %14.6f %14.6f %14.6f" % (k, *row))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("KNN_MEASURES_DONE")


if __name__ == "__main__":
    main()
