#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What is the 0.1242 made of? Subject identity, acquisition, or anatomy? Plus full width vs 150.

**Four neighbour arms, and the third one is the test the whole project turns on.** Agreement is
recomputed with candidates barred from every neighbour set:

``all_neighbours``        nothing barred, the reported baseline
``siblings_barred``       same-patient frames barred
``same_scanner_barred``   same-scanner frames barred
``both_barred``           neither a sibling nor a same-scanner frame may be a neighbour

If agreement collapses once same-scanner frames are removed, what the sixteen encoders agree about
is the ACQUISITION and that becomes the paper. If it survives, they are agreeing about something
anatomical. The two readings are separated by one column of this table.

Exclusion is heavy for scanner -- barring a scanner removes a third to a half of all candidates --
so the masks are built per GROUP and shared by every member, not per row.

**Each arm carries its own chance rate.** With same-scanner frames barred a row has
`n - 1 - (same-scanner count)` admissible neighbours, which is a very different denominator from
the unrestricted one, so `k / n` would overstate every excluded arm. Chance is
`mean_i k / (n - 1 - excluded_i)` per arm and the multiples are printed against it.

**Run 1, siblings.** FETAL PLANES has 12,058 frames over 1,670 patients, so a frame has on average
6.22 same-patient siblings. 5.7 of 49 is 0.117 against a measured mutual k-NN of 0.1242, so the raw
value is consistent with the encoders agreeing on SUBJECT IDENTITY and nothing else. This recomputes
every measure with same-patient frames barred from the neighbour sets -- the Gram entry is set to
-inf before selection, so a sibling can never be chosen -- and reports the same-patient FRACTION of
each unrestricted neighbour set per encoder, which is the quantity the interpretation turns on.

Chance changes under exclusion and the report uses the right one: with siblings barred, a frame has
n - 1 - (siblings) admissible neighbours, so chance is k / (n - 1 - s_i) averaged over rows, not
k / n.

**Run 2, full width.** The full-width-vs-150 check was established for linear CKA, which is
variance-weighted: a low-variance direction barely moves a Gram alignment. k-NN is NOT
variance-weighted -- a direction carrying almost no variance can still reorder a distance ranking,
and mutual k-NN depends only on the ranking. So that check does not transfer, and both widths are
measured here rather than assumed equal.

`width=None` is NOT used for the full arm: `ReleaseSpace.__init__` resolves None to
`config.probes.width` (150), so an unreachable sentinel is passed instead and `build()`'s
`k = min(width, rank)` returns the measured rank. Retained widths are printed per encoder.

Measures, arithmetic and the reference check are unchanged from `knn_measures.py`, which matched
Huh et al.'s vendored implementation to 5.6e-17; only neighbour SELECTION and the space set change.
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

KS = (3, 11, 27, 49)

SPACES = ("pc150_unwhitened", "pc150_whitened", "full_unwhitened", "full_whitened")

FULL_WIDTH_SENTINEL = 10 ** 9
"""Unreachable requested width so `build()`'s `min(width, rank)` returns the measured rank.

Deliberately not `None`, which `ReleaseSpace` resolves to the configured 150 and would silently
produce two identical arms labelled as different widths.""" 


def top_k_indices(gram: np.ndarray, k: int, barred: np.ndarray | None = None) -> np.ndarray:
    """Indices of each row's k largest admissible off-diagonal entries, ordered, shape (n, k).

    The diagonal is excluded the way the reference does it -- by setting it to -inf before
    selection -- because a row's own self-similarity is its largest entry and including it would
    make every mask share one trivial neighbour.

    `barred`, when given, is a per-row list of column index arrays that may not be chosen. It is
    applied by the same -inf route, so exclusion is part of SELECTION and never a post-hoc filter
    that would leave a row with fewer than k neighbours and change the denominator silently.
    """
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    if barred is not None:
        for row, columns in enumerate(barred):
            work[row, columns] = -np.inf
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
    ap.add_argument("--check-rows", type=int, default=1200)
    ap.add_argument("--check-pairs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", type=int, nargs="*", default=list(KS))
    ap.add_argument("--spaces", nargs="*", default=list(SPACES))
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
    floor = MatchedFloor(config)
    cache = Path(args.cache)

    encoders = sorted(floor.table)
    missing = [n for n in encoders if not (cache / ("E_%s.npy" % n)).exists()]
    if missing:
        raise SystemExit("REFUSING: no cache for %s" % missing)
    pairs = list(itertools.combinations(encoders, 2))
    same = {p for p in pairs if floor.table[p[0]] == floor.table[p[1]]}

    n = int(keep.sum())
    # Per-row sibling columns, used both to bar them from selection and to size the chance rate.
    by_patient: dict = {}
    for index, who in enumerate(patient):
        by_patient.setdefault(who, []).append(index)
    machine = np.asarray(stored["machine"])[keep].astype(int)

    def group_blocks(labels: np.ndarray) -> list:
        """Per row, the columns sharing its label. Built per GROUP, not per row.

        A per-row list comprehension over same-scanner columns would allocate ~5,000 indices for
        each of 12,058 rows. Grouping gives one index array per scanner, reused by every member.
        """
        members: dict = {}
        for index, value in enumerate(labels):
            members.setdefault(value, []).append(index)
        arrays = {value: np.asarray(rows, dtype=np.int64) for value, rows in members.items()}
        return [arrays[value] for value in labels]

    patient_blocks = group_blocks(patient)
    machine_blocks = group_blocks(machine)
    # Self is excluded separately by the -inf diagonal, so leaving i in its own block is harmless
    # and saves 12,058 array copies.
    both_blocks = [np.union1d(patient_blocks[i], machine_blocks[i]) for i in range(n)]
    sibling_counts = np.array([len(b) - 1 for b in patient_blocks])
    scanner_counts = np.array([len(b) - 1 for b in machine_blocks])
    both_counts = np.array([len(b) - 1 for b in both_blocks])
    import collections
    print("scanners: %s" % dict(collections.Counter(machine.tolist())), flush=True)
    print("same-scanner frames per row: mean %.1f min %d max %d"
          % (scanner_counts.mean(), scanner_counts.min(), scanner_counts.max()), flush=True)
    print("same-patient-or-scanner per row: mean %.1f" % both_counts.mean(), flush=True)

    ARMS = {"all_neighbours": (None, np.zeros(n, dtype=np.int64)),
            "siblings_barred": (patient_blocks, sibling_counts),
            "same_scanner_barred": (machine_blocks, scanner_counts),
            "both_barred": (both_blocks, both_counts)}
    print("%d frames, %d patients, siblings per frame: mean %.2f median %d max %d"
          % (n, len(by_patient), sibling_counts.mean(), int(np.median(sibling_counts)),
             int(sibling_counts.max())), flush=True)

    chance = {}
    for arm, (_, counts) in ARMS.items():
        chance[arm] = {k: float(np.mean(k / (n - 1 - counts))) for k in args.ks}
        print("chance [%-20s] %s" % (arm, {k: round(v, 6) for k, v in chance[arm].items()}),
              flush=True)

    record = {"design": __doc__, "ks": list(args.ks), "n_rows": n,
              "n_patients": len(by_patient),
              "siblings_per_frame": {"mean": float(sibling_counts.mean()),
                                     "median": float(np.median(sibling_counts)),
                                     "max": int(sibling_counts.max()),
                                     "min": int(sibling_counts.min())},
              "siblings_per_frame_scanner": {"mean": float(scanner_counts.mean())},
              "chance_per_arm": chance,
              "measure_source": "Huh et al. 2024 metrics.py, vendored; validated to 5.6e-17",
              "spaces": {}}

    for space in args.spaces:
        whitened = space.endswith("whitened") and not space.endswith("unwhitened")
        full = space.startswith("full")
        builder = ReleaseSpace(config, width=FULL_WIDTH_SENTINEL if full else 150,
                               prescale="standardise")
        print("\n================ %s" % space, flush=True)

        spaces_matrix, grams, neighbour_sets, retained = {}, {}, {}, {}
        for name in encoders:
            block = np.load(cache / ("E_%s.npy" % name))
            built = builder.build(name, block[keep] if len(block) == len(keep) else block)
            matrix = np.ascontiguousarray(
                built.whitened if whitened else built.unwhitened, dtype=np.float64)
            retained[name] = int(matrix.shape[1])
            spaces_matrix[name] = matrix
            grams[name] = matrix @ matrix.T
            for arm, (blocks_for_arm, _) in ARMS.items():
                neighbour_sets.setdefault(arm, {})[name] = top_k_indices(
                    grams[name], max(args.ks), blocks_for_arm)
            del block, built
        print("  retained widths %d..%d; Grams and %d neighbour sets per encoder built"
              % (min(retained.values()), max(retained.values()), len(ARMS)), flush=True)

        # The quantity the interpretation turns on: how much of an UNRESTRICTED neighbour set is
        # same-patient, per encoder, per k.
        fractions = {}
        for name in encoders:
            fractions[name] = {}
            for k in args.ks:
                picks = neighbour_sets["all_neighbours"][name][:, :k]
                hits = (patient[picks] == patient[:, None]).sum()
                fractions[name][str(k)] = float(hits) / (n * k)
        print("  same-patient fraction of the unrestricted neighbour set:", flush=True)
        print("    %-16s %s" % ("encoder", "  ".join("k=%-7d" % k for k in args.ks)), flush=True)
        for name in encoders:
            print("    %-16s %s" % (name, "  ".join("%-9.4f" % fractions[name][str(k)]
                                                    for k in args.ks)), flush=True)
        entry = {"retained_width": retained, "same_patient_fraction": fractions, "arms": {}}

        if space == "pc150_unwhitened":
            print("  regression check against the vendored reference:", flush=True)
            record["sanity_check"] = sanity_check(
                grams, spaces_matrix, pairs[:args.check_pairs], args.check_rows, args.seed)
            print("  reference check PASSED", flush=True)

        for arm in ARMS:
            neighbours = neighbour_sets[arm]
            arm_entry = {"ks": {}}
            for k in args.ks:
                ck_cross, ck_same, mk_cross, mk_same, cells = [], [], [], [], {}
                for left, right in pairs:
                    mk = mutual_knn_sparse(neighbours[left], neighbours[right], k)
                    ck = cknna_sparse(grams[left], grams[right],
                                      neighbours[left], neighbours[right], k)
                    cells["%s|%s" % (left, right)] = {"mutual_knn": mk, "cknna": ck}
                    if (left, right) in same:
                        mk_same.append(mk)
                        ck_same.append(ck)
                    else:
                        mk_cross.append(mk)
                        ck_cross.append(ck)
                arm_chance = chance[arm][k]
                arm_entry["ks"][str(k)] = {
                    "chance": arm_chance,
                    "mutual_knn": {"cross_architecture": block_stats(mk_cross),
                                   "same_architecture": block_stats(mk_same),
                                   "cross_over_chance": float(np.mean(mk_cross) / arm_chance)},
                    "cknna": {"cross_architecture": block_stats(ck_cross),
                              "same_architecture": block_stats(ck_same)},
                    "cells": cells}
                print("  [%-16s] k=%-3d mknn cross %.6f (%.1fx chance) same %.6f | "
                      "CKNNA cross %.6f same %.6f"
                      % (arm, k, np.mean(mk_cross),
                         np.mean(mk_cross) / arm_chance, np.mean(mk_same),
                         np.mean(ck_cross), np.mean(ck_same)), flush=True)
            entry["arms"][arm] = arm_entry
        record["spaces"][space] = entry
        del spaces_matrix, grams, neighbour_sets
        gc.collect()

    print("\n================ what survives each exclusion? mutual k-NN, cross-architecture")
    print("  %-20s %-4s %10s %10s %10s %10s"
          % ("space", "k", "all", "no-patient", "no-scanner", "neither"))
    for space in args.spaces:
        for k in args.ks:
            cells = []
            for arm in ("all_neighbours", "siblings_barred", "same_scanner_barred",
                        "both_barred"):
                cells.append(record["spaces"][space]["arms"][arm]["ks"][str(k)]
                             ["mutual_knn"]["cross_architecture"]["mean"])
            print("  %-20s %-4d %10.6f %10.6f %10.6f %10.6f" % (space, k, *cells))
    print("\n  the same, as a multiple of each arm's own chance rate")
    print("  %-20s %-4s %10s %10s %10s %10s"
          % ("space", "k", "all", "no-patient", "no-scanner", "neither"))
    for space in args.spaces:
        for k in args.ks:
            cells = [record["spaces"][space]["arms"][arm]["ks"][str(k)]
                     ["mutual_knn"]["cross_over_chance"]
                     for arm in ("all_neighbours", "siblings_barred",
                                 "same_scanner_barred", "both_barred")]
            print("  %-20s %-4d %9.1fx %9.1fx %9.1fx %9.1fx" % (space, k, *cells))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("KNN_SIBLINGS_DONE")


if __name__ == "__main__":
    main()
