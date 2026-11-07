#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Calibration at cached-Gram cost, using `calibrate`'s own `perm_fn` hook. No fork.

**The diagnosis.** `calibrated_similarity.calibrate` does

    sobs = sim(X, Y)
    for k in range(K):
        pi = perm_fn(n, device)
        null[k] = sim(X, Y[pi])

so it hands the similarity function the PERMUTED FEATURE MATRIX, not the permutation. Any `sim`
written against features therefore rebuilds both Grams on every one of the K+1 calls -- including
`X @ X.T`, which never changes -- and the vendored `hsic_unbiased` then does a full `torch.mm`,
which is O(n^3). At n = 1500, d = 150, K = 200 and 120 pairs that is of order 400 Tflop per block,
which is the hours we measured; permuting a cached Gram is a two-axis gather and is of order
milliseconds.

**The fix, and it uses a documented parameter rather than a patched library.** `calibrate` accepts
`perm_fn`. Supplying our own lets us CAPTURE the permutation it drew, so `sim` can ignore its second
argument and instead index a Gram computed once per pair:

    L_perm = (Y[pi]) (Y[pi])^T = L[pi][:, pi]

which is exact, not an approximation. `sim` receives the features it always received and returns the
same number; only the route changes. The library is used unmodified and the public contract is
honoured -- `perm_fn` exists precisely so a caller can control the permutation.

**Two correctness guards, because this is a silent-wrong-answer shape if it drifts.**

1. The observed call arrives BEFORE any `perm_fn` call, so the captured permutation must be absent
   for it. `sim` therefore pops the captured value and treats absence as "unpermuted"; if a
   permutation were ever left over from a previous pair, the observed value would silently be a null
   draw. The queue is asserted empty at the start of every pair.
2. `verify_against_reference` recomputes a handful of calls the slow way, from features through the
   vendored metric, and raises unless they agree to `tol`. The speedup is worthless if the number
   changes, and the fast route is used for no reported value until that check passes in the same
   process.

`hsic_unbiased`'s `torch.mm(K_tilde, L_tilde)` term is also replaced by its exact identity
`sum_ij (K L)_ij = colsum(K) . rowsum(L)`, O(n^2) rather than O(n^3). That substitution has already
been measured equal to the pinned route to 3.3e-16 on this project and is the house form.
"""

from __future__ import annotations

import numpy as np
import torch


class PermutationCapture:
    """A `perm_fn` that records what it drew, so `sim` can permute a cached Gram instead."""

    def __init__(self, generator: torch.Generator):
        self.generator = generator
        self.pending: list = []

    def __call__(self, count: int, device) -> torch.Tensor:
        order = torch.randperm(count, device=device, generator=self.generator)
        self.pending.append(order)
        return order

    def take(self):
        """The permutation for the call about to happen, or None for the observed call."""
        return self.pending.pop(0) if self.pending else None

    def assert_empty(self, where: str) -> None:
        if self.pending:
            raise RuntimeError(
                "%d permutation(s) left unconsumed at %s. The observed value would be computed "
                "from a stale permutation and would silently be a null draw." % (len(self.pending),
                                                                                 where))


def centred_gram(matrix: np.ndarray) -> np.ndarray:
    """Gram of the row-centred features. Centring the FEATURES, not the Gram, is what CKA needs."""
    centred = matrix - matrix.mean(0, keepdims=True)
    return centred @ centred.T


def hsic_unbiased_fast(left: np.ndarray, right: np.ndarray) -> float:
    """Song et al. unbiased HSIC with the O(n^3) term replaced by its exact identity."""
    count = left.shape[0]
    if count < 4:
        return float("nan")
    a, b = left.copy(), right.copy()
    np.fill_diagonal(a, 0.0)
    np.fill_diagonal(b, 0.0)
    return float((float(np.sum(a * b))
                  + a.sum() * b.sum() / ((count - 1) * (count - 2))
                  - 2.0 * float(a.sum(axis=0) @ b.sum(axis=0)) / (count - 2))
                 / (count * (count - 3)))


def cka_from_grams(first: np.ndarray, second: np.ndarray, self_first: float,
                   self_second: float) -> float:
    cross = hsic_unbiased_fast(first, second)
    scale = np.sqrt(self_first * self_second)
    return float(cross / (scale + 1e-6)) if scale > 0 else float("nan")


def permuted(gram: np.ndarray, order: np.ndarray) -> np.ndarray:
    """`Y[pi] @ Y[pi].T` from a cached `Y @ Y.T`. Exact, and a gather rather than a product."""
    return gram[np.ix_(order, order)]


def make_cached_cka(left_matrix: np.ndarray, right_matrix: np.ndarray,
                    capture: PermutationCapture):
    """A `sim` for debiased linear CKA that permutes a cached Gram.

    Ignores its arguments by design: `calibrate` passes `Y[pi]` as features, and the captured
    permutation carries the same information at a gather's cost instead of a product's.
    """
    gram_left = centred_gram(left_matrix)
    gram_right = centred_gram(right_matrix)
    self_left = hsic_unbiased_fast(gram_left, gram_left)
    self_right_cache: dict = {}

    def sim(_x, _y) -> float:
        order = capture.take()
        if order is None:
            right, self_right = gram_right, self_right_cache.setdefault(
                "identity", hsic_unbiased_fast(gram_right, gram_right))
        else:
            index = order.cpu().numpy()
            right = permuted(gram_right, index)
            # Permuting rows and columns alike leaves the self term invariant, so it is reused
            # rather than recomputed: HSIC(PLP', PLP') == HSIC(L, L) for a permutation P.
            self_right = self_right_cache.setdefault(
                "identity", hsic_unbiased_fast(gram_right, gram_right))
        return cka_from_grams(gram_left, right, self_left, self_right)

    return sim


def verify_against_reference(left_matrix: np.ndarray, right_matrix: np.ndarray,
                            draws: int = 3, tol: float = 1e-9, seed: int = 0) -> dict:
    """Recompute `draws` permuted values the slow way and raise unless they agree.

    The slow way is the vendored metric on permuted FEATURES -- the route the fast path replaces --
    so this checks the substitution end to end rather than checking our own arithmetic twice.
    """
    from reference_metrics import AlignmentMetrics

    generator = torch.Generator().manual_seed(seed)
    capture = PermutationCapture(generator)
    sim = make_cached_cka(left_matrix, right_matrix, capture)

    left_tensor = torch.from_numpy(np.ascontiguousarray(left_matrix))
    right_tensor = torch.from_numpy(np.ascontiguousarray(right_matrix))

    deltas = []
    observed_fast = sim(left_tensor, right_tensor)
    observed_slow = float(AlignmentMetrics.unbiased_cka(
        left_tensor - left_tensor.mean(0, keepdim=True),
        right_tensor - right_tensor.mean(0, keepdim=True)))
    deltas.append(abs(observed_fast - observed_slow))

    for _ in range(draws):
        order = capture(len(left_matrix), left_tensor.device)
        fast = sim(left_tensor, right_tensor[order])
        slow = float(AlignmentMetrics.unbiased_cka(
            left_tensor - left_tensor.mean(0, keepdim=True),
            right_tensor[order] - right_tensor[order].mean(0, keepdim=True)))
        deltas.append(abs(fast - slow))
    capture.assert_empty("end of verify_against_reference")

    worst = float(max(deltas))
    out = {"n_checks": len(deltas), "max_abs_delta": worst, "tolerance": tol,
           "passed": bool(worst <= tol)}
    if not out["passed"]:
        raise SystemExit(
            "FAST CALIBRATION REJECTED: max |delta| %.3e against the vendored route exceeds %.1e. "
            "The speedup is worthless if the number changes; no reported value may use this path."
            % (worst, tol))
    return out


if __name__ == "__main__":
    import argparse
    import json
    import time
    from pathlib import Path

    import calibrated_similarity as cs

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--left", default="BiomedCLIP")
    ap.add_argument("--right", default="ConvNeXt-B")
    ap.add_argument("--rows", type=int, default=1500)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.space import ReleaseSpace
    from reference_metrics import AlignmentMetrics

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    keep = np.asarray(cohort.keep)
    builder = ReleaseSpace(config, width=150, prescale="standardise")
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(int(keep.sum()), size=args.rows, replace=False))

    spaces = {}
    for name in (args.left, args.right):
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))
        built = builder.build(name, block[keep] if len(block) == len(keep) else block)
        spaces[name] = np.ascontiguousarray(built.unwhitened[rows], dtype=np.float64)
    left_matrix, right_matrix = spaces[args.left], spaces[args.right]
    print("verifying on %s|%s at n=%d, d=%d"
          % (args.left, args.right, left_matrix.shape[0], left_matrix.shape[1]), flush=True)

    check = verify_against_reference(left_matrix, right_matrix, draws=3)
    print("  equality vs vendored route: max |delta| %.3e over %d checks -> %s"
          % (check["max_abs_delta"], check["n_checks"], "PASS" if check["passed"] else "FAIL"),
          flush=True)

    # Timed comparison: the slow route as the running job uses it, against the cached-Gram route.
    left_tensor = torch.from_numpy(left_matrix)
    right_tensor = torch.from_numpy(right_matrix)

    start = time.time()
    _ = cs.calibrate(left_tensor, right_tensor,
                     lambda a, b: AlignmentMetrics.unbiased_cka(a, b),
                     K=args.draws, alpha=0.05, smax=1.0,
                     generator=torch.Generator().manual_seed(0))
    slow_seconds = time.time() - start

    generator = torch.Generator().manual_seed(0)
    capture = PermutationCapture(generator)
    sim = make_cached_cka(left_matrix, right_matrix, capture)
    start = time.time()
    fast_result = cs.calibrate(left_tensor, right_tensor, sim, K=args.draws, alpha=0.05,
                               smax=1.0, generator=generator, perm_fn=capture)
    fast_seconds = time.time() - start
    capture.assert_empty("end of timed fast calibration")

    record = {"design": __doc__, "pair": "%s|%s" % (args.left, args.right),
              "rows": int(args.rows), "draws": int(args.draws),
              "equality_check": check,
              "slow_seconds_per_pair": slow_seconds,
              "fast_seconds_per_pair": fast_seconds,
              "speedup": slow_seconds / fast_seconds if fast_seconds > 0 else None,
              "fast_calibrated": float(fast_result[0]),
              "projected_block_seconds_slow": slow_seconds * 120,
              "projected_block_seconds_fast": fast_seconds * 120}
    print("  slow route %.3f s/pair -> %.1f min per 120-pair block"
          % (slow_seconds, slow_seconds * 120 / 60))
    print("  fast route %.3f s/pair -> %.1f min per 120-pair block"
          % (fast_seconds, fast_seconds * 120 / 60))
    print("  speedup %.0fx" % record["speedup"])
    record["provenance"] = config.provenance()
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % args.out)
    print("FAST_CALIBRATE_DONE")
