#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""RAW RBF-CKA, all 120 pairs block-wise, against a permutation null. No floor anywhere.

Job 5527622 reported RBF against the architecture-matched floor, which stopped being a reference
before it finished. This restates the same measure against the reference that survived -- a row
permutation null -- and adds the same-architecture block, which 5527622 did not compute.

Three bandwidths at 0.2, 0.4 and 0.8 times **each set's own median pairwise distance**
(Kornblith et al. 2019), so the kernel adapts to each representation's scale rather than imposing
one. The median is printed per set per space, because a bandwidth multiplier is only interpretable
beside the distance it multiplies.

**Why the null is per pair and not global.** A permutation null for RBF-CKA depends on the
bandwidth, which depends on each set's median distance, which differs per encoder and per space. A
single pooled null would be an average over kernels of different widths and would not calibrate any
individual cell. So each sampled pair gets its own null, and they are summarised per
(space, bandwidth) rather than collapsed across them.

**Why a SAMPLE of pairs and not all 120.** Permuting a 12,058 x 12,058 Gram costs a two-axis fancy
index -- 1.16 GB gathered twice per draw -- so the full set at useful draw counts is hours. The null
here is estimated on a fixed random sample of pairs (seeded, so it is reproducible and reportable),
and the report NAMES the sample size rather than implying the null was computed everywhere.
A capped null that says so is honest; a capped null that reads as complete is not.

The permuted statistic uses `K_c` and `L_c[perm][:, perm]`: permuting the ROWS of one
representation destroys the correspondence between the two sets while preserving each one's own
geometry exactly, which is what "no relationship at this sample size and dimensionality" means. The
alternative -- re-embedding shuffled images -- would change both at once.

Centring is written as the four-term form `K - rowmean - colmean + grandmean` rather than
`H @ K @ H`. They are the same matrix; the first is O(n^2) and the second O(n^3), and at n = 12,058
that is the difference between seconds and hours. This is the second time that substitution has
mattered on this project, so it is now the house style.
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

SCALES = (0.2, 0.4, 0.8)


def centred(gram: np.ndarray) -> np.ndarray:
    """Double-centred Gram in O(n^2). See the module docstring on the four-term form."""
    rows = gram.mean(axis=0, keepdims=True)
    cols = gram.mean(axis=1, keepdims=True)
    return gram - rows - cols + gram.mean()


def hsic(first_centred: np.ndarray, second_centred: np.ndarray) -> float:
    count = first_centred.shape[0]
    return float(np.sum(first_centred * second_centred)) / (count - 1) ** 2


def squared_distances(matrix: np.ndarray) -> np.ndarray:
    norms = np.einsum("ij,ij->i", matrix, matrix)
    out = norms[:, None] + norms[None, :] - 2.0 * (matrix @ matrix.T)
    np.maximum(out, 0.0, out=out)
    return out


def rbf_gram(distances: np.ndarray, median: float, scale: float) -> np.ndarray:
    """exp(-d^2 / (2 * (scale * median)^2)), the Kornblith parameterisation."""
    width = scale * median
    return np.exp(-distances / (2.0 * width * width))


def block_stats(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(len(array)), "mean": float(array.mean()),
            "median": float(np.median(array)), "sd": float(array.std(ddof=1)),
            "min": float(array.min()), "max": float(array.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--width", type=int, default=150)
    ap.add_argument("--null-pairs", type=int, default=10,
                    help="pairs sampled for the null; the report names this count")
    ap.add_argument("--draws", type=int, default=10, help="permutation draws per sampled pair")
    ap.add_argument("--seed", type=int, default=0)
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
    cross = [p for p in pairs if p not in same]
    print("%d encoders, %d pairs (%d same, %d cross), space: standardised / %d PCs"
          % (len(encoders), len(pairs), len(same), len(cross), args.width), flush=True)

    rng = np.random.default_rng(args.seed)
    sampled = [cross[i] for i in rng.choice(len(cross), size=min(args.null_pairs, len(cross)),
                                            replace=False)]
    print("null estimated on %d of %d cross pairs, %d draws each: %s"
          % (len(sampled), len(cross), args.draws,
             ["%s|%s" % p for p in sampled]), flush=True)

    record = {"design": __doc__, "scales": list(SCALES), "width": args.width,
              "n_rows": int(keep.sum()), "encoders": encoders,
              "null_pairs_sampled": ["%s|%s" % p for p in sampled],
              "null_pairs_sampled_count": len(sampled),
              "null_pairs_total_cross": len(cross),
              "null_draws_per_pair": args.draws,
              "null_coverage_note": "the null is a SAMPLE, not all 120 pairs; see "
                                    "null_pairs_sampled_count against null_pairs_total_cross",
              "reference": "row permutation null; the architecture-matched floor is NOT used",
              "spaces": {}}

    for whitened in (False, True):
        label = "whitened" if whitened else "unwhitened"
        print("\n================ %s" % label, flush=True)

        distances, medians = {}, {}
        for name in encoders:
            block = np.load(cache / ("E_%s.npy" % name))
            built = builder.build(name, block[keep] if len(block) == len(keep) else block)
            matrix = np.ascontiguousarray(
                (built.whitened if whitened else built.unwhitened), dtype=np.float64)
            distances[name] = squared_distances(matrix)
            # Median of the OFF-DIAGONAL distances: the diagonal is exactly zero by construction
            # and including n of them drags the median down by a fixed amount that depends only on
            # the sample size.
            upper = distances[name][np.triu_indices(len(matrix), k=1)]
            medians[name] = float(np.sqrt(np.median(upper)))
            del block, built, matrix, upper
        print("  median distances %.4f to %.4f over the %d sets"
              % (min(medians.values()), max(medians.values()), len(medians)), flush=True)
        record["spaces"][label] = {"median_distance": medians, "scales": {}}

        for scale in SCALES:
            grams = {n: centred(rbf_gram(distances[n], medians[n], scale)) for n in encoders}
            selfterm = {n: hsic(grams[n], grams[n]) for n in encoders}

            def cka(a: str, b: str) -> float:
                denominator = np.sqrt(selfterm[a] * selfterm[b])
                return float(hsic(grams[a], grams[b]) / denominator) if denominator > 0 else (
                    float("nan"))

            values, cross_values, same_values = {}, [], []
            for left, right in pairs:
                value = cka(left, right)
                values["%s|%s" % (left, right)] = value
                (same_values if (left, right) in same else cross_values).append(value)

            nulls = []
            for left, right in sampled:
                for _ in range(args.draws):
                    order = rng.permutation(len(keep.nonzero()[0]))
                    shuffled = grams[right][np.ix_(order, order)]
                    denominator = np.sqrt(selfterm[left] * selfterm[right])
                    nulls.append(float(hsic(grams[left], shuffled) / denominator)
                                 if denominator > 0 else float("nan"))
                    del shuffled

            null = np.asarray(nulls, dtype=np.float64)
            entry = {"cross_architecture": block_stats(cross_values),
                     "same_architecture": block_stats(same_values),
                     "permutation_null_mean": float(null.mean()),
                     "permutation_null_sd": float(null.std(ddof=1)),
                     "permutation_null_975": float(np.quantile(null, 0.975)),
                     "permutation_null_max": float(null.max()),
                     "cross_over_null": float(np.mean(cross_values) / null.mean())
                     if null.mean() > 0 else float("inf"),
                     "n_cross_above_null_975": int(
                         (np.asarray(cross_values) > np.quantile(null, 0.975)).sum()),
                     "pairs": values}
            record["spaces"][label]["scales"][str(scale)] = entry
            print("  scale %.1f  cross %+.6f (n=%d)  same %+.6f (n=%d)  null %+.6f "
                  "[97.5%% %+.6f]  cross/null %.1fx  %d/%d cross above null"
                  % (scale, entry["cross_architecture"]["mean"], entry["cross_architecture"]["n"],
                     entry["same_architecture"]["mean"], entry["same_architecture"]["n"],
                     entry["permutation_null_mean"], entry["permutation_null_975"],
                     entry["cross_over_null"], entry["n_cross_above_null_975"], len(cross_values)),
                  flush=True)
            del grams, selfterm
            gc.collect()

        del distances
        gc.collect()

    print("\n================ raw RBF-CKA against the permutation null, no floor")
    print("  %-12s %6s %12s %12s %12s %10s"
          % ("space", "scale", "cross", "same", "null", "cross/null"))
    for label in ("unwhitened", "whitened"):
        for scale in SCALES:
            e = record["spaces"][label]["scales"][str(scale)]
            print("  %-12s %6.1f %12.6f %12.6f %12.6f %9.1fx"
                  % (label, scale, e["cross_architecture"]["mean"],
                     e["same_architecture"]["mean"], e["permutation_null_mean"],
                     e["cross_over_null"]))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("RBF_RAW_NULL_DONE")


if __name__ == "__main__":
    main()
