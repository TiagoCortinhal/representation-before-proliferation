#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Mutual k-NN among randomly initialised encoders, as a COMPARATOR against the published 0.036.

Tayebi Arasteh et al. publish 0.036 for a randomly initialised network under their convention
(k = 0.4% of n, within modality). Our k = 49 at n = 12,058 is 0.4064%, so our value is directly
comparable without adjustment -- which is the whole reason this is worth computing.

**This is a COMPARATOR, not a normaliser. No value is divided by it.** That distinction is the one
the matched-floor baseline failed: subtracting an untrained baseline injected 82% of the
between-encoder spread (floor vs twin generic similarity R^2 0.976, raw vs floor R^2 0.018). The
number here sits beside ours in a band, and nothing is corrected by it.

Computed on the same cohort rows, the same 150-component standardised space and the same validated
sparse implementation as the trained panel, so the only thing that differs is the weights.

The 0.4% fraction is also reported as its own k alongside k = 49, because the two differ by one
neighbour (round(0.004 x 12058) = 48) and a reader checking the convention should see both.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.matched_floor import AVAILABLE_UNTRAINED
from representation_analysis.space import ReleaseSpace

PUBLISHED = {
    "random_init": 0.036,
    "chest_radiograph_public_mean": 0.091,
    "mammography_public_mean": 0.091,
    "histopathology_public_max": 0.300,
    "same_recipe_low": 0.245,
    "same_recipe_high": 0.603,
}
"""Tayebi Arasteh et al. (arXiv 2607.20274), within-modality mutual k-NN at k = 0.4% of n."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--twins", required=True)
    ap.add_argument("--ks", type=int, nargs="*", default=[48, 49])
    ap.add_argument("--space", default="unwhitened", choices=("unwhitened", "whitened"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from knn_measures import top_k_indices, mutual_knn_sparse, cknna_sparse

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    keep = np.asarray(cohort.keep)
    builder = ReleaseSpace(config, width=150, prescale="standardise")
    directory = Path(args.twins)
    n_total = int(keep.sum())

    def twin_path(key: str):
        for pattern in (key, key.replace("random_", ""), key.replace("-random_s", "_s")):
            candidate = directory / ("E_%s.npy" % pattern)
            if candidate.exists():
                return candidate
        return None

    found, architecture = {}, {}
    for key, arch in sorted(AVAILABLE_UNTRAINED.items()):
        path = twin_path(key)
        if path is None:
            print("  %-26s NO FILE" % key, flush=True)
            continue
        found[key] = path
        architecture[key] = arch
    if len(found) < 2:
        raise SystemExit("REFUSING: %d twins on disk, need at least 2" % len(found))
    print("%d untrained twins found, %d architectures"
          % (len(found), len(set(architecture.values()))), flush=True)

    grams, knn = {}, {}
    top = max(args.ks)
    for key, path in found.items():
        block = np.load(path)
        built = builder.build(key, block[keep] if len(block) == len(keep) else block)
        matrix = np.ascontiguousarray(
            built.whitened if args.space == "whitened" else built.unwhitened, dtype=np.float64)
        grams[key] = matrix @ matrix.T
        knn[key] = top_k_indices(grams[key], top)
        del block, built, matrix
    print("  %d Grams and %d-NN built" % (len(grams), top), flush=True)

    keys = sorted(found)
    pairs = list(itertools.combinations(keys, 2))
    cross = [p for p in pairs if architecture[p[0]] != architecture[p[1]]]
    same = [p for p in pairs if architecture[p[0]] == architecture[p[1]]]
    print("  %d twin pairs: %d cross-architecture, %d same" % (len(pairs), len(cross), len(same)),
          flush=True)

    record = {"design": __doc__, "space": args.space, "n_rows": n_total,
              "twins": keys, "architecture": architecture,
              "published": PUBLISHED,
              "role": "COMPARATOR ONLY -- no reported value is divided by this",
              "ks": {}}

    for k in args.ks:
        fraction = k / n_total
        mk_cross = [mutual_knn_sparse(knn[a], knn[b], k) for a, b in cross]
        mk_same = [mutual_knn_sparse(knn[a], knn[b], k) for a, b in same] if same else []
        ck_cross = [cknna_sparse(grams[a], grams[b], knn[a], knn[b], k) for a, b in cross]
        entry = {"k": k, "neighbourhood_fraction": fraction,
                 "chance": k / (n_total - 1),
                 "mutual_knn_cross_mean": float(np.mean(mk_cross)),
                 "mutual_knn_cross_sd": float(np.std(mk_cross, ddof=1)),
                 "mutual_knn_cross_min": float(np.min(mk_cross)),
                 "mutual_knn_cross_max": float(np.max(mk_cross)),
                 "mutual_knn_same_mean": float(np.mean(mk_same)) if mk_same else None,
                 "cknna_cross_mean": float(np.mean(ck_cross)),
                 "n_cross_pairs": len(cross)}
        entry["vs_published_random_init"] = (entry["mutual_knn_cross_mean"]
                                             - PUBLISHED["random_init"])
        record["ks"][str(k)] = entry
        print("  k=%-4d (%.4f%% of n)  mutual k-NN cross %.6f [%.6f-%.6f]  "
              "CKNNA cross %.6f  vs published 0.036: %+.6f"
              % (k, 100 * fraction, entry["mutual_knn_cross_mean"],
                 entry["mutual_knn_cross_min"], entry["mutual_knn_cross_max"],
                 entry["cknna_cross_mean"], entry["vs_published_random_init"]), flush=True)

    print("\n================ the published band, with our untrained value placed in it")
    print("  %-40s %10s" % ("quantity", "mutual k-NN"))
    for label, value in sorted(PUBLISHED.items(), key=lambda kv: kv[1]):
        print("  %-40s %10.3f" % (label.replace("_", " "), value))
    for k in args.ks:
        print("  %-40s %10.6f" % ("OURS, untrained twins, k=%d" % k,
                                  record["ks"][str(k)]["mutual_knn_cross_mean"]))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("RANDOM_INIT_BASELINE_DONE")


if __name__ == "__main__":
    main()
