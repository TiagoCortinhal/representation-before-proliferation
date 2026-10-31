#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Linear CKA and mutual k-NN between models, with a permuted floor and a within-category null.

Run::

    PYTHONPATH=src:scripts python scripts/run_cka.py \\
        --cache fp_emb_notext --labels fp_emb --out results/cka.json

Both are computed on the held-out rows of each patient fold for the 120 unordered model pairs, in
150 whitened components. The within-category null shuffles rows inside each scanner-by-plane cell.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import stitching
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.agreement.stitching import Stitching

SEED = 0


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--width", type=int, default=stitching.WIDTH)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored, False)
    plane = stored["plane"][keep].astype(int)
    machine = stored["machine"][keep].astype(int)
    patient = np.asarray(stored["patient"])[keep].astype(str)
    cell = np.asarray(["%d|%d" % (m, p) for m, p in zip(machine, plane)])

    encoders = FrameSource.available(args.cache, args.encoders)
    print(
        "%d encoders | %d frames | width %d | k %d"
        % (len(encoders), keep.sum(), args.width, args.k),
        flush=True,
    )
    spaces = Stitching().load_spaces(args.cache, encoders, keep, args.width)
    folds = stitching.patient_folds(plane, patient)
    pairs = list(itertools.combinations(sorted(spaces), 2))

    store: dict[str, dict] = {}
    rng = np.random.default_rng(SEED)
    for number, fold in enumerate(folds, start=1):
        started = time.time()
        rows = fold.test
        group = patient[rows]
        order = rng.permutation(len(rows))
        cell_order = stitching.within_cell_permutation(cell[rows], SEED)
        found = {
            name: stitching.neighbours_outside_group(spaces[name][rows], group, args.k)
            for name in spaces
        }
        for left, right in pairs:
            a, b = spaces[left][rows], spaces[right][rows]
            for measure, value in [
                ("mutual_knn", stitching.mutual_overlap(found[left], found[right])),
                (
                    "mutual_knn_permuted_floor",
                    stitching.permuted_overlap(found[left], found[right]),
                ),
                (
                    "mutual_knn_within_cell",
                    stitching.within_cell_overlap(found[left], found[right], cell_order),
                ),
                ("linear_cka", stitching.linear_cka(a, b)),
                ("linear_cka_permuted_floor", stitching.linear_cka(a[order], b)),
                ("linear_cka_within_cell", stitching.within_cell_cka(a, b, cell_order)),
            ]:
                store.setdefault(measure, {}).setdefault("|".join((left, right)), []).append(value)
        print(
            "  fold %d  %d pairs in %5.1f s" % (number, len(pairs), time.time() - started),
            flush=True,
        )

    pooled = {
        measure: {key: float(np.mean(values)) for key, values in table.items()}
        for measure, table in store.items()
    }
    means = {measure: float(np.mean(list(table.values()))) for measure, table in pooled.items()}
    result = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "width": args.width,
        "k": args.k,
        "folds": len(folds),
        "n_pairs": len(pairs),
        "encoders": encoders,
        "means": means,
        "per_pair": pooled,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str))
    print("wrote %s" % args.out, flush=True)
    for measure, value in means.items():
        print("  %-32s %.4f" % (measure, value))


if __name__ == "__main__":
    main()
