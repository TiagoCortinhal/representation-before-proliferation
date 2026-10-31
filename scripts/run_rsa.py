#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""RSA between every pair of models over the 17 scanner-by-plane categories, with its ceiling.

Run::

    PYTHONPATH=src:scripts python scripts/run_rsa.py \\
        --cache fp_emb_notext --labels fp_emb --out results/rsa.json

Each model's category centroids are taken in 150 whitened components. RSA is the Spearman
correlation of two models' centroid distances. The ceiling correlates one model's distances on two
random halves of the patients, averaged over 20 splits.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import rsa, stitching
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.agreement.stitching import Stitching


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--width", type=int, default=stitching.WIDTH)
    parser.add_argument("--min-cell", type=int, default=rsa.MIN_CELL)
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored, False)
    machine = stored["machine"][keep].astype(int)
    plane = stored["plane"][keep].astype(int)
    patient = np.asarray(stored["patient"])[keep].astype(str)

    cells = rsa.build_cells(
        machine,
        plane,
        [str(name) for name in stored["mach_names"]],
        [str(name) for name in stored["plane_names"]],
        args.min_cell,
    )
    inside = cells.keep
    code = cells.code[inside]
    order = np.unique(code)
    print(
        "%d categories, %d frames, dropped %s"
        % (len(cells.names), int(inside.sum()), cells.dropped or "nothing"),
        flush=True,
    )

    encoders = FrameSource.available(args.cache, args.encoders)
    spaces = {
        name: values[inside]
        for name, values in Stitching().load_spaces(args.cache, encoders, keep, args.width).items()
    }
    distances = {
        name: rsa.centroid_distances(values, code, order) for name, values in spaces.items()
    }
    per_model = {
        name: {"ceiling": rsa.split_half_ceiling(spaces[name], code, patient[inside], order)}
        for name in encoders
    }
    per_pair = [
        {"a": a, "b": b, "rsa": rsa.spearman(distances[a], distances[b])}
        for a, b in itertools.combinations(encoders, 2)
    ]
    summary = {
        "rsa": float(np.mean([row["rsa"] for row in per_pair])),
        "ceiling": float(np.nanmean([m["ceiling"] for m in per_model.values()])),
    }

    result = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "width": args.width,
        "min_cell": args.min_cell,
        "categories": list(cells.names),
        "dropped_categories": [list(d) for d in cells.dropped],
        "encoders": encoders,
        "per_model": per_model,
        "per_pair": per_pair,
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print("RSA %.4f | ceiling %.4f" % (summary["rsa"], summary["ceiling"]))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
