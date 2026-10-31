#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""RSA between each model and the downsampled images, the image-content baseline for RSA.

Run::

    PYTHONPATH=src:scripts python scripts/run_rsa_pixels.py \\
        --cache fp_emb_notext --labels fp_emb/fp_labels.npz --out results/rsa_pixels.json

The frames are converted to greyscale and resized to 32 x 32. Pixels and model features are
standardised and whitened in the same way, and the RSA is taken over the same 17 categories as
``run_rsa.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import rsa
from representation_analysis.experiments.agreement.stitching import prepare
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.experiments.frames.pixels import pixel_matrices
from representation_analysis.inputs import FrameSource


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=paths.cohort_root("FETAL_PLANES"))
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--side", type=int, default=32)
    parser.add_argument("--min-cell", type=int, default=rsa.MIN_CELL)
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored)
    plane = stored["plane"][keep].astype(int)
    machine = stored["machine"][keep].astype(int)

    features = {
        name: prepare(np.load(args.cache / ("E_%s.npy" % name))[keep])
        for name in args.encoders
        if (args.cache / ("E_%s.npy" % name)).exists()
    }
    cells = rsa.build_cells(
        machine,
        plane,
        [str(x) for x in stored["mach_names"]],
        [str(x) for x in stored["plane_names"]],
        args.min_cell,
    )
    inside = cells.keep
    code = cells.code[inside]
    order = np.unique(code)
    print("%d encoders, %d categories, %d frames" % (len(features), len(cells.names), inside.sum()))

    pixels = prepare(pixel_matrices(FrameSource.frame_paths(args.root, keep), [args.side])[args.side])
    pixel_distances = rsa.centroid_distances(pixels[inside], code, order)
    per_model = {
        name: float(
            rsa.spearman(rsa.centroid_distances(values[inside], code, order), pixel_distances)
        )
        for name, values in features.items()
    }
    mean = float(np.mean(list(per_model.values())))

    report = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "side": args.side,
        "rsa_against_downsampled_images_mean": mean,
        "per_model": per_model,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str))
    print("RSA against downsampled images %.4f" % mean)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
