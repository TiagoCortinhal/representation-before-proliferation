#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Retention of a linear map from downsampled pixels into each model, the image-content baseline.

Run::

    PYTHONPATH=src:scripts python scripts/run_pixel_convergence.py \\
        --masks masks --frames cone_frames_all.json --out results/pixel_convergence.json

Frames are text-filled as for the embeddings, converted to greyscale and resized to 32 x 32, then
reduced to 150 whitened components fitted label-free on all rows. A ridge map from the pixels to
each model is fitted on training patients and read by the model's own plane probe; retention is
that accuracy over the model's own accuracy, averaged over patient-grouped folds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import stitching
from representation_analysis.experiments.frames.detector_masks import MaskStore
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.experiments.frames.pixels import detector_transform, pixel_matrices
from representation_analysis.config import Config
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.agreement.stitching import Stitching

SIDE = 32
CONDITION = "no-text"


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=paths.cohort_root("FETAL_PLANES"))
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--width", type=int, default=stitching.WIDTH)
    parser.add_argument("--masks", type=Path, required=True, help="the text-mask store")
    parser.add_argument("--frames", type=Path, required=True, help="the frame listing")
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def one_direction(source: np.ndarray, target: np.ndarray, plane: np.ndarray, folds: list,
                  config: Config | None = None) -> dict:
    """Retention of a ridge map from source into target, averaged over folds.

    Chance for the corrected ratio is the declared plane count, which is what the retired
    ``probing.corrected`` default of 1/6 was; it is read from the config here so that the
    correction and the probe cannot disagree about how many planes there are.
    """
    probes_config = (config or Config()).probes
    planes = probes_config.plane_classes

    def corrected(value: float) -> float:
        return probes_config.corrected(value, planes)

    stitched, own = [], []
    for fold in folds:
        mapping = stitching.RidgeMap.fit(source[fold.train], target[fold.train])
        probe = stitching.plane_probe(target[fold.train], plane[fold.train])
        mapped = mapping.apply(source[fold.test])
        stitched.append(ProbeSuite.balanced_accuracy(plane[fold.test], probe.predict(mapped)))
        own.append(ProbeSuite.balanced_accuracy(plane[fold.test], probe.predict(target[fold.test])))
    s, o = float(np.mean(stitched)), float(np.mean(own))
    return {
        "stitched": s,
        "target_own": o,
        "retention": s / o if o > 0 else float("nan"),
        "corrected_retention": (corrected(s) / corrected(o) if corrected(o) > 0 else float("nan")),
    }


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored, False)
    plane = stored["plane"][keep].astype(int)
    patient = np.asarray(stored["patient"])[keep].astype(str)

    encoders = FrameSource.available(args.cache, args.encoders)
    print("%d encoders | %d frames | width %d" % (len(encoders), keep.sum(), args.width))

    started = time.time()
    store = MaskStore(args.masks, "FETAL_PLANES")
    listing = [r for r in json.loads(args.frames.read_text()) if r["cohort"] == "FETAL_PLANES"]
    index_of = {str(r["path"]): int(r["index"]) for r in listing}
    prepare = detector_transform(store, index_of, CONDITION)
    pixels = pixel_matrices(FrameSource.frame_paths(args.root, keep), [SIDE], prepare)[SIDE]
    print("  pixels read in %.0f s" % (time.time() - started), flush=True)
    pixel = stitching.whitened(pixels, args.width)
    del pixels

    spaces = Stitching().load_spaces(args.cache, encoders, keep, args.width)
    folds = stitching.patient_folds(plane, patient)

    rows = {}
    for name in encoders:
        rows[name] = {"pixels_into_model": one_direction(pixel, spaces[name], plane, folds)}
        print(
            "    %-14s retention %.4f" % (name, rows[name]["pixels_into_model"]["retention"]),
            flush=True,
        )
    summary = {
        "pixels_into_model_retention": float(
            np.mean([r["pixels_into_model"]["retention"] for r in rows.values()])
        ),
        "pixels_into_model_corrected": float(
            np.mean([r["pixels_into_model"]["corrected_retention"] for r in rows.values()])
        ),
    }
    result = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "width": args.width,
        "detector_condition": CONDITION,
        "encoders": encoders,
        "arms": {"%dx%d" % (SIDE, SIDE): {"per_model": rows, "summary": summary}},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    retention = summary["pixels_into_model_retention"]
    print("\nretention from %dx%d pixels: %.4f" % (SIDE, SIDE, retention))
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
