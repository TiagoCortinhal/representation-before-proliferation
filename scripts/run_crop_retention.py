#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Random-into-trained retention when the random networks see cropped frames.

Run::

    PYTHONPATH=src:scripts python scripts/run_crop_retention.py \\
        --cache fp_emb_notext --labels fp_emb --masks masks \\
        --frames cone_frames_all.json --out results/crop_retention.json

The two random networks embed shorter-side crops of the text-filled frames. A ridge map from each
into a trained model of the same architecture is fitted on training patients and read by the
target's plane probe, divided by its own accuracy, over five patient-grouped folds in 150 whitened
components, in both directions. The stretched-frame values are read from
``configs/analysis.yaml``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.cohorts.fetal_planes import FetalPlanes
from representation_analysis.encoders import registry
from representation_analysis.encoders.loading import load as load_encoder
from representation_analysis.encoders.registry import Transform
from representation_analysis.experiments.agreement import stitching
from representation_analysis.experiments.frames.detector_masks import MaskStore, masking_transform
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.agreement.stitching import Stitching

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
PAIRS = (("ResNet50-random", "ResNet50"), ("ViT-B-random", "Sup-ViT-B"))
BETWEEN_TRAINED, BETWEEN_TRAINED_CORRECTED = 0.88, 0.85
BATCH = 32
MEASURES = ("random_into_trained", "random_into_trained_corrected", "trained_into_random")


def stretch_reference() -> dict[str, dict[str, float]]:
    """Read the stretch-arm values from the analysis config, in ``MEASURES`` order."""
    import yaml

    stored = yaml.safe_load((CONFIGS / "analysis.yaml").read_text())["crop_retention"]["stretch"]
    return {
        arch: {measure: float(stored[arch][measure]) for measure in MEASURES} for arch, _ in PAIRS
    }


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=paths.cohort_root("FETAL_PLANES"))
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--width", type=int, default=stitching.WIDTH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored, False)
    plane = stored["plane"][keep].astype(int)
    patient = np.asarray(stored["patient"])[keep].astype(str)
    frames = FetalPlanes(str(args.root)).cache_order()
    frame_paths = [str(p) for p in np.asarray(frames.paths)[keep]]
    listing = [r for r in json.loads(args.frames.read_text()) if r["cohort"] == "FETAL_PLANES"]
    prepare = masking_transform(
        MaskStore(args.masks, "FETAL_PLANES"),
        {str(r["path"]): int(r["index"]) for r in listing},
        "no-text",
    )
    folds = stitching.patient_folds(plane, patient)
    encoders = FrameSource.available(args.cache, args.encoders)
    trained = Stitching().load_spaces(args.cache, encoders, keep, args.width)

    stretch = stretch_reference()

    from PIL import Image

    report = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "width": args.width,
        "seed": args.seed,
        "between_trained_reference": BETWEEN_TRAINED,
        "architectures": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print("%d frames | %d trained targets" % (keep.sum(), len(encoders)), flush=True)

    for arch, counterpart in PAIRS:
        spec = registry.get(counterpart)
        options = dict(spec.options)
        options.update({"random_init": True, "seed": args.seed})
        spec = dataclasses.replace(spec, options=options, transform=Transform.SHORTER_SIDE_CROP)
        started = time.time()
        loaded = load_encoder(spec, args.device)
        rows = []
        for start in range(0, len(frame_paths), BATCH):
            chunk = frame_paths[start : start + BATCH]
            rows.append(
                np.asarray(
                    loaded.embed([prepare(Image.open(p), p) for p in chunk]), dtype=np.float32
                )
            )
        features = np.concatenate(rows, axis=0)
        del rows, loaded
        per_target = stitching.retention(
            stitching.whitened(features, args.width), trained, plane, folds
        )
        del features
        crop = {key: float(np.mean([v[key] for v in per_target.values()])) for key in MEASURES}
        report["architectures"][arch] = {
            "crop": crop,
            "stretch": stretch[arch],
            "change_random_into_trained": crop["random_into_trained"]
            - stretch[arch]["random_into_trained"],
            "per_target_crop": per_target,
        }
        print(
            "   %-16s stretch %.4f -> crop %.4f  (%+.4f) | corrected %.4f -> %.4f  (%.0f s)"
            % (
                arch,
                stretch[arch]["random_into_trained"],
                crop["random_into_trained"],
                crop["random_into_trained"] - stretch[arch]["random_into_trained"],
                stretch[arch]["random_into_trained_corrected"],
                crop["random_into_trained_corrected"],
                time.time() - started,
            ),
            flush=True,
        )
        args.out.write_text(json.dumps(report, indent=1, default=str))

    mean_crop = float(
        np.mean([b["crop"]["random_into_trained"] for b in report["architectures"].values()])
    )
    mean_stretch = float(
        np.mean([b["stretch"]["random_into_trained"] for b in report["architectures"].values()])
    )
    report["summary"] = {
        "random_into_trained_stretch": mean_stretch,
        "random_into_trained_crop": mean_crop,
        "change": mean_crop - mean_stretch,
        "gap_against_between_trained_stretch": BETWEEN_TRAINED - mean_stretch,
        "gap_against_between_trained_crop": BETWEEN_TRAINED - mean_crop,
        "reading": (
            "the convergence reference is unchanged by the crop, so the 0.50 the paper "
            "quotes is not a geometry artefact"
            if abs(mean_crop - mean_stretch) <= 0.05
            else "the crop moves the convergence reference by more than 0.05; the paper's 0.50 "
            "depends on the input geometry and both values must be given"
        ),
    }
    args.out.write_text(json.dumps(report, indent=1, default=str))
    print("\nwrote %s" % args.out, flush=True)
    print(
        "  stretch %.4f -> crop %.4f (%+.4f) against the between-trained %.2f"
        % (mean_stretch, mean_crop, mean_crop - mean_stretch, BETWEEN_TRAINED)
    )
    print("  %s" % report["summary"]["reading"])


if __name__ == "__main__":
    main()
