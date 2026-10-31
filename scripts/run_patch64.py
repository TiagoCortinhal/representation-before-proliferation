#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Scanner decodability from a 64-pixel window cut inside the tissue.

Run::

    PYTHONPATH=src:scripts python scripts/run_patch64.py \\
        --cache fp_emb_notext --labels fp_emb --masks masks \\
        --frames cone_frames_all.json --out patch64_light.json

The patch has no frame outline, margin or aspect. Two arms:

``canvas``: the frame is stretched to 256 x 256 and the patch cut from it. The window then covers
a fixed fraction of each scanner's frame, and its speckle is resampled by scanner-specific factors.

``native``: the patch is cut from the native frame, then upsampled. This removes the anisotropy
but not the difference in tissue area per pixel, since FETAL PLANES has no pixel spacing.

A probe on the patch's mean, standard deviation and 16-bin histogram is reported beside each model.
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
from representation_analysis.experiments.frames.detector_masks import MaskStore, masking_transform
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.config import Config
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource

TRAINED = ("FetalCLIP", "DINOv2-B", "ResNet50", "USFM")
RANDOM = (("ResNet50-random", "ResNet50"), ("ViT-B-random", "Sup-ViT-B"))
MACHINE_CHANCE = 1.0 / 3.0
CANVAS, PATCH, TRIES, MIN_MEAN = 256, 64, 25, 25
BATCH = 32
CARRIES, DOES_NOT, MARGIN_OVER_STATS = 0.50, 0.20, 0.20


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=paths.cohort_root("FETAL_PLANES"))
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=list(TRAINED))
    parser.add_argument("--penalty", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def corrected(value: float, chance: float = MACHINE_CHANCE) -> float:
    return (value - chance) / (1.0 - chance)


def tissue_box(grey: np.ndarray, thr: int = 10, frac: float = 0.02):
    """Bounding box of the rows and columns with more than ``frac`` pixels above ``thr``."""
    mask = grey > thr
    rows = np.flatnonzero(mask.mean(1) > frac)
    cols = np.flatnonzero(mask.mean(0) > frac)
    if len(rows) < 8 or len(cols) < 8:
        return 0, grey.shape[0], 0, grey.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def cut_patch(grey: np.ndarray, rng) -> np.ndarray:
    """Cut one window: the first of 25 tries with mean > 25, else the brightest."""
    r0, r1, c0, c1 = tissue_box(grey)
    best = None
    for _ in range(TRIES):
        if r1 - r0 <= PATCH or c1 - c0 <= PATCH:
            break
        i = rng.integers(r0, r1 - PATCH)
        j = rng.integers(c0, c1 - PATCH)
        window = grey[i : i + PATCH, j : j + PATCH]
        if window.mean() > MIN_MEAN:
            return window
        if best is None or window.mean() > best.mean():
            best = window
    if best is None:
        half = PATCH // 2
        mid_r, mid_c = grey.shape[0] // 2, grey.shape[1] // 2
        best = grey[mid_r - half : mid_r + half, mid_c - half : mid_c + half]
    return best


def patches(frame_paths, prepare, arm: str, seed: int) -> tuple:
    """Cut one masked patch per frame and return the patches and their summary statistics."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    images, stats = [], np.zeros((len(frame_paths), 18), dtype=np.float64)
    for row, path in enumerate(frame_paths):
        masked = prepare(Image.open(path), path).convert("L")
        if arm == "canvas":
            masked = masked.resize((CANVAS, CANVAS), Image.BICUBIC)
        grey = np.asarray(masked, dtype=np.uint8)
        window = cut_patch(grey, rng)
        hist, _ = np.histogram(window, bins=16, range=(0, 255), density=True)
        stats[row] = np.concatenate([[window.mean(), window.std()], hist])
        images.append(
            Image.fromarray(window).resize((CANVAS, CANVAS), Image.BICUBIC).convert("RGB")
        )
    return images, stats


def embed(spec, images, device) -> np.ndarray:
    loaded = load_encoder(spec, device)
    rows = []
    for start in range(0, len(images), BATCH):
        rows.append(np.asarray(loaded.embed(images[start : start + BATCH]), dtype=np.float32))
    return np.concatenate(rows, axis=0)


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored, False)
    machine = stored["machine"][keep].astype(int)
    patient = np.asarray(stored["patient"])[keep].astype(str)
    names = [str(v) for v in stored["mach_names"]]
    cohort = FetalPlanes(str(args.root))
    frames = cohort.cache_order()
    frame_paths = [str(p) for p in np.asarray(frames.paths)[keep]]
    listing = [r for r in json.loads(args.frames.read_text()) if r["cohort"] == "FETAL_PLANES"]
    prepare = masking_transform(
        MaskStore(args.masks, "FETAL_PLANES"),
        {str(r["path"]): int(r["index"]) for r in listing},
        "no-text",
    )
    probe = ProbeSuite(Config().with_probes(logistic_c=args.penalty))

    import pandas as pd

    columns = list(pd.read_csv(cohort.csv, sep=";", nrows=1).columns)
    report = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "seed": args.seed,
        "patch_rule": {
            "size": PATCH,
            "per_frame": 1,
            "tries": TRIES,
            "accept_if_mean_above": MIN_MEAN,
            "position": "uniform inside the tissue bounding box",
            "upsampled_to": CANVAS,
            "canvas_arm": "frame STRETCHED to %d x %d first, as abl_analyze did" % (CANVAS, CANVAS),
            "native_arm": "patch cut from the native frame, no prior resize",
        },
        "pixel_spacing": {
            "available": False,
            "released_columns": columns,
            "note": "FETAL PLANES is PNG with no DICOM and the released table "
            "carries no spacing column, so an equal-tissue-area patch "
            "is not constructible from this cohort's own metadata. The "
            "Multicentre-Fetal-Biometry release has a per-image "
            "px_to_mm for 3,090 of these frames, a quarter of the set",
        },
        "arms": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.out.write_text(json.dumps(report, indent=1, default=str))

    print("%d frames | released columns: %s" % (keep.sum(), columns), flush=True)
    save()

    for arm in ("canvas", "native"):
        started = time.time()
        images, stats = patches(frame_paths, prepare, arm, args.seed)
        guess = probe.out_of_fold(stats, machine, patient)
        from_stats = corrected(float(ProbeSuite.balanced_accuracy(machine, guess)))
        block = {"patch_statistics_only": from_stats, "per_model": {}}
        print(
            "  %-7s patches cut in %.0f s | scanner from the patch's own statistics alone: %.4f"
            % (arm, time.time() - started, from_stats),
            flush=True,
        )
        for name in args.models:
            features = embed(registry.get(name), images, args.device)
            guess = probe.out_of_fold(features, machine, patient)
            block["per_model"][name] = corrected(float(ProbeSuite.balanced_accuracy(machine, guess)))
            del features
            print(
                "     %-16s %.4f  (over statistics %+.4f)"
                % (name, block["per_model"][name], block["per_model"][name] - from_stats),
                flush=True,
            )
        for label, counterpart in RANDOM:
            spec = registry.get(counterpart)
            options = dict(spec.options)
            options.update({"random_init": True, "seed": args.seed})
            features = embed(dataclasses.replace(spec, options=options), images, args.device)
            guess = probe.out_of_fold(features, machine, patient)
            block["per_model"][label] = corrected(float(ProbeSuite.balanced_accuracy(machine, guess)))
            del features
            print(
                "     %-16s %.4f  (random weights)" % (label, block["per_model"][label]), flush=True
            )
        report["arms"][arm] = block
        save()
        del images, stats

    for arm, block in report["arms"].items():
        trained = [block["per_model"][n] for n in args.models]
        over = [v - block["patch_statistics_only"] for v in trained]
        if min(trained) >= CARRIES and min(over) >= MARGIN_OVER_STATS:
            label = (
                "tissue carries it: at least %.2f in %d of %d and at least %.2f above the "
                "patch-statistics probe" % (CARRIES, len(trained), len(trained), MARGIN_OVER_STATS)
            )
        elif sum(v <= DOES_NOT for v in trained) >= 2:
            label = (
                "it does not: at most %.2f in %d models, so geometry and layout carry most of "
                "the scanner signal" % (DOES_NOT, sum(v <= DOES_NOT for v in trained))
            )
        else:
            label = "numbers only"
        random_mean = float(np.mean([block["per_model"][k] for k, _ in RANDOM]))
        block["reading"] = {
            "label": label,
            "trained_mean": float(np.mean(trained)),
            "trained_min": float(min(trained)),
            "random_mean": random_mean,
            "trained_minus_random": float(np.mean(trained)) - random_mean,
            "does_training_add_tissue_reading": (
                "yes"
                if float(np.mean(trained)) - random_mean >= 0.10
                else "no measurable difference"
            ),
        }
    save()
    print("\nwrote %s" % args.out, flush=True)
    for arm, block in report["arms"].items():
        r = block["reading"]
        print(
            "  %-7s %s | trained mean %.4f, random mean %.4f, difference %+.4f -> %s"
            % (
                arm,
                r["label"],
                r["trained_mean"],
                r["random_mean"],
                r["trained_minus_random"],
                r["does_training_add_tissue_reading"],
            )
        )


if __name__ == "__main__":
    main()
