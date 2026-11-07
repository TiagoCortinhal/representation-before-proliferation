#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Pooled features for all sixteen encoders with PER-IMAGE INTENSITY NORMALISATION.

Brightness is the largest component of the shared subspace (+0.2347 corrected margin, ahead of
scanner and operator at +0.1654). Erasing a linear direction in feature space afterwards is a weaker
intervention than removing the quantity at the input, and a reviewer asking "did you normalise
intensity?" currently gets "no". This arm answers it.

**Per-image z-scoring over RETAINED pixels, chosen over CLAHE and the reason matters.** It inverts
the exact definition of the quantity we measured -- `brightness = mean 8-bit grey level over the
pixels the no-text mask retains` -- so if the content ranking collapses, the collapse attributes
cleanly to the mean grey level. CLAHE is the ultrasound convention but redistributes local contrast
as well, so a collapse under CLAHE would not identify what caused it. CLAHE is held in reserve.

**Applied AFTER the cone mask and BEFORE the encoder**, which is the only ordering that makes the
statistic match: normalising before masking would let the burned-in text and the black surround
drive the mean and standard deviation.

**The honest limitation, stated here rather than discovered later: the encoders consume 8-bit
images, so a true zero-mean unit-variance array cannot be handed to them.** The transform therefore
z-scores over retained pixels and then applies a fixed affine remap to 8-bit -- target mean 128,
target standard deviation 48 -- clipping at 0 and 255, i.e. at +/-2.67 standard deviations. So the
first two moments are equalised across images exactly, and the cost is re-quantisation plus
clipping of the extreme tail. `--clip-report` records what fraction of retained pixels clipped, so
the cost is measured rather than assumed negligible.

**`retained` is `array > 0`, the same convention brightness used.** Genuinely black pixels inside
the cone are therefore treated as masked. That is imperfect in isolation but it is the RIGHT choice
here: the normalisation must invert the quantity the measurement defined, and using a different
retention rule would leave a residual that is neither the measured brightness nor zero.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from representation_analysis.config import Config

TARGET_MEAN = 128.0
TARGET_SD = 48.0
"""8-bit remap targets. 48 puts +/-2.67 sd inside [0, 255], so clipping touches the far tail only."""


def normalising_transform(base, statistics: dict):
    """`base` composed with per-image z-scoring over retained pixels, returning a PIL image."""

    def apply_to(image, path):
        masked = base(image, path)
        mode = masked.mode
        array = np.asarray(masked.convert("L"), dtype=np.float64)
        retained = array > 0
        count = int(retained.sum())
        if count < 2:
            statistics["skipped"] += 1
            return masked
        values = array[retained]
        spread = float(values.std())
        if spread < 1e-6:
            statistics["flat"] += 1
            return masked
        scaled = (values - float(values.mean())) / spread * TARGET_SD + TARGET_MEAN
        clipped = int(np.count_nonzero((scaled < 0) | (scaled > 255)))
        statistics["clipped_pixels"] += clipped
        statistics["retained_pixels"] += count
        statistics["frames"] += 1
        out = np.zeros_like(array)
        out[retained] = np.clip(scaled, 0.0, 255.0)
        return Image.fromarray(out.astype(np.uint8), mode="L").convert(mode)

    return apply_to


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--encoders", nargs="*", default=None)
    ap.add_argument("--stats-out", type=Path, required=True)
    args = ap.parse_args()

    # Imports copied from `embed_masked.py` EXACTLY, because two of them are not where they look.
    # `cohort_paths` is `representation_analysis.paths`, not `...cohorts.paths`. And `FRAMES_FILE`
    # in `representation_analysis.embedding` is the STRING "frames.npz", while `embed_masked.py`
    # defines its own module-level DICT of the same name; calling `.get()` on the imported string
    # raises AttributeError. The dict is reproduced here rather than imported.
    from representation_analysis import paths as cohort_paths
    from representation_analysis.cohorts import COHORTS
    from representation_analysis.embedding import EmbeddingCache, build
    from representation_analysis.encoders import registry
    from representation_analysis.experiments.detector_masks import MaskStore, masking_transform

    FRAMES_FILE = {"UCL": "ucl_frames.npz"}

    config = Config()
    config.apply_threads()
    encoders = args.encoders or list(registry.PAPER_AUDIT)
    missing = [e for e in encoders if registry.get(e) is None]
    if missing:
        raise SystemExit("REFUSING: unknown encoder(s) %s" % missing)

    store = MaskStore(args.masks, args.cohort)
    rows = [row for row in json.loads(args.frames.read_text()) if row["cohort"] == args.cohort]
    index_of = {str(row["path"]): int(row["index"]) for row in rows}
    built = COHORTS[args.cohort](str(cohort_paths.cohort_root(args.cohort)))
    frames = built.cache_order() if hasattr(built, "cache_order") else built.load()
    print("%s [no-text + per-image z-score]: %d frames in cache order, %d masks, %d listed"
          % (args.cohort, len(frames.paths), len(store), len(rows)), flush=True)

    unknown = [p for p in frames.paths if str(p) not in index_of]
    if unknown:
        raise SystemExit("%d frame(s) in cache order have no entry in the frame list, e.g. %s"
                         % (len(unknown), unknown[0]))

    statistics = {"frames": 0, "skipped": 0, "flat": 0,
                  "clipped_pixels": 0, "retained_pixels": 0}
    transform = normalising_transform(masking_transform(store, index_of, "no-text"), statistics)

    cache = EmbeddingCache(args.out, FRAMES_FILE.get(args.cohort, "frames.npz"))
    failures = build(built, cache, encoders, args.device, transform=transform, frames=frames)
    print("\ncached: %s" % ", ".join(cache.cached()), flush=True)
    if failures:
        print("FAILED: %s" % ", ".join("%s (%s)" % item for item in failures.items()), flush=True)
        raise SystemExit(1)

    stored = [str(path) for path in cache.read_frames()["path"]]
    if stored != [str(path) for path in frames.paths]:
        raise SystemExit("%s is not in cache order" % args.out)
    for name in cache.cached():
        if len(np.load(cache.vectors_path(name), mmap_mode="r")) != len(stored):
            raise SystemExit("E_%s.npy does not have one row per frame" % name)
    print("verified: %s is in cache order with %d frames" % (args.out, len(stored)))

    share = (statistics["clipped_pixels"] / statistics["retained_pixels"]
             if statistics["retained_pixels"] else float("nan"))
    record = {"design": __doc__, "cohort": args.cohort, "encoders": encoders,
              "target_mean": TARGET_MEAN, "target_sd": TARGET_SD,
              "retention_rule": "array > 0 after the no-text mask, matching how brightness "
                                "is defined",
              "transform_statistics": statistics,
              "clipped_fraction_of_retained_pixels": share,
              "provenance": config.provenance()}
    print("\nnormalisation statistics: %d frames transformed, %d skipped (<2 retained px), "
          "%d flat (sd < 1e-6)" % (statistics["frames"], statistics["skipped"],
                                   statistics["flat"]))
    print("clipped %d of %d retained pixels = %.4f%%"
          % (statistics["clipped_pixels"], statistics["retained_pixels"], 100 * share))
    args.stats_out.write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % args.stats_out)
    print("EMBED_NORMALISED_DONE")


if __name__ == "__main__":
    main()
