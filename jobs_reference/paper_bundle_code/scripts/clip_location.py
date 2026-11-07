#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""WHERE does the z-score normalisation clip? Inside the head mask, or outside it?

The normalisation arm z-scores each frame over retained pixels and remaps to 8-bit at mean 128,
sd 48, which clips at +/-2.67 standard deviations. **The brightest pixels in an ultrasound frame are
specular reflections off bone**, so clipping the upper tail may remove the skull. If clipping
concentrates inside the head, the transform removes anatomy as well as brightness and a collapse in
the content ranking becomes uninterpretable -- it would be consistent with "brightness carried the
ranking" and equally with "we deleted the skull".

So this measures the clipped fraction INSIDE the Brain mask against OUTSIDE it, on the 2,677
mask-bearing brain frames, using exactly the transform the extraction applies.

**Reported as three numbers per frame and pooled**: the clipped fraction of retained pixels inside
the mask, the clipped fraction outside, and their ratio. A ratio near 1 means clipping is
indifferent to anatomy; a ratio much above 1 means the transform is eating the head.

**Upper and lower clipping are reported separately**, because they mean different things: the upper
tail is bone and specular reflection, the lower tail is anechoic fluid and shadow. Pooling them
would hide the one that matters.

This runs on CPU and reads frames only -- it never touches an encoder -- so it can run beside the
extraction it is auditing rather than after it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.detector_masks import MaskStore, masking_transform
from representation_analysis.experiments.head_masks import HeadMasks, warp_to_native

TARGET_MEAN = 128.0
TARGET_SD = 48.0
"""Must match `embed_normalised.py`. Changing one without the other makes this audit a fiction."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--annotations", default=None)
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort(args.cohort, labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    cache = Path(args.cache)

    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[keep]
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    rows = heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows
    masks = heads.masks_on_grid(found, rows)
    print("%d mask-bearing brain rows, %d Brain masks decoded" % (len(rows), len(masks)),
          flush=True)

    store = source.masks(Path(args.masks), args.cohort)
    index_of = source.frame_index(args.listing, args.cohort)
    base = masking_transform(store, index_of, "no-text")

    per_frame = []
    for row in rows:
        path = paths[int(row)]
        # The Brain masks live on the authors' FIXED annotation grid (661 x 959) while frames are
        # at their native sizes, so the mask must be carried back. `warp_to_native` is the
        # project's own nearest-neighbour inverse of the authors' resize -- the same route
        # `overlays()` uses to draw masks on native frames -- rather than an ad-hoc resize
        # invented here. The first run REFUSED on the mismatch instead of silently interpolating,
        # which is how the grid difference was found.
        masked = base(Image.open(path), path)
        array = np.asarray(masked.convert("L"), dtype=np.float64)
        # `warp_to_native` unpacks its second argument as `width, height` -- NOT numpy order.
        # Passing (rows, cols) transposes the mask and would not raise on a near-square frame.
        head = warp_to_native(np.asarray(masks[int(row)]).astype(np.uint8),
                              (array.shape[1], array.shape[0])).astype(bool)
        if head.shape != array.shape:
            raise SystemExit(
                "REFUSING: warped Brain mask is %s but the masked frame is %s at row %d (%s)."
                % (head.shape, array.shape, int(row), Path(path).name))
        retained = array > 0
        if retained.sum() < 2:
            continue
        values = array[retained]
        spread = float(values.std())
        if spread < 1e-6:
            continue
        scaled = np.full(array.shape, np.nan)
        scaled[retained] = (values - float(values.mean())) / spread * TARGET_SD + TARGET_MEAN
        upper = (scaled > 255.0)
        lower = (scaled < 0.0)
        inside = retained & head
        outside = retained & ~head
        if inside.sum() < 1 or outside.sum() < 1:
            continue
        per_frame.append({
            "row": int(row), "scanner": str(scanner_of_row[int(row)]),
            "retained_inside": int(inside.sum()), "retained_outside": int(outside.sum()),
            "clip_inside": float(((upper | lower) & inside).sum() / inside.sum()),
            "clip_outside": float(((upper | lower) & outside).sum() / outside.sum()),
            "upper_inside": float((upper & inside).sum() / inside.sum()),
            "upper_outside": float((upper & outside).sum() / outside.sum()),
            "lower_inside": float((lower & inside).sum() / inside.sum()),
            "lower_outside": float((lower & outside).sum() / outside.sum()),
        })
        if len(per_frame) % 500 == 0:
            print("  %d/%d frames" % (len(per_frame), len(rows)), flush=True)

    if not per_frame:
        raise SystemExit("REFUSING: no frame produced both an inside and an outside sample")

    def pooled(field_in: str, field_out: str) -> dict:
        inside = np.array([f[field_in] for f in per_frame])
        outside = np.array([f[field_out] for f in per_frame])
        ratio = np.where(outside > 0, inside / np.maximum(outside, 1e-12), np.nan)
        return {"inside_mean": float(inside.mean()), "outside_mean": float(outside.mean()),
                "inside_median": float(np.median(inside)),
                "outside_median": float(np.median(outside)),
                "ratio_mean": float(np.nanmean(ratio)),
                "ratio_median": float(np.nanmedian(ratio)),
                "n_frames_inside_exceeds_outside": int((inside > outside).sum()),
                "n_frames": len(per_frame)}

    record = {"design": __doc__, "n_rows_requested": int(len(rows)),
              "n_frames_measured": len(per_frame),
              "target_mean": TARGET_MEAN, "target_sd": TARGET_SD,
              "clip_threshold_sd": (255.0 - TARGET_MEAN) / TARGET_SD,
              "any_clip": pooled("clip_inside", "clip_outside"),
              "upper_clip": pooled("upper_inside", "upper_outside"),
              "lower_clip": pooled("lower_inside", "lower_outside"),
              "per_frame": per_frame}

    print("\n================ clipped fraction of retained pixels, inside vs outside the head")
    print("  clip threshold: +/-%.2f sd" % record["clip_threshold_sd"])
    print("  %-12s %12s %12s %10s %10s %18s"
          % ("tail", "inside", "outside", "ratio", "median", "frames in>out"))
    for label, key in (("any", "any_clip"), ("upper (bone)", "upper_clip"),
                       ("lower (fluid)", "lower_clip")):
        block = record[key]
        print("  %-12s %12.6f %12.6f %10.2f %10.2f %12d/%d"
              % (label, block["inside_mean"], block["outside_mean"],
                 block["ratio_mean"], block["ratio_median"],
                 block["n_frames_inside_exceeds_outside"], block["n_frames"]))

    upper = record["upper_clip"]
    record["verdict"] = (
        "clipping CONCENTRATES INSIDE the head (upper-tail ratio %.2f): the transform removes "
        "anatomy as well as brightness, and a collapse in the content ranking under normalisation "
        "would be UNINTERPRETABLE -- consistent both with 'brightness carried the ranking' and "
        "with 'the skull was deleted'" % upper["ratio_mean"]
        if upper["ratio_mean"] > 1.5 else
        "clipping is NOT concentrated inside the head (upper-tail ratio %.2f): the transform is "
        "approximately indifferent to anatomy at this threshold, so a change in the content "
        "ranking is attributable to the intensity normalisation" % upper["ratio_mean"])
    print("\n  verdict: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("CLIP_LOCATION_DONE")


if __name__ == "__main__":
    main()
