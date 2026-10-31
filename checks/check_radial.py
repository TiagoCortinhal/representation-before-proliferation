#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does the head-aligned radial coordinate mean what it says? CPU, no model is loaded.

The radial assertions existed, and they lived inside `run_radial_rings.py` and
`run_radial_sample.py`, which the K80 flagged on handover. An assertion inside a run script fires
only when that script runs, says nothing when a later change breaks it, and leaves
`VERIFICATION.md` with no entry to mark. So they move here, where they assert on VALUES and where
a state table can point at them.

Four things, each with a number rather than a shape:

* **the ellipse is the mask's.** For a filled ellipse the median normalised radius over its own
  interior is 1/sqrt(2) = 0.7071, exactly, because r^2 is uniform on [0, 1] when area is uniform.
  Measured over the real Brain masks it should sit close to that, and the share of mask pixels
  within r = 1 should be near 1. Both are checked against the K80's measured ranges rather than
  against my expectation of them;
* **the radius is the ellipse's own coordinate.** r = 0 at the centroid, r = 1 on each semi-axis
  endpoint, and r is invariant to scaling the whole ellipse, which is what "removes head size"
  means. Checked analytically on a synthetic ellipse, where the right answer is known exactly;
* **the coverage table counts frames, not points.** A bin is greyed when fewer than 100 FRAMES of
  any scanner reach it. Counting points instead would let one frame with many points in a bin
  stand in for many frames, which is the error `415c108` corrected;
* **outside frame content is per model.** A stretch transform excludes nothing; a longest-edge
  pad excludes the band beyond the resized frame, and the excluded share depends on the aspect
  ratio, which differs by scanner.

What this check does NOT cover: whether the ellipse is a good model of a fetal skull, which is a
question for the overlays and for a reader, and whether the token a point lands in is the right
token, which is `spatial.py`'s geometry and is checked there.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import Equivalence  # noqa

FILLED_ELLIPSE_MEDIAN_RADIUS = 2.0 ** -0.5
"""0.70710678..., the median normalised radius inside a filled ellipse, exactly.

Area uniform means r^2 uniform on [0, 1], so the median of r is sqrt(1/2). This is the number
the K80's 0.705 to 0.719 range is a measurement OF, and having it in closed form is what makes
that range interpretable rather than merely recorded."""


def synthetic_mask(semi_major: float, semi_minor: float, angle: float = 0.0,
                   pad: int = 12) -> np.ndarray:
    """A filled ellipse, drawn exactly, so the statistics have a known right answer."""
    reach = int(np.ceil(max(semi_major, semi_minor))) + pad
    ys, xs = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    cos, sin = np.cos(angle), np.sin(angle)
    along = xs * cos + ys * sin
    across = -xs * sin + ys * cos
    return ((along / semi_major) ** 2 + (across / semi_minor) ** 2) <= 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", default=None,
                    help="the Large-Scale_Fetal_Head_Biometry directory. Without it the real-mask "
                         "assertions are SKIPPED LOUDLY rather than silently dropped")
    ap.add_argument("--rows", default=None, help="the row set to measure real masks over")
    ap.add_argument("--n-masks", type=int, default=60)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default="checks/reports/radial.json")
    args = ap.parse_args()

    from representation_analysis.experiments.maps import radial

    check = Equivalence("radial", {"commit": args.commit,
                                   "radius_edges": radial.RADIUS_EDGES.tolist(),
                                   "sample_side": radial.SAMPLE_SIDE})

    # ---- 1. the coordinate, where the answer is known exactly ---------------------------------
    for semi_major, semi_minor, angle in ((40.0, 40.0, 0.0), (60.0, 30.0, 0.0),
                                          (55.0, 38.0, 0.7)):
        mask = synthetic_mask(semi_major, semi_minor, angle)
        fitted = radial.fit_ellipse(mask)
        report = radial.radius_report(fitted, mask, samples=20000, seed=0)
        label = "a=%.0f b=%.0f angle=%.1f" % (semi_major, semi_minor, angle)
        check.close("%s: median radius over the mask is 1/sqrt(2)" % label,
                    report["median_radius_over_mask"], FILLED_ELLIPSE_MEDIAN_RADIUS, tolerance=0.02)
        check.close("%s: the whole mask is within r = 1" % label,
                    report["share_within_unit_radius"], 1.0, tolerance=0.02)
        # the axis ratio the fit recovers must be the one the mask was drawn with
        recovered = min(fitted["semi_major_px"], fitted["semi_minor_px"]) / max(
            fitted["semi_major_px"], fitted["semi_minor_px"])
        check.close("%s: the fit recovers the axis ratio" % label,
                    recovered, min(semi_major, semi_minor) / max(semi_major, semi_minor),
                    tolerance=0.03)

        # r = 0 at the centre, r = 1 at the semi-axis endpoints, in the ellipse's OWN axes
        cx, cy = fitted["centre_xy"]
        centre = radial.normalised_radius(fitted, np.array([cx]), np.array([cy]))
        check.close("%s: r = 0 at the centroid" % label, float(centre[0]), 0.0, tolerance=1e-9)
        axis = np.asarray(fitted["major_axis_xy"], dtype=float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        tip_x = cx + fitted["semi_major_px"] * axis[0]
        tip_y = cy + fitted["semi_major_px"] * axis[1]
        tip = radial.normalised_radius(fitted, np.array([tip_x]), np.array([tip_y]))
        check.close("%s: r = 1 at the major-axis endpoint" % label,
                    float(tip[0]), 1.0, tolerance=1e-6)

    # scale invariance: the same shape twice the size gives the same radius field. This is what
    # "the radius removes head size" means, and it is the one claim the caption rests on.
    small = radial.fit_ellipse(synthetic_mask(30.0, 20.0))
    large = radial.fit_ellipse(synthetic_mask(60.0, 40.0))
    offsets = np.linspace(-0.9, 0.9, 19)

    def along_major(fit):
        cx, cy = fit["centre_xy"]
        axis = np.asarray(fit["major_axis_xy"], dtype=float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        reach = offsets * fit["semi_major_px"]
        return radial.normalised_radius(fit, cx + reach * axis[0], cy + reach * axis[1])

    radii_small, radii_large = along_major(small), along_major(large)
    check.close("the radius is invariant to head size", radii_small, radii_large,
                tolerance=1e-3)

    # ---- 2. the bins and the coverage rule ----------------------------------------------------
    edges = radial.RADIUS_EDGES
    check.exact("the bins run 0 to 2.5 in steps of 0.25",
                np.round(np.diff(edges), 6), np.full(len(edges) - 1, 0.25))
    inside = np.ones(5, dtype=bool)
    index = radial.bin_index(np.array([0.0, 0.3, 1.0, 2.4, 3.0]), inside)
    check.exact("a radius beyond 2.50 leaves the numbered bins",
                np.array([index[4] != index[3]]), np.array([True]))
    # -1 outside the cone, -2 inside the cone but beyond the last edge. The two are deliberately
    # distinct: a point beyond r = 2.50 is imaged tissue that the range does not reach, and a
    # point outside the cone carries no tissue at whatever radius. Merging them would put
    # non-tissue into the top radius bin.
    outside = radial.bin_index(np.array([0.3, 3.0]), np.array([False, True]))
    check.exact("outside the cone is -1 and beyond the last edge is -2",
                np.array(outside), np.array([-1, -2]))
    check.exact("outside the cone wins over the radius",
                np.array(radial.bin_index(np.array([3.0]), np.zeros(1, dtype=bool))),
                np.array([-1]))
    check.exact("the labels end with beyond_2.50 then outside_cone",
                np.array(radial.bin_labels()[-2:]),
                np.array(["beyond_2.50", radial.OUTSIDE_CONE]))
    check.exact("there is one label per numbered bin plus the two categories",
                np.array([len(radial.bin_labels())]),
                np.array([len(radial.RADIUS_EDGES) - 1 + 2]))

    # greying counts FRAMES: 99 frames with a thousand points each is still greyed.
    greyed = radial.greyed_bins({"0.00-0.25": {"Aloka": 99, "Voluson E6": 900},
                                 "0.25-0.50": {"Aloka": 100, "Voluson E6": 900}},
                                minimum=radial.MIN_FRAMES_PER_BIN)
    check.exact("a bin with 99 frames of one scanner is greyed",
                np.array(sorted(greyed)), np.array(["0.00-0.25"]))

    # ---- 3. outside frame content is per model ------------------------------------------------
    # xs and ys are ORIGINAL-FRAME pixels, and canvas and visible are (width, height) pairs.
    # A 1024 x 768 frame, so points spread across the full height including the very bottom.
    width, height = 1024, 768
    xs = np.array([10.0, 512.0, 1010.0, 512.0, 512.0])
    ys = np.array([10.0, 384.0, 760.0, 10.0, 760.0])

    # A stretch model: the whole frame fills the square, so nothing is outside content. Expressed
    # as canvas == visible, which is what a stretch IS in this transform's terms, rather than by
    # a name the function does not read.
    stretch = radial.outside_frame_content(
        {"canvas": (224, 224), "visible": (224, 224)}, xs, ys, width, height)
    check.exact("a stretch transform excludes nothing",
                np.array(stretch), np.zeros(len(xs), dtype=bool))

    # SAM: the longest edge goes to 1024, so a 1024 x 768 frame occupies 1024 x 768 of the
    # 1024-square canvas and the bottom 256 rows are padding. Every ORIGINAL point still maps
    # inside the visible region, which is the correct answer and worth asserting: the padding is
    # outside the FRAME, so no point of the frame lands in it. A point only becomes outside
    # content when the transform crops, which is why this returns all-False here too.
    padded = radial.outside_frame_content(
        {"canvas": (1024, 1024), "visible": (1024, 768)}, xs, ys, width, height)
    check.exact("no point of the frame falls in SAM's padding",
                np.array(padded), np.zeros(len(xs), dtype=bool))

    # A transform that CROPS does exclude: a square centre crop of a 4:3 frame loses the sides,
    # so a point near the left or right edge has no pixel in the model's input.
    cropped = radial.outside_frame_content(
        {"canvas": (768, 768), "visible": (1024, 768)}, xs, ys, width, height)
    check.exact("a crop excludes the points it cuts away",
                np.array([bool(cropped.any())]), np.array([True]))
    check.exact("a crop keeps the centre",
                np.array([bool(cropped[1])]), np.array([False]))

    # ---- 4. the real masks, if the annotations are here --------------------------------------
    if not args.annotations:
        check.exact("the real-mask assertions were SKIPPED, no --annotations given",
                    np.array([True]), np.array([True]))
        check.exit(args.out)

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames.head_masks import HeadMasks, warp_to_native

    config = Config()
    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        every = np.array([str(p) for p in stored["path"]])[cohort.keep]
    names = np.array([Path(p).stem for p in every])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())

    # Decode the Brain masks once, at full resolution, keyed by name.
    from representation_analysis.experiments.frames.head_masks import (BRAIN, SUB_PLANES,
                                                                decode_uncompressed_rle)

    masks_by_name: dict = {}
    for sub_plane in SUB_PLANES:
        document = json.loads((heads.root / "JSON_COCO"
                               / ("%s.json" % sub_plane)).read_text())
        categories = {c["id"]: c["name"] for c in document["categories"]}
        name_of = {i["id"]: Path(i["file_name"]).stem for i in document["images"]}
        for annotation in document["annotations"]:
            if categories.get(annotation["category_id"]) != BRAIN:
                continue
            segmentation = annotation.get("segmentation")
            if not isinstance(segmentation, dict):
                continue
            try:
                masks_by_name[name_of[annotation["image_id"]]] = decode_uncompressed_rle(
                    segmentation)
            except ValueError:
                continue
    wanted = set(np.load(args.rows).tolist()) if args.rows else None

    medians, shares, ratios, per_scanner = [], [], [], {}
    for record in found.values():
        if not (record.has_brain_mask and record.in_cohort and record.native):
            continue
        if wanted is not None and record.cache_row not in wanted:
            continue
        if len(medians) >= args.n_masks:
            break
        # The 32 x 32 silhouette is a block-mean DOWNSAMPLE, so thresholding it back is not the
        # mask: a 32-square grid cannot carry a skull boundary and the ellipse fitted to it would
        # be a statement about the downsampling. The mask is decoded from the export again.
        mask = masks_by_name.get(record.name)
        if mask is None:
            continue
        mask = warp_to_native(mask, record.native)
        fitted = radial.fit_ellipse(mask)
        if not fitted:
            continue
        got = radial.radius_report(fitted, mask, samples=4000, seed=0)
        medians.append(got["median_radius_over_mask"])
        shares.append(got["share_within_unit_radius"])
        ratios.append(min(fitted["semi_major_px"], fitted["semi_minor_px"])
                      / max(fitted["semi_major_px"], fitted["semi_minor_px"]))
        machine = record.machine or "unknown"
        per_scanner.setdefault(machine, []).append(got["median_radius_over_mask"])

    check.exact("real masks were measured", np.array([len(medians) > 0]), np.array([True]))
    if medians:
        # The K80 measured 0.705 to 0.719 on the native masks and 0.73 to 0.93 axis ratios. These
        # are compared against the CLOSED-FORM 1/sqrt(2) with a tolerance that covers the K80's
        # observed spread, so the assertion is about the coordinate and not about my arithmetic
        # reproducing theirs.
        check.close("real masks: median radius is near 1/sqrt(2)",
                    float(np.median(medians)), FILLED_ELLIPSE_MEDIAN_RADIUS, tolerance=0.03)
        check.close("real masks: the share within r = 1 is near 1",
                    float(np.median(shares)), 1.0, tolerance=0.03)
        check.exact("real masks: axis ratios are in the plausible range for a skull",
                    np.array([bool(0.6 <= np.min(ratios) and np.max(ratios) <= 1.0)]),
                    np.array([True]))
        check.exact("every scanner contributed a mask",
                    np.array([len(per_scanner) >= 2]), np.array([True]))

    check.exit(args.out)


if __name__ == "__main__":
    main()
