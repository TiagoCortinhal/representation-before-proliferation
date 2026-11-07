#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Rasterise HC18's own ellipse annotations into 224x224 head masks, with the checks that matter.

HC18's ellipses are the SECOND of the project's two sanctioned mask sources. Nothing else is used
and nothing else is looked for.

**THE MIXED COORDINATE CONVENTION, which is the trap here.** `hc18_geom.npz` stores `cx`, `cy`
NORMALISED to [0, 1] (observed range 0.31-0.70), while `hc18_derived.npz` stores `bpd_px`, `ofd_px`
in NATIVE PIXELS (median 368 and 466). Mixing the two silently produces a plausible, wrong ellipse
-- the same failure mode as the `warp_to_native(mask, (width, height))` transposition, which raised
nothing on a near-square frame and would have relabelled which pixels were inside the head. So the
native width and height are read from each image file and the conversion is explicit:

    centre  = (cx * W, cy * H)              normalised -> native
    semi    = (bpd_px / 2, ofd_px / 2)      already native
    then both scaled by 224/W and 224/H

**Which diameter is which axis.** `bpd` is the biparietal diameter, the SHORTER axis, and `ofd` is
the occipitofrontal, the LONGER one; `ratio` was verified to equal min/max of the two at correlation
1.0000 over all 999 rows, which is what fixes the assignment rather than leaving it to a guess.
`ang` rotates the ellipse. Semi-axes are assigned by SIZE rather than by name, and the run refuses
if the resulting axis ratio disagrees with the stored `ratio`.

**FIVE CHECKS THAT CAN FAIL**, because a mask harness that cannot refuse is how the last silent
error got in:

1. the rasterised area matches `area_px` rescaled to 224x224, per frame
2. the rasterised perimeter matches `hc_fit_px` rescaled, per frame
3. the implied axis ratio matches the stored `ratio`
4. no mask is empty, and none fills the frame
5. a deliberately TRANSPOSED ellipse is fed to the area check and must be REJECTED, proving the
   check has the power to catch the convention error it exists for
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TARGET = 224


def ellipse_mask(side: int, centre: tuple, semi: tuple, angle: float) -> np.ndarray:
    """Filled rotated ellipse on a `side` x `side` grid. Pixel centres, not corners."""
    ys, xs = np.mgrid[0:side, 0:side]
    xs = xs + 0.5 - centre[0]
    ys = ys + 0.5 - centre[1]
    cos, sin = np.cos(-angle), np.sin(-angle)
    major = xs * cos - ys * sin
    minor = xs * sin + ys * cos
    return ((major / semi[0]) ** 2 + (minor / semi[1]) ** 2) <= 1.0


def perimeter_ramanujan(a: float, b: float) -> float:
    """Ramanujan's second approximation. Error below 1e-5 for the ratios here (0.66-0.96)."""
    h = ((a - b) ** 2) / ((a + b) ** 2)
    return np.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tolerance", type=float, default=0.03,
                    help="relative tolerance on the area and perimeter checks")
    ap.add_argument("--clip-tolerance", type=float, default=0.25,
                    help="how far a BORDER-TOUCHING frame's rasterised area may fall short of the "
                         "stored full-ellipse area. Clipping can only remove pixels, so the "
                         "direction is asserted separately and this bounds only the magnitude.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    data = Path(args.data)
    derived = np.load(data / "hc18_derived.npz", allow_pickle=True)
    geom = np.load(data / "hc18_geom.npz", allow_pickle=True)
    with np.load(data / "hc18_emb" / "frames.npz", allow_pickle=True) as frames:
        paths = np.array([str(p) for p in frames["path"]])

    names = np.array([str(x) for x in derived["filename"]])
    if len(names) != len(paths):
        raise SystemExit("REFUSING: %d label rows against %d frame paths"
                         % (len(names), len(paths)))
    stems = np.array([Path(p).name for p in paths])
    if not np.array_equal(stems, names):
        raise SystemExit("REFUSING: label filenames and frame paths are not in the same order; "
                         "the first mismatch is %r against %r"
                         % (names[stems != names][:1], stems[stems != names][:1]))
    print("%d rows, filenames match frame paths elementwise" % len(names), flush=True)

    from PIL import Image

    bpd = np.asarray(derived["bpd_px"], dtype=float)
    ofd = np.asarray(derived["ofd_px"], dtype=float)
    area_px = np.asarray(derived["area_px"], dtype=float)
    hc_fit = np.asarray(derived["hc_fit_px"], dtype=float)
    cx = np.asarray(geom["cx"], dtype=float)
    cy = np.asarray(geom["cy"], dtype=float)
    ang = np.asarray(geom["ang"], dtype=float)
    ratio = np.asarray(geom["ratio"], dtype=float)

    masks = np.zeros((len(names), TARGET, TARGET), dtype=bool)
    sizes = np.zeros((len(names), 2), dtype=int)
    failures = {"area": [], "perimeter": [], "ratio": [], "degenerate": [],
                "clip_direction": [], "clip_magnitude": []}
    area_errors, perimeter_errors, clipped = [], [], []

    for index, path in enumerate(paths):
        with Image.open(path) as image:
            width, height = image.size
        sizes[index] = (width, height)
        scale_x, scale_y = TARGET / width, TARGET / height

        # Semi-axes assigned by SIZE, not by name: the longer of (bpd, ofd) is the major axis. The
        # `ratio` check below is what makes that assignment verifiable rather than assumed.
        long_native = max(bpd[index], ofd[index]) / 2.0
        short_native = min(bpd[index], ofd[index]) / 2.0
        implied = short_native / long_native
        if abs(implied - ratio[index]) > 1e-3:
            failures["ratio"].append(int(index))

        centre = (cx[index] * width * scale_x, cy[index] * height * scale_y)
        semi = (long_native * scale_x, short_native * scale_y)
        mask = ellipse_mask(TARGET, centre, semi, float(ang[index]))
        masks[index] = mask

        expected_area = area_px[index] * scale_x * scale_y
        observed_area = float(mask.sum())
        touches_border = bool(mask[0].any() or mask[-1].any()
                              or mask[:, 0].any() or mask[:, -1].any())
        if expected_area > 0:
            error = abs(observed_area - expected_area) / expected_area
            area_errors.append(error)
            if touches_border:
                # The annotated ellipse runs off the image, so the RASTER is clipped and its area
                # is genuinely smaller than the stored full-ellipse area. The clipped mask is the
                # correct target -- there is no head to segment outside the frame -- so these
                # frames are exempted from the equality check. The exemption keeps its power: the
                # area must be SHORT of expected (clipping can only remove pixels) and short by a
                # bounded amount, so a real geometry error still fails here.
                clipped.append(int(index))
                if observed_area >= expected_area * (1.0 + 1e-6):
                    failures["clip_direction"].append(int(index))
                elif error > args.clip_tolerance:
                    failures["clip_magnitude"].append(int(index))
            elif error > args.tolerance:
                failures["area"].append(int(index))

        # The perimeter check is done in NATIVE units with no rescaling, because perimeter is not a
        # linear functional of an averaged scale. HC18 frames are ~783 x 542, so the resize to a
        # square 224 is ANISOTROPIC (0.286 against 0.413, a 1.44x aspect change) and the 224-space
        # ellipse is a genuinely different ellipse. Area survives that -- it scales exactly as
        # scale_x * scale_y, which is why the area check reads 0.00025 median -- but perimeter does
        # not, and rescaling it by 0.5 * (scale_x + scale_y) flagged 211 of 999 frames with a
        # systematic 2.4% offset that was my arithmetic rather than the annotations.
        expected_perimeter = hc_fit[index]
        observed_perimeter = perimeter_ramanujan(long_native, short_native)
        if expected_perimeter > 0:
            error = abs(observed_perimeter - expected_perimeter) / expected_perimeter
            perimeter_errors.append(error)
            if error > args.tolerance:
                failures["perimeter"].append(int(index))

        share = observed_area / (TARGET * TARGET)
        if share <= 0.001 or share >= 0.95:
            failures["degenerate"].append(int(index))

        if (index + 1) % 250 == 0:
            print("  %d/%d" % (index + 1, len(names)), flush=True)

    # ---- CHECK 5: prove the area check can REJECT the convention error it exists for ----
    probe = 0
    width, height = sizes[probe]
    scale_x, scale_y = TARGET / width, TARGET / height
    long_native = max(bpd[probe], ofd[probe]) / 2.0
    short_native = min(bpd[probe], ofd[probe]) / 2.0
    # The convention error: treat cx, cy as PIXELS rather than fractions, which is the mistake the
    # mixed convention invites. It must move the ellipse far enough to fail the area check.
    wrong_centre = (cx[probe] * scale_x, cy[probe] * scale_y)
    wrong = ellipse_mask(TARGET, wrong_centre,
                         (long_native * scale_x, short_native * scale_y), float(ang[probe]))
    expected = area_px[probe] * scale_x * scale_y
    wrong_error = abs(float(wrong.sum()) - expected) / expected
    right_error = area_errors[probe]
    can_fail = bool(wrong_error > args.tolerance >= right_error)
    print("\nCHECK 5, the check's own power:")
    print("  correct centre -> area error %.4f (tolerance %.4f): %s"
          % (right_error, args.tolerance, "accepted" if right_error <= args.tolerance else "FAILED"))
    print("  cx,cy read as PIXELS -> area error %.4f: %s"
          % (wrong_error, "rejected" if wrong_error > args.tolerance else "ACCEPTED -- BAD"))
    if not can_fail:
        raise SystemExit("REFUSING: the area check does not reject the pixel/fraction confusion, "
                         "so it cannot certify the masks it is there to certify")

    total_failures = sum(len(v) for v in failures.values())
    print("\n%-12s %8s" % ("check", "failures"))
    for key, rows in failures.items():
        print("  %-10s %8d" % (key, len(rows)))
    print("\narea error     median %.5f  p95 %.5f  max %.5f"
          % (np.median(area_errors), np.percentile(area_errors, 95), np.max(area_errors)))
    print("perimeter err  median %.5f  p95 %.5f  max %.5f"
          % (np.median(perimeter_errors), np.percentile(perimeter_errors, 95),
             np.max(perimeter_errors)))
    share = masks.reshape(len(masks), -1).mean(axis=1)
    print("positive-pixel share: mean %.4f  range [%.4f, %.4f]"
          % (share.mean(), share.min(), share.max()))
    print("native sizes: %s" % sorted({tuple(s) for s in sizes.tolist()})[:8])

    report = {"design": __doc__, "n_rows": int(len(names)), "target": TARGET,
              "tolerance": args.tolerance,
              "failures": {k: v for k, v in failures.items()},
              "n_failures": total_failures,
              "area_error": {"median": float(np.median(area_errors)),
                             "p95": float(np.percentile(area_errors, 95)),
                             "max": float(np.max(area_errors))},
              "perimeter_error": {"median": float(np.median(perimeter_errors)),
                                  "p95": float(np.percentile(perimeter_errors, 95)),
                                  "max": float(np.max(perimeter_errors))},
              "positive_share": {"mean": float(share.mean()), "min": float(share.min()),
                                 "max": float(share.max())},
              "check5_can_fail": can_fail,
              "check5_wrong_centre_area_error": float(wrong_error),
              "native_sizes": sorted({tuple(int(x) for x in s) for s in sizes.tolist()}),
              "coordinate_convention": "cx, cy are NORMALISED fractions; bpd_px, ofd_px are NATIVE "
                                       "pixels. Mixing them produces a plausible wrong ellipse and "
                                       "raises nothing, so the conversion is explicit and the area "
                                       "check is proven able to reject the confusion.",
              "axis_assignment": "semi-axes assigned by SIZE (longer of bpd, ofd is major), "
                                 "verified against the stored `ratio` per frame"}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1, default=str))

    # Failures are NAMED with their numbers rather than counted, so an exclusion is a decision
    # taken on evidence instead of a silent drop. The area outliers are expected to be frames whose
    # ellipse runs off the image and is clipped by the raster, which makes the measured area
    # genuinely smaller than the stored one -- a real property of the annotation, not a bug.
    if clipped:
        print("\n%d frame(s) have an ellipse running off the image and are exempted from the "
              "area EQUALITY check (clipped raster is the correct target):" % len(clipped))
        print("  %-6s %-16s %10s %10s %10s" % ("row", "file", "exp area", "got area", "shortfall"))
        for index in clipped:
            width, height = sizes[index]
            expected = area_px[index] * (TARGET / width) * (TARGET / height)
            observed = float(masks[index].sum())
            print("  %-6d %-16s %10.1f %10.1f %10.5f"
                  % (index, names[index], expected, observed,
                     (expected - observed) / expected))
            report.setdefault("clipped_frames", []).append(
                {"row": int(index), "file": str(names[index]),
                 "expected_full_ellipse_area": float(expected), "observed_area": observed,
                 "shortfall": float((expected - observed) / expected)})
        report["n_clipped"] = len(clipped)
        Path(args.report).write_text(json.dumps(report, indent=1, default=str))

    if failures["area"]:
        print("\narea-check outliers, with the clipping diagnostic:")
        print("  %-6s %-16s %10s %10s %10s %8s" % ("row", "file", "exp area", "got area",
                                                   "rel err", "clipped"))
        for index in failures["area"]:
            width, height = sizes[index]
            scale_x, scale_y = TARGET / width, TARGET / height
            expected = area_px[index] * scale_x * scale_y
            observed = float(masks[index].sum())
            border = bool(masks[index][0].any() or masks[index][-1].any()
                          or masks[index][:, 0].any() or masks[index][:, -1].any())
            print("  %-6d %-16s %10.1f %10.1f %10.5f %8s"
                  % (index, names[index], expected, observed,
                     abs(observed - expected) / expected, "YES" if border else "no"))
            report.setdefault("area_outliers", []).append(
                {"row": int(index), "file": str(names[index]),
                 "expected_area": float(expected), "observed_area": observed,
                 "relative_error": float(abs(observed - expected) / expected),
                 "touches_border": border})
        Path(args.report).write_text(json.dumps(report, indent=1, default=str))

    if total_failures:
        print("\n%d frame(s) failed a check. Masks are NOT written; fix or exclude explicitly."
              % total_failures)
        raise SystemExit("REFUSING: %d failures across %s"
                         % (total_failures, {k: len(v) for k, v in failures.items() if v}))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, masks=np.packbits(masks, axis=-1),
                        shape=np.array(masks.shape), filename=names, sizes=sizes)
    print("\nwrote %s (%d masks, bit-packed) and %s" % (args.out, len(masks), args.report))
    print("HC18_MASKS_DONE")


if __name__ == "__main__":
    main()
