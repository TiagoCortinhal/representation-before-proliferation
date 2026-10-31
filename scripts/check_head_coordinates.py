#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The head-coordinate map is the ring radius, has no sign freedom, and keeps image-up up.

Run::

    PYTHONPATH=src:scripts python scripts/check_head_coordinates.py \\
        --sample-report out/<commit>/reports/sample.json

Three properties, each asserted on a VALUE through the same call R4-2D makes, on real fitted
ellipses rather than on a constructed one.

1. ``|u|`` equals :func:`radial.normalised_radius` to floating-point tolerance. If this drifts,
   the 2D grid and the rings are binning the same point differently and the two figures stop
   being about the same quantity.

2. The map is invariant to the two freedoms an eigenvector basis has: flipping the sign of an
   eigenvector, and swapping the pair together with their semi-axes. This is the property that
   lets the map be used without an external orientation anchor, which matters because the cohort
   records none -- ``cone_frames_all.json`` has no apex and no probe direction.

3. Image-up stays up: a point above the head centre in the frame maps to a point above it in head
   coordinates, on every tested ellipse. ``Sigma^{-1/2}`` is positive definite, so it cannot
   reflect, and it is the whitening transform closest to the identity. The check exists anyway,
   because "cannot reflect" is an argument and this file is for values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOLERANCE = 1e-9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-report", required=True)
    ap.add_argument("--ellipses", type=int, default=200)
    ap.add_argument("--points", type=int, default=4000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from representation_analysis.experiments.maps import radial, radial_decoding

    stored = json.loads(Path(args.sample_report).read_text())["ellipse_per_row"]
    keys = list(stored)[: args.ellipses]
    rng = np.random.default_rng(0)

    worst_radius = 0.0
    worst_sign = 0.0
    worst_swap = 0.0
    up_failures = []

    for key in keys:
        ellipse = stored[key]
        centre = np.asarray(ellipse["centre_xy"], dtype=np.float64)
        points = centre + rng.uniform(-600, 600, size=(args.points, 2))
        xs, ys = points[:, 0], points[:, 1]

        u_x, u_y = radial_decoding.head_coordinates(ellipse, xs, ys)
        radius_2d = np.sqrt(u_x ** 2 + u_y ** 2)
        radius_ring = radial.normalised_radius(ellipse, xs, ys)
        worst_radius = max(worst_radius, float(np.abs(radius_2d - radius_ring).max()))

        flipped = dict(ellipse)
        flipped["major_axis_xy"] = [-v for v in ellipse["major_axis_xy"]]
        flipped["minor_axis_xy"] = [-v for v in ellipse["minor_axis_xy"]]
        f_x, f_y = radial_decoding.head_coordinates(flipped, xs, ys)
        worst_sign = max(worst_sign, float(max(np.abs(f_x - u_x).max(),
                                               np.abs(f_y - u_y).max())))

        swapped = dict(ellipse)
        swapped["major_axis_xy"] = ellipse["minor_axis_xy"]
        swapped["minor_axis_xy"] = ellipse["major_axis_xy"]
        swapped["semi_major_px"] = ellipse["semi_minor_px"]
        swapped["semi_minor_px"] = ellipse["semi_major_px"]
        s_x, s_y = radial_decoding.head_coordinates(swapped, xs, ys)
        worst_swap = max(worst_swap, float(max(np.abs(s_x - u_x).max(),
                                               np.abs(s_y - u_y).max())))

        # Image row index grows downwards, so "above the centre" is a NEGATIVE y offset and must
        # stay negative in u.
        above_y = np.array([centre[1] - 80.0, centre[1] - 160.0])
        above_x = np.array([centre[0], centre[0]])
        _, up_u = radial_decoding.head_coordinates(ellipse, above_x, above_y)
        if not (up_u < 0).all():
            up_failures.append({"row": key, "u_y": [float(v) for v in up_u]})

    failures = []
    if worst_radius > TOLERANCE:
        failures.append("|u| departs from the ring radius by %.3g" % worst_radius)
    if worst_sign > TOLERANCE:
        failures.append("flipping the eigenvector signs moves u by %.3g" % worst_sign)
    if worst_swap > TOLERANCE:
        failures.append("swapping the eigenvector pair moves u by %.3g" % worst_swap)
    if up_failures:
        failures.append("%d of %d ellipses map a point above the centre to u_y >= 0"
                        % (len(up_failures), len(keys)))

    report = {"n_ellipses": len(keys), "n_points_each": args.points,
              "max_radius_difference": worst_radius,
              "max_sign_flip_difference": worst_sign,
              "max_pair_swap_difference": worst_swap,
              "up_failures": up_failures, "tolerance": TOLERANCE, "failures": failures}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))

    print("ellipses %d, points each %d" % (len(keys), args.points), flush=True)
    print("  max |u| - ring radius        %.3g" % worst_radius, flush=True)
    print("  max shift on sign flip       %.3g" % worst_sign, flush=True)
    print("  max shift on pair swap       %.3g" % worst_swap, flush=True)
    print("  image-up preserved           %d of %d ellipses"
          % (len(keys) - len(up_failures), len(keys)), flush=True)
    if failures:
        print("\nCHECK_FAILED", flush=True)
        for line in failures:
            print("  %s" % line, flush=True)
        return 1
    print("\nCHECK_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
