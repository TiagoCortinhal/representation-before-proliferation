#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R2 sampling: 32 x 32 points per frame in original-frame coordinates, with radius, flags and bins.

This is the join key between the radial coordinate and the dense feature maps of R1. The models do
not see the same pixels in the same places -- DINOv2-B and ResNet50 stretch the whole frame to 224,
SAM resizes the longest edge to 1024 and pads the remainder -- so a grid defined in any one model's
token space is a different set of locations in the others. One grid in the frame's own coordinates
is the only version of "the same point" all three can be asked about, and each model's feature at a
point is then the token whose cell contains it: nearest, no interpolation, because interpolating
between tokens invents a representation the model never produced and would smooth exactly the
boundary the radial profile is trying to resolve.

Written before R1 runs, deliberately. The sample grid, the radius field, the flags and the bin
assignment are all independent of any encoder, so they can be computed and checked on CPU while
the GPUs finish the head-only control, and R1 then only has to look up tokens.

The coverage table is the part to read first. A radius bin that is nearly empty on one scanner
cannot support a between-scanner comparison however stable its mean looks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--side", type=int, default=None, help="sample points per axis")
    ap.add_argument("--commit", default="")
    ap.add_argument("--samples-out", required=True, help="npz of the per-frame sample arrays")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.frames.controls import Controls
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames.head_masks import HeadMasks, png_size, warp_to_native
    from representation_analysis.experiments.maps import radial

    side = args.side or radial.SAMPLE_SIDE
    config = Config()
    config.apply_threads()
    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    rows = np.load(args.rows)
    masks = heads.masks_on_grid(found, rows)
    controls = Controls(config, args.controls)
    cones, texts = controls.grids()

    stacks = {"row": [], "x": [], "y": [], "radius": [], "inside_cone": [],
              "inside_text": [], "bin": []}
    ellipses, bins_per_frame, failures = {}, {}, []

    for position, row in enumerate(rows.tolist()):
        name = names[row]
        local = config.paths.local_frame(paths[row])
        width, height = png_size(local)
        native_mask = warp_to_native(masks[row], (width, height))
        ellipse = radial.fit_ellipse(native_mask)
        if not ellipse:
            failures.append({"row": int(row), "name": name, "reason": "degenerate mask"})
            continue
        cone = warp_to_native(np.asarray(cones[row]), (width, height))
        text = warp_to_native(np.asarray(texts[row]), (width, height))
        sampled = radial.sample_points(ellipse, cone, text, width, height, side)
        assigned = radial.bin_index(sampled["radius"], sampled["inside_cone"])

        ellipses[int(row)] = ellipse
        bins_per_frame[int(row)] = assigned
        stacks["row"].append(np.full(sampled["radius"].shape, int(row), dtype=np.int64))
        for key in ("x", "y", "radius", "inside_cone", "inside_text"):
            stacks[key].append(sampled[key])
        stacks["bin"].append(assigned)
        if position % 250 == 0:
            print("  %d/%d" % (position, rows.size), flush=True)

    arrays = {key: np.concatenate(value) for key, value in stacks.items()}
    np.savez_compressed(args.samples_out, side=np.int64(side),
                        radius_edges=radial.RADIUS_EDGES, **arrays)

    coverage = radial.coverage_table(bins_per_frame, scanner_of_row)
    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "sample_side": int(side), "points_per_frame": int(side * side),
        "n_frames": len(bins_per_frame), "n_points": int(arrays["radius"].size),
        "failures": failures,
        "radius_edges": [float(v) for v in radial.RADIUS_EDGES],
        "coverage": coverage,
        "flags": {
            "inside_cone": "the point is in the imaging sector",
            "inside_text": "the point is under the burnt-in annotation mask",
            "outside_frame_content": ("PER MODEL, added once R1 exists: the point is where "
                                      "that model's input holds no real image pixel, such as "
                                      "SAM's zero padding of a non-square frame. Excluded for "
                                      "that model only; the per-frame categories outside_cone "
                                      "and beyond_2.50 apply to every model alike."),
        },
        "limitation": (
            "The normalised radius removes head SIZE from the coordinate, not sampling density. "
            "Millimetres per pixel still differ by scanner, so two points at the same radius are "
            "the same fraction of a head but not the same amount of tissue, imaged at a different "
            "resolution. Any radial profile difference between scanners therefore remains open to "
            "a sampling-density reading, the same limitation block M records for field of view."),
        "ellipse_per_row": ellipses,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))

    labels = coverage["labels"]
    print("\n%d frames, %d points (%d per frame)"
          % (report["n_frames"], report["n_points"], side * side), flush=True)
    print("%-16s%s" % ("bin", "".join("%22s" % m for m in coverage["per_scanner"])), flush=True)
    print("%-16s%s" % ("", "".join("%22s" % "points  share  frames"
                                   for _ in coverage["per_scanner"])), flush=True)
    for label in labels:
        line = "%-16s" % label
        for machine, value in coverage["per_scanner"].items():
            line += "%9d %5.1f%% %6d" % (value["counts"][label], 100 * value["share"][label],
                                         value["frames"][label])
        if label in coverage["greyed_out"]:
            line += "   GREYED"
        print(line, flush=True)
    print("\ngreyed out (<%d frames for some scanner): %s"
          % (radial.MIN_FRAMES_PER_BIN, coverage["greyed_out"] or "none"), flush=True)
    print("\nwrote %s and %s" % (args.samples_out, out), flush=True)


if __name__ == "__main__":
    main()
