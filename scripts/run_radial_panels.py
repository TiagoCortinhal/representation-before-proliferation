#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Task 2 R2 review panels: the ring overlay beside the sample points it defines. CPU.

One panel per frame, two halves:

* **left, the overlay** — the no-text frame with rings at r = 0.5, 1, 1.5, 2 and 2.5. r = 1 is
  red because it is the only ring a reader has to check against the anatomy; the rest are
  reference marks. 2.5 is drawn because that is where `RADIUS_EDGES` stops, and a figure showing
  bins up to 2.5 should show where 2.5 is. Rings are CLIPPED to the frame, and the title says
  what share of each ring was lost, because a clipped arc looks identical whether the ring is
  small or cut away;
* **right, the sampling** — the same frame with the 32 x 32 sample points, coloured by radius
  bin, from a SEQUENTIAL perceptually-uniform map (viridis by default, magma available), with a
  colour bar down the right edge. Sequential and not categorical: the first version cycled eight
  categorical colours over ten bins, so r = 0.125 and r = 2.125 came out the same colour, and
  radius is ordered. `outside_cone` and text-mask points are grey; `beyond_2.50` is an open
  square rather than a ramp colour, since it is its own category and not the eleventh bin.

The two halves share a frame and a fitted ellipse, so a reader can see directly that a point's
colour is the ring it falls between. That is the claim R2 rests on, and it is easier to check by
eye here than in any table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.maps import radial
from representation_analysis.experiments.frames.controls import Controls
from representation_analysis.experiments.frames.detector_masks import masking_transform
from representation_analysis.experiments.frames.head_masks import (BRAIN, SUB_PLANES, HeadMasks,
                                                            decode_uncompressed_rle,
                                                            warp_to_native)

def sequential_colours(n: int, name: str = "viridis") -> list:
    """``n`` colours sampled evenly from a SEQUENTIAL map, as 8-bit RGB.

    Sequential, not categorical. The first version cycled an eight-colour categorical palette
    over ten bins, so r = 0.125 and r = 2.125 were drawn the same colour. Radius is ORDERED: a
    reader should be able to see the gradient run outward without consulting a key, and two
    distant bins must never collide. viridis and magma are both perceptually uniform and
    colour-blind-safe.
    """
    from matplotlib import colormaps

    ramp = colormaps[name]
    return [tuple(int(round(255 * channel)) for channel in ramp(index / max(n - 1, 1))[:3])
            for index in range(n)]


GREY = (130, 130, 130)
"""Excluded points: outside the cone, or inside the text mask. One colour, because the reason a
point is excluded is a category and not a position on the radius ramp."""

BEYOND = (255, 255, 255)
"""``beyond_2.50``, drawn as an open square rather than given a ramp colour: it is its own
category and not the eleventh bin, and a filled colour would put it on the gradient."""


def colour_bar(height: int, colours, width: int = 26, margin: int = 6) -> np.ndarray:
    """A vertical strip of the ramp, so the panel carries its own key.

    Low radius at the bottom and high at the top, which is the direction a reader expects of a
    quantity that grows outward from a centre.
    """
    bar = np.full((height, width + 2 * margin, 3), 255, dtype=np.uint8)
    inner = height - 2 * margin
    for position in range(inner):
        index = int(position * len(colours) / max(inner, 1))
        bar[height - margin - 1 - position, margin:margin + width] = colours[
            min(index, len(colours) - 1)]
    return bar


def stamp(canvas: np.ndarray, x: float, y: float, colour, radius: int = 2,
          hollow: bool = False) -> None:
    """Mark one sample point, clipped to the canvas."""
    height, width = canvas.shape[0], canvas.shape[1]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if hollow and max(abs(dx), abs(dy)) != radius:
                continue
            row, column = int(round(y)) + dy, int(round(x)) + dx
            if 0 <= row < height and 0 <= column < width:
                canvas[row, column] = colour


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--per-scanner", type=int, default=5)
    ap.add_argument("--side", type=int, default=radial.SAMPLE_SIDE)
    ap.add_argument("--colourmap", default="viridis", choices=("viridis", "magma"),
                    help="the SEQUENTIAL map the radius bins are coloured with")
    ap.add_argument("--commit", default="")
    ap.add_argument("--panels", required=True, help="directory for the PNG panels")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from PIL import Image

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        every = np.array([str(p) for p in stored["path"]])[cohort.keep]
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    rows = np.load(args.rows)
    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")
    controls = Controls(config, args.controls)
    cones, texts = controls.grids()

    # The Brain masks, decoded once at full resolution and keyed by frame name.
    heads = HeadMasks(config, args.annotations)
    masks_by_name: dict = {}
    for sub_plane in SUB_PLANES:
        document = json.loads((heads.root / "JSON_COCO" / ("%s.json" % sub_plane)).read_text())
        categories = {c["id"]: c["name"] for c in document["categories"]}
        name_of = {i["id"]: Path(i["file_name"]).stem for i in document["images"]}
        for annotation in document["annotations"]:
            if categories.get(annotation["category_id"]) != BRAIN:
                continue
            segmentation = annotation.get("segmentation")
            if isinstance(segmentation, dict):
                try:
                    masks_by_name[name_of[annotation["image_id"]]] = decode_uncompressed_rle(
                        segmentation)
                except ValueError:
                    continue

    n_bins = len(radial.RADIUS_EDGES) - 1
    ramp = sequential_colours(n_bins, args.colourmap)

    panels = Path(args.panels)
    panels.mkdir(parents=True, exist_ok=True)
    record: dict = {"design": __doc__, "commit": args.commit,
                    "provenance": config.provenance(),
                    "ring_scales": list(radial.RING_SCALES),
                    "bin_labels": radial.bin_labels(), "per_scanner": {}}

    for machine in sorted(set(scanner_all[rows].tolist())):
        chosen = [int(r) for r in rows[scanner_all[rows] == machine][:args.per_scanner]]
        folder = panels / machine.replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        drawn = []
        for row in chosen:
            path = str(every[row])
            name = Path(path).stem
            mask = masks_by_name.get(name)
            if mask is None:
                continue
            picture = masked(Image.open(path).convert("RGB"), path)
            frame = np.asarray(picture, dtype=np.uint8)
            height, width = frame.shape[0], frame.shape[1]
            fitted = radial.fit_ellipse(warp_to_native(mask, (width, height)))
            if not fitted:
                continue

            overlay = radial.ring_overlay(frame, fitted)
            lost = radial.ring_coverage(fitted, width, height)

            # The cone and text grids are cached on a 256-square control grid, and
            # sample_points wants masks on the frame's NATIVE grid. Lifting them with the same
            # warp_to_native the sampler uses keeps the two scripts agreeing about where a point
            # is; indexing the control grid directly raised IndexError at row 263 of 256.
            cone = warp_to_native(np.asarray(cones[row]), (width, height))
            text = warp_to_native(np.asarray(texts[row]), (width, height))
            points = radial.sample_points(fitted, cone, text, width, height, args.side)
            index = radial.bin_index(points["radius"], points["inside_cone"])
            sampling = np.array(frame, dtype=np.uint8, copy=True)
            counts: dict = {}
            for position in range(len(index)):
                which = int(index[position])
                if points["inside_text"][position] or which == -1:
                    colour, hollow, key = GREY, False, "grey (outside cone or text)"
                elif which == -2:
                    colour, hollow, key = BEYOND, True, "beyond_2.50"
                else:
                    colour, hollow = ramp[which], False
                    key = radial.bin_labels()[which]
                counts[key] = counts.get(key, 0) + 1
                stamp(sampling, points["x"][position], points["y"][position], colour,
                      hollow=hollow)

            gap = np.full((height, 12, 3), 255, dtype=np.uint8)
            Image.fromarray(np.concatenate(
                [overlay, gap, sampling, colour_bar(height, ramp)], axis=1)).save(
                folder / ("%s.png" % name))
            drawn.append({"frame": name, "row": int(row), "size": [width, height],
                          "axis_ratio": float(min(fitted["semi_major_px"],
                                                  fitted["semi_minor_px"])
                                              / max(fitted["semi_major_px"],
                                                    fitted["semi_minor_px"])),
                          "ring_share_outside_frame": lost,
                          "points_per_bin": counts})
            print("  %-34s rings outside frame %s" % (name, {k: round(v, 3)
                                                             for k, v in lost.items()}),
                  flush=True)
        record["per_scanner"][machine] = {"n_panels": len(drawn), "frames": drawn,
                                          "folder": str(folder)}
        print("%-14s %d/%d panels -> %s" % (machine, len(drawn), len(chosen), folder), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
