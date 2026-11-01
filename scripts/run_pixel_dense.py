#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Task 2 R1, pixel arm: the raw image patch at each sample point, as a dense map. CPU.

Run::

    PYTHONPATH=src:scripts python scripts/run_pixel_dense.py \\
        --rows .../block_m_rows.npy \\
        --masks $ACQAUDIT_DATA/rev8_masks \\
        --listing $ACQAUDIT_DATA/cone_frames_all.json \\
        --commit <hash> --out .../task2_dense/pixels.npy

The floor that says how much of a radial profile is in the image rather than in the encoder. An
untrained network with the encoder's architecture is one floor and answers "what did training
add"; this is the other and answers "what did the architecture add", because it reads the same
locations with no network at all.

**Written in the dense-map shape on purpose.** ``pixels.npy`` plus ``.geometry.npz`` plus
``.provenance.json``, with a 32 x 32 grid of 64-channel cells, so R3 and R4 join it by the same
path lookup and the same ``token_geometry``/``token_index`` calls they use for a ViT. No branch
anywhere downstream knows this arm is not a network. The grid is the sample grid itself:
``canvas = 32``, ``stride = (1, 1)``, so a sample point at grid position ``(i, j)`` lands in cell
``(i, j)`` exactly, which is the identity the other models reach through a resize.

**The patch is the tile, not a window around the tile.** The spec asks for a patch centred on the
sample point with side equal to the sample spacing, and the sample grid is cell centres at
``(i + 0.5) / 32`` of the frame. Those two statements describe the same rectangle: the patches
tile the frame exactly, edge to edge, with no overlap and no gap. So nothing is clipped, every
patch is full of real pixels, and the ``outside frame content`` flag is empty for this arm rather
than merely small. That is recorded rather than assumed -- the geometry is written so that
``radial.outside_frame_content`` computes it the same way it does for SAM and returns nothing.

**The downsample is one resize, and it is exact.** Reducing each tile to 8 x 8 by averaging is
identical to resizing the whole greyscale frame to 256 x 256 with a box filter and then reading
it as 32 x 32 blocks of 8 x 8: each output pixel of a box resize is the area-weighted mean of its
source rectangle, and those rectangles are exactly the tile subcells. Done as one resize because
a per-tile Python loop over 2,677 frames times 1,024 tiles is the kind of cost that gets an arm
dropped for being slow when the arithmetic was never the problem.

**Greyscale, after the text mask.** The same no-text frame the encoders saw, through the same
``masking_transform``, so a burnt-in annotation that was blanked for DINOv2 is blanked here. B-mode
ultrasound is single-channel to begin with; three identical channels would triple the cache for no
information. The sample points under the text mask are excluded downstream by the per-frame
``inside_text`` flag, exactly as they are for every other arm.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SUB = 8
"""Side of the downsampled patch: 8 x 8, so 64 values per sample point."""


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--rows-md5", default=None,
                    help="pins --rows, as run_dense_maps.py requires for an explicit path")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--side", type=int, default=None,
                    help="sample points per axis; defaults to radial.SAMPLE_SIDE. Passing 16 "
                         "here is how the 16-model version's coarser grid is produced, and "
                         "nothing downstream reads the number from anywhere but the geometry.")
    ap.add_argument("--limit", type=int, default=0, help="smoke test only: first N rows")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse()

    from PIL import Image

    from representation_analysis.config import Config, check_pinned
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.maps import radial
    from representation_analysis.experiments.frames.detector_masks import masking_transform
    from representation_analysis.experiments.frames.head_masks import png_size

    began = time.time()
    config = Config()
    config.apply_threads()

    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        every = np.array([str(p) for p in stored["path"]])[cohort.keep]
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    if args.rows_md5:
        check_pinned(args.rows, args.rows_md5)
    rows = np.load(args.rows)
    if args.limit:
        rows = rows[:args.limit]
        print("SMOKE: first %d rows" % len(rows), flush=True)
    paths = [str(p) for p in every[rows]]
    scanner = scanner_all[rows]
    print("%d rows, %s" % (len(rows), {s: int((scanner == s).sum())
                                       for s in sorted(set(scanner.tolist()))}), flush=True)

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")

    side = int(args.side or radial.SAMPLE_SIDE)
    channels = SUB * SUB
    features = np.zeros((len(paths), side, side, channels), dtype=np.float16)
    # ``visible`` equals the canvas for every frame: the grid IS the sample grid, so there is no
    # resize, no crop and no padding, and therefore no cell without image content. Written in the
    # same (width, height) form the other maps use so that one code path reads all of them.
    visible = np.tile(np.array([[side, side]], dtype=np.int64), (len(paths), 1))

    for position, path in enumerate(paths):
        local = config.paths.local_frame(path)
        frame = masked(Image.open(local).convert("RGB"), path).convert("L")
        # One box resize to (side * SUB) and then a block read. Equivalent to averaging each tile
        # down to 8 x 8, and the equivalence is what makes the loop affordable.
        small = np.asarray(frame.resize((side * SUB, side * SUB), Image.BOX), dtype=np.float32)
        tiles = small.reshape(side, SUB, side, SUB).transpose(0, 2, 1, 3)
        features[position] = tiles.reshape(side, side, channels).astype(np.float16)
        if position % 250 == 0:
            print("  %d/%d  %.1fs" % (position, len(paths), time.time() - began), flush=True)

    # Asserted on a value, through the same call the profile will use, rather than argued from the
    # geometry: a sample point must land in the cell whose tile it is the centre of.
    probe_width, probe_height = png_size(config.paths.local_frame(paths[0]))
    xs, ys = radial.sample_grid(probe_width, probe_height, side)
    expected = (np.repeat(np.arange(side), side) * side + np.tile(np.arange(side), side))
    transform = {"canvas": (float(side), float(side)), "visible": (float(side), float(side))}
    got_outside = radial.outside_frame_content(transform, xs, ys, probe_width, probe_height)
    cell_x = np.clip((np.asarray(xs) * side / probe_width).astype(np.int64), 0, side - 1)
    cell_y = np.clip((np.asarray(ys) * side / probe_height).astype(np.int64), 0, side - 1)
    if not np.array_equal(cell_y * side + cell_x, expected):
        raise ValueError("a sample point does not land in its own tile; the identity this arm "
                         "depends on does not hold and the map would be silently misaligned")
    if got_outside.any():
        raise ValueError("%d sample points report no frame content on a grid that is the sample "
                         "grid; the geometry record is wrong" % int(got_outside.sum()))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, features)
    np.savez(out.with_suffix(".geometry.npz"), visible=visible, rows=rows,
             paths=np.array(paths))

    record = {
        "provenance": config.provenance(),
        "commit": args.commit,
        "task": "Task 2 R1 dense maps",
        "model": "pixels",
        "label": "pixels",
        "untrained": False,
        "seed": None,
        "architecture_fingerprint": None,
        "stage": "raw",
        "dense": {
            "model": "pixels",
            "layer": "raw greyscale patch, one sample-spacing tile, downsampled to %d x %d"
                     % (SUB, SUB),
            "grid": [side, side],
            "stride": [1.0, 1.0],
            "input_side": side,
            "transform": "stretch",
            "canvas": side,
            "channels": channels,
            "n_frames": int(len(paths)),
            "dtype": "float16",
            "note": ("the frame's own %d x %d tiling; each tile is the patch centred on its "
                     "sample point with side equal to the sample spacing, so the patches tile "
                     "the frame edge to edge" % (side, side)),
            "token_to_frame": ("the grid IS the sample grid: canvas %d, stride 1, so the sample "
                               "point at grid position (i, j) is cell (i, j) with no resize, no "
                               "crop and no padding" % side),
        },
        "row_set": {"file": str(args.rows), "n_rows": int(len(rows)),
                    "per_scanner": {s: int((scanner == s).sum())
                                    for s in sorted(set(scanner.tolist()))},
                    "keyed_by": "cohort path, so a later restriction to the 2,563 shared rows is "
                                "done by path and not by position"},
        "outside_frame_content": {
            "model": "pixels",
            "grid": [side, side],
            "transform": "stretch",
            "share_outside_frame_content": 0.0,
            "per_scanner": {s: {"n_frames": int((scanner == s).sum()),
                                "share_outside_frame_content": 0.0}
                            for s in sorted(set(scanner.tolist()))},
            "why": ("empty for this arm, and checked rather than asserted: the patches tile the "
                    "frame, so every sample point has a patch full of real pixels. This is the "
                    "one arm with no scanner-correlated exclusion, which is part of why it is "
                    "the floor worth quoting beside SAM's."),
        },
        "patch": {"side_rule": "frame width / %d horizontally, frame height / %d vertically, in "
                               "original-frame pixels" % (side, side),
                  "downsample": "%d x %d, area mean (box filter)" % (SUB, SUB),
                  "colour": "greyscale after the no-text mask",
                  "values": "0 to 255, not standardised; the probe standardises per bin"},
        "limitation": (
            "This arm has no receptive field at all, which is the point: unlike a patch token it "
            "cannot have seen the rest of the image. It is therefore the one arm for which "
            "'where the signal is expressed' and 'where it comes from' are the same place, and "
            "the gap between it and the encoders is the part of a radial profile that is not "
            "already in the raw image at that location."),
        "seconds": round(time.time() - began, 1),
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(record, indent=1, default=str))

    print("\nwrote %s  grid %dx%d  %d channels  %d frames  %.1f MB"
          % (out, side, side, channels, len(paths), out.stat().st_size / 1e6), flush=True)
    print("checks: sample point lands in its own tile OK; no cell without frame content OK",
          flush=True)
    print("done in %.1fs" % (time.time() - began), flush=True)


if __name__ == "__main__":
    main()
