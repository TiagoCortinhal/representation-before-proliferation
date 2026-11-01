#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Do burned-in screen elements survive into the no-text frame, the input to every cache? CPU.

The mean no-text frame of all three scanners shows a bright strip down the far left edge and a
block in the top right corner. Both sit outside the imaged sector. If they survive text masking
they are not a property of this diagnostic -- they are in the exact array every encoder was fed,
in the ``none`` arm of the head-only control, and in every embedding cache built from the
``no-text`` condition. That is a different and much larger problem than a dark band, and it is
why this check exists separately and runs before R3 rather than after it.

**The question is per PIXEL and per FRAME, not per region.** Hard-coding "the far-left strip" as a
column range would answer a question about a box somebody drew by eye. Instead every pixel is
classified from the data:

* how often is it NON-ZERO in the no-text frame (``--floor`` grey levels, to ignore sensor noise);
* how often is it inside the CONE mask;
* how often is it inside the TEXT mask.

A pixel that is almost always non-zero and almost never inside either mask is a burned-in element
that masking does not remove. Those are counted, bounded and drawn. A pixel that is non-zero and
inside the cone is simply image.

There is deliberately no statistic for "non-zero inside the text mask". It sounds like the check
for masking that failed to apply, and it is not: ``fill_flat`` replaces masked pixels with the
per-channel MEAN OF THE VISIBLE PIXELS, so a correctly masked region is non-zero by construction.
An earlier version reported thousands of such pixels per scanner and read as an alarm about the
masking when it was measuring the fill working as designed.

**What this can and cannot conclude.** ``no-text`` is ``("drop_text",)`` -- it removes the text and
KEEPS the margin, as ``detector_masks.CONDITIONS`` documents. So chrome outside the cone surviving
here is the specified behaviour, not a defect. What the numbers are for is the size of the
confound: how much fixed, scanner-specific content sits in the published input, over how many
distinct CLIPS, and whether the Task 1 crops reach it.

**The verdict is stated, not left to a reader of three maps.** The alarm condition is: any pixel
non-zero in more than ``--prevalence`` of a scanner's frames while inside neither mask. If that
fires the script says so in its first printed line, because the instruction attached to it is to
stop before R3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.frames.controls import Controls
from representation_analysis.experiments.frames import block_m
from representation_analysis.experiments.frames.detector_masks import masking_transform
from representation_analysis.experiments.frames.head_masks import warp_to_native


def boxes_of(flags: np.ndarray, min_pixels: int = 40) -> list:
    """Bounding boxes of the connected components of ``flags``, largest first.

    A plain flood fill rather than scipy.label: the dependency is not in the pinned environment
    and the components here are few and large.
    """
    height, width = flags.shape
    seen = np.zeros_like(flags, dtype=bool)
    out = []
    for start_y in range(height):
        for start_x in range(width):
            if not flags[start_y, start_x] or seen[start_y, start_x]:
                continue
            stack = [(start_y, start_x)]
            seen[start_y, start_x] = True
            cells = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < height and 0 <= nx < width
                            and flags[ny, nx] and not seen[ny, nx]):
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(cells) < min_pixels:
                continue
            ys = [c[0] for c in cells]
            xs = [c[1] for c in cells]
            out.append({"n_pixels": len(cells),
                        "top": int(min(ys)), "bottom": int(max(ys)),
                        "left": int(min(xs)), "right": int(max(xs))})
    return sorted(out, key=lambda b: -b["n_pixels"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--crops", default=None,
                    help="window_crops_179.npz; the window-overlap columns are omitted without it")
    ap.add_argument("--scanners", nargs="*", default=["Aloka", "Voluson S10", "Voluson E6"])
    ap.add_argument("--floor", type=float, default=10.0,
                    help="grey level above which a pixel counts as non-zero")
    ap.add_argument("--prevalence", type=float, default=0.90,
                    help="a pixel is burned in when it is non-zero in more than this share")
    ap.add_argument("--mask-share", type=float, default=0.50,
                    help="a pixel counts as covered by a mask above this share of frames")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--commit", default="")
    ap.add_argument("--figure", required=True)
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

    if args.rows:
        rows = np.load(args.rows)
        row_record = {"source": args.rows}
    else:
        rows = np.load(config.row_set(block_m.SHARED_ROWS))
        row_record = config.row_set_record(block_m.SHARED_ROWS)

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")
    cones, texts = Controls(config, args.controls).grids()

    crops: dict = {}
    if args.crops:
        from representation_analysis.experiments.frames import head_windows
        with np.load(args.crops) as stored_crops:
            placed_rows = np.asarray(stored_crops["row"], dtype=np.int64)
        crops = head_windows.load_crops(args.crops, placed_rows, head_windows.CHOSEN_SIDE,
                                        (661, 959))

    record: dict = {"design": __doc__, "commit": args.commit,
                    "provenance": config.provenance(), "row_set": row_record,
                    "rule": {"floor": args.floor, "prevalence": args.prevalence,
                             "mask_share": args.mask_share},
                    "per_scanner": {}}
    alarms: list = []
    figure_data: dict = {}

    for machine in args.scanners:
        chosen = [int(r) for r in rows if scanner_all[r] == machine]
        if args.limit:
            chosen = chosen[:args.limit]
        if not chosen:
            continue

        by_size: dict = {}
        for row in chosen:
            frame = masked(Image.open(str(every[row])).convert("RGB"), str(every[row]))
            by_size.setdefault((frame.size[1], frame.size[0]), []).append(row)

        groups: dict = {}
        for size, members in sorted(by_size.items(), key=lambda kv: -len(kv[1])):
            height, width = size
            if len(members) / float(len(chosen)) < 0.05:
                groups["%dx%d" % size] = {"n_frames": len(members),
                                          "note": "below 5% of the scanner, not profiled"}
                continue
            nonzero = np.zeros((height, width), dtype=np.float64)
            in_cone = np.zeros((height, width), dtype=np.float64)
            in_text = np.zeros((height, width), dtype=np.float64)
            frame_sum = np.zeros((height, width), dtype=np.float64)
            per_frame = []

            for row in members:
                grey = np.asarray(masked(Image.open(str(every[row])).convert("RGB"),
                                         str(every[row])), dtype=np.float64).mean(axis=2)
                cone = warp_to_native(np.asarray(cones[row]), (width, height)).astype(bool)
                text = warp_to_native(np.asarray(texts[row]), (width, height)).astype(bool)
                hot = grey > args.floor
                nonzero += hot
                in_cone += cone
                in_text += text
                frame_sum += grey
                # Per frame: of the pixels this frame lights up, how many are outside BOTH masks.
                outside_both = hot & ~cone & ~text
                per_frame.append(float(outside_both.sum()) / float(hot.sum())
                                 if hot.sum() else 0.0)

            n = float(len(members))
            nonzero_prev, cone_prev, text_prev = nonzero / n, in_cone / n, in_text / n
            burned = ((nonzero_prev > args.prevalence)
                      & (cone_prev <= args.mask_share)
                      & (text_prev <= args.mask_share))
            # There is deliberately NO "non-zero inside the text mask" statistic. An earlier
            # version had one and it was meaningless: `fill_flat` replaces masked pixels with the
            # per-channel MEAN OF THE VISIBLE PIXELS, not with zero, so a correctly masked text
            # region is non-zero by construction. The field reported thousands of pixels on every
            # scanner and read as an alarm about masking that was not being applied, when it was
            # measuring the fill working as designed.

            shares = np.asarray(per_frame)
            chrome = boxes_of(burned)[:8]

            # Distinct clips: FETAL PLANES frame names are Patient<id>_Plane<n>_<k>_of_<m>, so
            # the clip is everything before the last two fields.
            clips = {"_".join(Path(str(every[row])).stem.split("_")[:2]) for row in members}

            # Do the Task 1 crops land on the chrome? Only asked of the windows, because that is
            # where a scanner number would be read from. The head window sits inside the Brain
            # mask and should never reach the margin; the outside window is drawn in the cone but
            # away from the head, so it is the one that can.
            windows: dict = {}
            for condition in ("head_window", "outside_window"):
                if not crops:
                    windows[condition] = "no crop cache supplied"
                    continue
                touched, placed = 0, 0
                for row in members:
                    crop = crops.get(condition, {}).get(int(row))
                    if crop is None or not crop.placed:
                        continue
                    placed += 1
                    left, top, right, bottom = crop.on(height, width)
                    if burned[max(0, top):bottom, max(0, left):right].any():
                        touched += 1
                windows[condition] = {"n_placed": placed, "n_touching_chrome": touched,
                                      "share": (touched / placed) if placed else None}

            groups["%dx%d" % size] = {
                "n_frames": len(members), "height": height, "width": width,
                "n_pixels": int(height * width),
                "burned_in_outside_both_masks": {
                    "n_pixels": int(burned.sum()),
                    "share_of_frame": float(burned.mean()),
                    "boxes": chrome},
                "per_frame_share_outside_both": {
                    "median": float(np.median(shares)), "mean": float(shares.mean()),
                    "max": float(shares.max()),
                    "share_of_frames_above_1pc": float((shares > 0.01).mean())},
                # How many DISTINCT CLIPS the group covers. Frames of one clip are near-copies,
                # so "present in 99% of frames" over a handful of clips is a much weaker claim
                # than the same number over a hundred. The smoke run took eight frames in row
                # order and they were almost certainly one clip.
                "clips": {"n_clips": len(clips), "n_frames": len(members),
                          "frames_per_clip": round(len(members) / max(len(clips), 1), 1)},
                "window_overlap_with_chrome": windows,
            }
            if burned.sum():
                alarms.append("%s %dx%d: %d pixels" % (machine, width, height, int(burned.sum())))
            if machine not in figure_data:
                figure_data[machine] = {"mean_frame": frame_sum / n, "burned": burned,
                                        "size": size, "n": len(members)}
            print("%-14s %-10s n=%4d (%d clips)  chrome outside both masks: %6d px (%.4f of "
                  "frame)  frames with any: %.3f"
                  % (machine, "%dx%d" % size, len(members), len(clips), int(burned.sum()),
                     float(burned.mean()), float((shares > 0).mean())), flush=True)
            for condition in ("head_window", "outside_window"):
                got = windows.get(condition)
                if isinstance(got, dict) and got.get("share") is not None:
                    print("      %-15s %d of %d crops touch the chrome (%.3f)"
                          % (condition, got["n_touching_chrome"], got["n_placed"],
                             got["share"]), flush=True)
            for box in groups["%dx%d" % size]["burned_in_outside_both_masks"]["boxes"][:4]:
                print("      box rows %d-%d cols %d-%d  %d px"
                      % (box["top"], box["bottom"], box["left"], box["right"],
                         box["n_pixels"]), flush=True)

        record["per_scanner"][machine] = {"n_frames": len(chosen), "groups": groups}

    record["alarm"] = bool(alarms)
    record["verdict"] = (
        "BURNED-IN ELEMENTS SURVIVE TEXT MASKING. They are in the no-text frame, which is the "
        "input to every cache and to the Task 1 `none` arm, not only to this diagnostic. "
        "Affected: " + "; ".join(alarms)
        if alarms else
        "CLEAN: no pixel is non-zero in more than %d%% of a scanner's frames while lying outside "
        "both the cone and the text mask. The bright strip and the corner block do not survive "
        "into the no-text input." % round(100 * args.prevalence))
    print("\n%s" % record["verdict"], flush=True)

    if figure_data:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order = [m for m in args.scanners if m in figure_data]
        fig, axes = plt.subplots(1, len(order), figsize=(4.0 * len(order), 3.4), squeeze=False)
        for column, machine in enumerate(order):
            got = figure_data[machine]
            cell = axes[0][column]
            cell.imshow(got["mean_frame"], cmap="gray", vmin=0, vmax=255)
            overlay = np.zeros(got["mean_frame"].shape + (4,), dtype=float)
            overlay[got["burned"]] = (1.0, 0.0, 0.0, 0.65)
            cell.imshow(overlay)
            cell.set_title("%s\n%d frames; red = outside both masks" % (machine, got["n"]),
                           fontsize=8)
            cell.axis("off")
        fig.suptitle("Pixels non-zero in >%d%% of frames after text masking"
                     % round(100 * args.prevalence), fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        stem = Path(args.figure)
        stem.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".png", ".pdf"):
            fig.savefig(stem.with_suffix(suffix), dpi=200, bbox_inches="tight")
        plt.close(fig)
        record["figure"] = [str(stem.with_suffix(s)) for s in (".png", ".pdf")]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
