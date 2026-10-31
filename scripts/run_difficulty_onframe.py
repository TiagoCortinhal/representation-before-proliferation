#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Difficulty 4b: where on a frame do the encoders agree about getting it right?

Run::

    PYTHONPATH=src:scripts python scripts/run_difficulty_onframe.py \\
        --samples out/<commit>/results/samples.npz \\
        --sample-report out/<commit>/reports/sample.json \\
        --oof out/task2_final/reports/radial_decoding \\
        --commit <hash> --out <folder>/r5b_difficulty

The companion to the on-frame decodability figure, and it asks a different question. That one
paints a value estimated over all 2,563 frames onto an example frame, so the frame is an
illustration. This one paints **that frame's own result**: for each radius ring, the share of the
clean encoders whose out-of-fold prediction for THIS frame in THIS ring was correct. Nothing is
averaged over other frames, so a panel is a statement about the frame under it.

**Frames are chosen by measured difficulty, not by eye.** Difficulty is the mean probability the
probes put on the frame's true sub-plane, restricted to the rings inside the head (r < 1), which
is where the sub-plane signal lives. Per scanner the two easiest, the two hardest, and the two
most SPLIT are drawn -- split meaning the share of encoders that are right sits nearest a half,
which is where the encoders disagree with each other rather than with the label.

Leave-one-model-out, as the spec asks, is computed and recorded. For ranking frames it is the
same ordering as the plain mean over encoders -- the leave-one-out mean of a fixed set differs
from the full mean by a constant factor at each frame -- so the figure says "mean over encoders"
and the JSON carries both.

**Untrained twins alongside, on the same frames.** A frame that every encoder gets wrong may be
degraded rather than informative, and the twins are what separates those two readings: if the
twins also fail there, the frame is hard for everyone and says little about training.

Sub-plane rows first, then scanner, because the sub-plane is the target whose difficulty varies
across frames; the scanner is near ceiling almost everywhere and is drawn for contrast.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = {
    "DINOv2-B": ("DINOv2-B_final", ["random_DINOv2-B_s0_final"]),
    "DINOv2": ("DINOv2_final", ["random_DINOv2_s0_final"]),
    "MAE-B": ("MAE-B_final", ["random_MAE-B_s0_final"]),
    "Sup-ViT-B": ("Sup-ViT-B_final", ["random_MAE-B_s0_final"]),
    "RAD-DINO": ("RAD-DINO_final", ["random_RAD-DINO_s0_final"]),
    "ConvNeXt-B": ("ConvNeXt-B_third", ["random_ConvNeXt-B_s0_third"]),
    "ResNet50": ("ResNet50_third", ["random_ResNet50_s0_third"]),
}

CLASSES = 3
"""Three classes for both targets, so one chance correction serves both."""


def corrected(value):
    """Chance-corrected: ``(p - 1/k) / (1 - 1/k)``, k = 3.

    The printed difficulty used to be the raw mean probability on the true class, while every
    other figure in the pack reports the corrected scale. Same quantity, different zero, and a
    reader moving between figures had no way to see which one they were looking at. Corrected
    here too, on Tiago's ruling of 28 October. The JSON carries both.

    Note what this does NOT fix: a corrected 0 means chance, not failure, and the SELECTION is
    unchanged because the correction is monotone -- easiest, hardest and most split are the same
    frames as before.
    """
    import numpy as np_
    return (np_.asarray(value, dtype=float) - 1.0 / CLASSES) / (1.0 - 1.0 / CLASSES)


INSIDE_HEAD = 4
"""Rings 0 to 3 are r < 1. Difficulty is measured there and nowhere else: outside the skull the
sub-plane is barely decodable for any arm, so including those rings would rank frames by how much
surround they happen to show."""

SKULL_COLOUR = "#1f6fd0"
SKULL_WIDTH = 1.3
OTHER_RING_WIDTH = 0.35
OTHER_RING_ALPHA = 0.55
"""Thinner and fainter than before, because there are now ten rings rather than four."""

RING_DRAW = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5)
"""EVERY bin edge, which is `radial.RADIUS_EDGES[1:]`.

Four rings were drawn before while the painted cells change colour at all ten edges, so six of the
nine visible band boundaries carried no mark and the bands read as offset from the rings. The
alignment is exact: `check_bin_alignment.py` feeds each drawn ring's own points back through the
assignment metric and gets its scale back to machine precision. What was missing was the marks, not
the agreement."""

LABELLED_RINGS = (0.5, 1.0, 1.5, 2.0)
"""Which rings carry a printed number. Labelling all ten crowds the top of the head."""
ALPHA = 0.75
PER_GROUP = 1
"""Frames per difficulty group per scanner, and therefore BLOCKS per scanner.

One by default. Each case is now its own block with its own raw frame, because the cases are
different frames of different section levels: a dark panel beside a bright one could be a harder
frame or simply a different sub-plane, and the earlier layout -- one frame per scanner, six cases
sharing it -- could not tell those apart. Two per group is reachable with --per-group 2 at the
cost of doubling the height."""

GROUPS = ("easiest", "most split", "hardest")


def match_bar_to_panels(figure, handle, axes, alpha: float, backdrop: float):
    """Draw a colour bar that shows what the PANEL shows, not what the colormap shows.

    The painted cells are alpha-blended over a greyscale ultrasound frame, so a cell at value v
    is ``alpha * cmap(v) + (1 - alpha) * frame``. A colour bar drawn at full opacity over white
    is therefore a different colour at every value, and the figure invites the reader to look up
    a colour that does not appear anywhere in it.

    This gives the bar the same alpha as the cells and sets the axes behind it to the frame's own
    median grey, so the bar is the same blend the panels are. It matches exactly wherever the
    frame sits at its median, and approximately elsewhere -- which is the best a single bar can
    do for a backdrop that varies per pixel, and far better than being wrong everywhere.
    """
    bar = figure.colorbar(handle, cax=axes)
    axes.set_facecolor((backdrop, backdrop, backdrop))
    bar.solids.set_alpha(alpha)
    bar.ax.tick_params(labelsize=5.5)
    return bar


def value_colormap(plt, np_):
    """magma with its black floor trimmed off, so "zero" cannot be mistaken for "no data".

    Blank cells -- outside the imaging cone, beyond r = 2.5, or under the burnt-in text mask --
    are drawn as nan and let the greyscale frame show through, and an ultrasound frame is mostly
    dark. magma's low end is pure black, so a measured value of 0 and a cell with no measurement
    at all rendered as the same near-black, and on the hardest frames that is most of the panel.

    Starting the ramp at 0.15 of magma makes the bottom of the scale a visible deep purple. The
    colour bar is built from the same map, so the scale a reader looks up is the scale drawn.
    """
    from matplotlib.colors import LinearSegmentedColormap

    base = plt.get_cmap("magma")
    return LinearSegmentedColormap.from_list("magma_floor",
                                             base(np_.linspace(0.15, 1.0, 256)))


def load_oof(folder: Path) -> dict:
    out = {}
    for path in sorted(folder.glob("*_oof.npz")):
        with np.load(path, allow_pickle=True) as stored:
            out[path.stem[: -len("_oof")]] = {key: stored[key] for key in stored.files}
    return out


def share_correct(store: dict, stems: list, target: str, n_bins: int) -> tuple:
    """Per bin per frame: share of the given arms that were right, and how many were measured."""
    present = [s for s in stems if s in store]
    if not present:
        return None, None
    right = np.zeros((n_bins, len(store[present[0]][target])), dtype=np.float64)
    counted = np.zeros_like(right)
    for stem in present:
        block = store[stem]
        correct = block["%s_predicted" % target] == block[target][None, :]
        covered = block["%s_covered" % target]
        right += np.where(covered, correct, 0.0)
        counted += covered
    with np.errstate(invalid="ignore"):
        return np.where(counted > 0, right / np.maximum(counted, 1), np.nan), counted


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--sample-report", required=True)
    ap.add_argument("--rings", required=True,
                    help="R2 rings.json, for the example frame of each scanner")
    ap.add_argument("--oof", required=True)
    ap.add_argument("--difficulty-target", default="subplane", choices=("subplane", "scanner"),
                    help="which target ranks the frames. The panels always show both; this "
                         "chooses what easiest, most split and hardest MEAN.")
    ap.add_argument("--per-group", type=int, default=PER_GROUP,
                    help="difficulty cases per group per scanner; each is a block")
    ap.add_argument("--paint", default="smooth", choices=("smooth", "cells"),
                    help="how a per-bin value is drawn on the frame. 'smooth' interpolates "
                         "against the radius field at image resolution; 'cells' paints the "
                         "32 x 32 sample mosaic, which is what the earlier figures did and what "
                         "made the bands look offset from the rings. 'smooth' needs --controls.")
    ap.add_argument("--controls", default=None,
                    help="controls output directory, for the cone and burnt-in text masks at "
                         "full resolution. Required by --paint smooth; without it the painted "
                         "region could only be masked by upsampling the 32 x 32 flags, which "
                         "would put the mosaic back at the edges.")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.paint == "smooth" and not args.controls:
        raise SystemExit("--paint smooth needs --controls for the full-resolution masks; "
                         "pass --paint cells to keep the old sample mosaic")

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "mathtext.rm": "cmr10",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7})
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from PIL import Image

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.maps import radial
    from representation_analysis.experiments.frames.head_masks import warp_to_native

    value_cmap = value_colormap(plt, np)

    config = Config()
    config.apply_threads()
    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        cohort_paths = np.array([str(p) for p in stored["path"]])[cohort.keep]

    cones = texts = None
    if args.paint == "smooth":
        from representation_analysis.experiments.frames.controls import Controls
        cones, texts = Controls(config, args.controls).grids()

    store = load_oof(Path(args.oof))
    if not store:
        raise SystemExit("no *_oof.npz in %s" % args.oof)
    labels = radial.bin_labels()
    n_bins = len(labels)

    trained = [stem for stem, _ in ENCODERS.values() if stem in store]
    twins = sorted({t for _, ts in ENCODERS.values() for t in ts if t in store})
    if not trained:
        raise SystemExit("none of the clean encoders has an _oof file")
    reference = store[trained[0]]
    frame_rows = reference["row"]
    scanner = np.array([str(s) for s in reference["scanner"]])
    subplane = np.array([str(s) for s in reference["subplane"]])

    shares = {}
    for target in ("subplane", "scanner"):
        shares[("trained", target)] = share_correct(store, trained, target, n_bins)[0]
        shares[("untrained", target)] = share_correct(store, twins, target, n_bins)[0]

    # Difficulty on the chosen target: mean probability on the true class inside the head, over
    # the encoders. Inside the head for BOTH targets, so the two figures rank frames over the
    # same region and a frame that moves between them moved for a reason about the target rather
    # than about which rings were counted.
    ranked = args.difficulty_target
    probability = np.zeros((n_bins, len(frame_rows)))
    counted = np.zeros_like(probability)
    for stem in trained:
        block = store[stem]
        probability += np.where(block["%s_covered" % ranked],
                                block["%s_probability" % ranked], 0.0)
        counted += block["%s_covered" % ranked]
    with np.errstate(invalid="ignore"):
        per_bin_probability = np.where(counted > 0, probability / np.maximum(counted, 1), np.nan)
    difficulty_raw = np.nanmean(per_bin_probability[:INSIDE_HEAD], axis=0)
    difficulty = corrected(difficulty_raw)
    # Leave-one-model-out, recorded for the JSON: for a fixed set the ordering is identical.
    lomo = {}
    for stem in trained:
        others = [s for s in trained if s != stem]
        got = share_correct(store, others, ranked, n_bins)[0]
        lomo[stem] = float(np.nanmean(got[:INSIDE_HEAD]))

    inside_share = np.nanmean(shares[("trained", ranked)][:INSIDE_HEAD], axis=0)

    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    sample_rows = samples["row"].reshape(-1, per_frame)[:, 0]
    bins_all = samples["bin"].reshape(-1, per_frame)
    text_all = samples["inside_text"].reshape(-1, per_frame)
    position_of_row = {int(r): i for i, r in enumerate(sample_rows.tolist())}
    ellipses = json.loads(Path(args.sample_report).read_text())["ellipse_per_row"]

    # Median grey of the example frames, in display units, so the colour bars can sit on the
    # same backdrop the painted cells do.
    backdrop = 0.25
    per_group = max(1, int(args.per_group))
    rings = json.loads(Path(args.rings).read_text())
    examples = {}
    for machine in ("Aloka", "Voluson E6", "Voluson S10"):
        drawn = [r for r in rings["overlays"].get(machine, []) if r.get("drawn")]
        if drawn:
            examples[machine] = drawn[0]

    machines = ("Aloka", "Voluson E6", "Voluson S10")
    chosen: dict = {}
    for machine in machines:
        mine = np.flatnonzero((scanner == machine) & np.isfinite(difficulty))
        if mine.size < 3 * per_group:
            continue
        order = mine[np.argsort(-difficulty[mine])]
        easiest = order[:per_group]
        hardest = order[-per_group:]
        rest = [i for i in mine if i not in set(easiest.tolist()) | set(hardest.tolist())]
        split = sorted(rest, key=lambda i: abs(inside_share[i] - 0.5))[:per_group]
        chosen[machine] = {"easiest": easiest.tolist(), "most split": list(split),
                           "hardest": hardest.tolist()}

    panels = [("subplane", "trained"), ("subplane", "untrained"),
              ("scanner", "trained"), ("scanner", "untrained")]

    # ONE BLOCK PER DIFFICULTY CASE. Each block carries its own raw frame, named with the machine
    # and the sub-plane, then that frame's four panels. The cases are different frames of
    # different section levels, so a block cannot share a frame with its neighbours: the earlier
    # layout gave one frame per scanner and six cases beneath it, which made a dark panel
    # ambiguous between a harder frame and a different sub-plane.
    cases = []
    for machine in [m for m in machines if m in chosen]:
        for group in GROUPS:
            for offset, frame_index in enumerate(chosen[machine][group]):
                cases.append((machine, group, offset, frame_index))

    figure = plt.figure(figsize=(1.45 * (len(panels) + 1.7) + 0.9, 1.45 * len(cases) + 0.8))
    outer = GridSpec(len(cases), 1, figure=figure, hspace=0.42,
                     left=0.045, right=0.955, top=0.955, bottom=0.02)
    # A standing title naming the ranking target. The two variants are otherwise identical in
    # layout and panels, so without it the only way to tell them apart is to read a case title
    # and work out which target produced the ordering.
    figure.suptitle(
        "Difficulty ranked by %s   (panels show both targets)"
        % ("SUB-PLANE" if ranked == "subplane" else "SCANNER"),
        fontsize=10, y=0.992)
    record = {"commit": args.commit, "n_trained": len(trained), "n_twins": len(twins),
              "trained": trained, "twins": twins, "per_group": per_group,
              "difficulty": ("mean probability on the true %s over rings r < 1"
                             % ("sub-plane" if ranked == "subplane" else "scanner")),
              "ranked_by": ranked, "paint": args.paint,
              "paint_note": ("values are a function of r alone in both modes; 'smooth' renders "
                             "them against the radius field at image resolution instead of on "
                             "the 32 x 32 sample mosaic, whose cells are wider than a bin"),
              "leave_one_model_out_inside_head": lomo, "cases": []}
    handle = None

    for block_index, (machine, group, offset, frame_index) in enumerate(cases):
        row = int(frame_rows[frame_index])
        ellipse = ellipses[str(row)] if str(row) in ellipses else ellipses[row]
        picture = np.asarray(
            Image.open(config.paths.local_frame(cohort_paths[row])).convert("L"),
            dtype=np.float32)
        height, width = picture.shape
        spot = position_of_row[row]
        assigned = bins_all[spot].reshape(side, side)
        blank = (assigned < 0) | text_all[spot].reshape(side, side)
        # The radius field and the showable region are per FRAME, so they are built once here and
        # reused by this frame's four panels, which differ only in the ten numbers they paint.
        field = showable = None
        if args.paint == "smooth":
            field = radial.radius_field(ellipse, width, height)
            showable = (warp_to_native(np.asarray(cones[row]), (width, height)).astype(bool)
                        & ~warp_to_native(np.asarray(texts[row]), (width, height)).astype(bool))

        inner = outer[block_index].subgridspec(
            1, len(panels) + 2, wspace=0.40,
            width_ratios=[1.7] + [1] * len(panels) + [0.07])

        frame_axes = figure.add_subplot(inner[0, 0])
        frame_axes.imshow(picture, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
        for scale in RING_DRAW:
            points = radial.ellipse_points(ellipse, float(scale))
            closed = np.vstack([points, points[:1]])
            skull = scale == 1.0
            frame_axes.plot(closed[:, 0], closed[:, 1],
                            color=SKULL_COLOUR if skull else "white",
                            linewidth=SKULL_WIDTH if skull else OTHER_RING_WIDTH,
                            linestyle="-" if skull else (0, (1, 2)),
                            alpha=1.0 if skull else OTHER_RING_ALPHA)
            if block_index == 0 and scale in LABELLED_RINGS and scale != 2.0:
                top = points[np.argmin(points[:, 1])]
                frame_axes.text(top[0], top[1] - 6, "%g" % scale, color="white", fontsize=6,
                                ha="center", va="bottom")
        frame_axes.set_xlim(0, width)
        frame_axes.set_ylim(height, 0)
        frame_axes.set_xticks([])
        frame_axes.set_yticks([])
        label = "%s %d" % (group, offset + 1) if per_group > 1 else group
        # No em dash: cmr10 has no U+2014 and matplotlib only warns, leaving a blank box.
        # Same family of trap as ">" rendering as an inverted question mark in OT1.
        frame_axes.set_title("%s, %s\n%s, %s   (d = %.2f)"
                             % (machine, subplane[frame_index], label,
                                "row %d" % row, difficulty[frame_index]),
                             fontsize=7, linespacing=1.3)

        record["cases"].append(
            {"machine": machine, "group": group, "row": row,
             "subplane": str(subplane[frame_index]),
             "ranked_by": ranked,
             "difficulty": float(difficulty[frame_index]),
             "difficulty_raw_probability": float(difficulty_raw[frame_index]),
             "share_right_inside_head": float(inside_share[frame_index])})

        for position, (target, arm) in enumerate(panels):
            cell = figure.add_subplot(inner[0, position + 1])
            values = shares[(arm, target)][:, frame_index]
            if args.paint == "smooth":
                painted = np.where(showable, radial.paint_field(field, values), np.nan)
            else:
                painted = np.where(blank, np.nan, values[np.clip(assigned, 0, None)])
            cell.imshow(picture, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
            handle = cell.imshow(painted, cmap=value_cmap, alpha=ALPHA, vmin=0.0, vmax=1.0,
                                 extent=(0, width, height, 0), interpolation="nearest")
            for scale in RING_DRAW:
                points = radial.ellipse_points(ellipse, float(scale))
                closed = np.vstack([points, points[:1]])
                skull = scale == 1.0
                cell.plot(closed[:, 0], closed[:, 1],
                          color=SKULL_COLOUR if skull else "white",
                          linewidth=SKULL_WIDTH if skull else OTHER_RING_WIDTH,
                          linestyle="-" if skull else (0, (1, 2)),
                          alpha=0.95 if skull else OTHER_RING_ALPHA)
            cell.set_xlim(0, width)
            cell.set_ylim(height, 0)
            cell.set_xticks([])
            cell.set_yticks([])
            if block_index == 0:
                cell.set_title("%s\n%s" % ("sub-plane" if target == "subplane" else "scanner",
                                           arm), fontsize=6.5, linespacing=1.2)
        if handle is not None:
            match_bar_to_panels(figure, handle,
                                figure.add_subplot(inner[0, len(panels) + 1]),
                                ALPHA, backdrop)

    # Rules between the scanner blocks, from the outer gridspec rather than from the axes: a
    # colour bar's tick labels sit below its box, so measuring axes put the rule through them.
    figure.canvas.draw()
    spans = [outer[index].get_position(figure) for index in range(len(cases))]
    for upper, lower in zip(spans[:-1], spans[1:]):
        # A quarter of the way down the gap, not halfway. An axes title overflows UPWARD out of
        # its gridspec cell, so the midpoint of the gap is exactly where the next block's title
        # sits, and the rule was drawn through it.
        gap = upper.y0 - lower.y1
        height = upper.y0 - 0.25 * gap
        figure.add_artist(plt.Line2D([0.030, 0.975], [height, height], color="0.80",
                                     linewidth=0.5, transform=figure.transFigure))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".pdf"))
    figure.savefig(out.with_suffix(".png"), dpi=240)
    shown = "sub-plane" if ranked == "subplane" else "scanner"
    record["caption"] = (
        "Share of the {n_trained} clean encoders whose out-of-fold prediction was correct, per "
        "radius ring, for the frame shown. Unlike the decodability figure, nothing here is "
        "averaged over other frames: each panel is a statement about the frame under it. One "
        "block per difficulty case, {per_group} per group per scanner, each with its own raw "
        "frame named by machine and sub-plane. Cases are ranked by d, the mean probability the "
        "probes put on the true {ranked} over the rings inside the head (r < 1), chance "
        "corrected as (p - 1/3)/(1 - 1/3) so it is on the same scale as the rest of the pack; "
        "d = 0 is chance, not failure. Split means the "
        "share of encoders that are right sits nearest one half. Untrained twins ({n_twins}) on "
        "the same frames, because a frame every encoder fails may simply be degraded, and the "
        "twins separate those readings. Blue ring is the fitted skull at r = 1; faint dotted "
        "rings mark EVERY bin edge, r = 0.25 to 2.5 in steps of 0.25, so each boundary a reader "
        "sees in the colour has a mark on it; 0.5, 1.5 and 2 are labelled. Blank cells carry no measurement: outside the imaging cone, beyond "
        "r = 2.5, or under the burnt-in text mask, and the greyscale frame shows through them. "
        "The colour scale starts above black so a measured zero is a visible purple and cannot "
        "be mistaken for one of those blanks."
    ).format(n_trained=len(trained), n_twins=len(twins), per_group=per_group, ranked=shown)
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("wrote %s.pdf/.png/.json" % out, flush=True)
    print("trained %d, twins %d" % (len(trained), len(twins)), flush=True)
    for entry in record["cases"]:
        print("  %-12s %-11s %-18s row %5d  d=%.3f  share=%.2f"
              % (entry["machine"], entry["group"], entry["subplane"], entry["row"],
                 entry["difficulty"], entry["share_right_inside_head"]), flush=True)


if __name__ == "__main__":
    main()
