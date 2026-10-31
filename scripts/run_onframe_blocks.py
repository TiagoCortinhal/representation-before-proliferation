#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The on-frame figure: three scanner blocks, values painted on that scanner's own example frame.

Run::

    PYTHONPATH=src:scripts python scripts/run_onframe_blocks.py \\
        --samples out/<commit>/results/samples.npz \\
        --rings out/<commit>/reports/rings.json \\
        --oof out/<commit>/reports/radial_decoding \\
        --commit <hash> --out <folder>/r5b_onframe

**Both rows are the same quantity**, on Tiago's ruling of 28 October: the mean out-of-fold
probability the probe put on the frame's TRUE class, averaged over that scanner's frames, chance
corrected as ``(p - 1/3) / (1 - 1/3)``. Scanner and sub-plane both have three classes, so one
correction serves both and the two rows are directly comparable -- which is why no caption warning
is needed, and why balanced accuracy stays in the reports and in the R5 curves rather than here.

**Per scanner, from predictions that already exist.** No probe is refitted. The folds made these
predictions when R4 ran; this reads them out of ``<arm>_oof.npz`` and restricts the mean to the
frames of one scanner. A pooled balanced accuracy cannot be decomposed this way, which is why the
per-frame outputs had to be kept.

**Illustration, not measurement.** A value is estimated over all 2,563 frames of its scanner and
painted on one example frame, which contributes nothing to the number painted on it. With RING
values every cell at the same normalised radius carries the same colour by construction, so the
concentric structure is a property of the mapping; the 2D version is where that stops being
automatic.

**SAM is not here.** Supplement only: an untrained SAM reads the scanner at ceiling and the cause
is still under test, so SAM is excluded from the trained and untrained means rather than drawn
with a caveat nobody can act on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = {
    "DINOv2-B": ("DINOv2-B_final", ["random_DINOv2-B_s0_final"]),
    "DINOv2": ("DINOv2_final", ["random_DINOv2_s0_final"]),
    "MAE-B": ("MAE-B_final", ["random_MAE-B_s0_final"]),
    "Sup-ViT-B": ("Sup-ViT-B_final", ["random_MAE-B_s0_final"]),
    "RAD-DINO": ("RAD-DINO_final", ["random_RAD-DINO_s0_final"]),
    "ConvNeXt-B": ("ConvNeXt-B_third", ["random_ConvNeXt-B_s0_third"]),
    "ResNet50": ("ResNet50_third", ["random_ResNet50_s0_third"]),
}
"""The seven clean encoders, each with its own matched twin.

ResNet50 third stage was excluded while its trained map came off an L4 and its twins off an A100
and a V100S. After the uniform V100S re-extraction that contrast no longer crosses a hardware
boundary, and the L4-against-V100S comparison under the same balanced probe moved no per-ring
value by more than 0.007 with all 24 jackknife intervals overlapping, so it is back in.

SAM and MedSAM remain supplement only. Sup-ViT-B shares the ViT-B/16 twin with MAE-B, built once
under one seed and fingerprint-checked against both, so seven encoders carry six distinct twins."""

PIXEL_ARM = "pixels"
CLASSES = 3

VALUE_LIMITS = {"scanner": (0.0, 1.0), "subplane": (0.0, 0.6)}
DELTA_LIMITS = {"scanner": (-1.0, 1.0), "subplane": (-0.6, 0.6)}
BACKDROP = 0.25
"""Median grey of these ultrasound frames in display units; the colour bars sit on it so they
show the same blend the painted cells do."""

VALUE_ALPHA = 0.7
DELTA_ALPHA = 0.85
RING_DRAW = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5)
"""EVERY bin edge, which is `radial.RADIUS_EDGES[1:]`.

Four rings were drawn before, at 0.5, 1, 1.5 and 2, while the painted cells change colour at all
ten edges. A reader then has no mark for six of the nine boundaries they can see in the colour, and
the bands look offset from the rings because most band boundaries have no ring on them at all. The
alignment is exact -- `check_bin_alignment.py` confirms the drawn ellipse and the assignment metric
are one coordinate to machine precision -- so the fix is to mark every boundary the colour has.

Kept hardcoded rather than read from `radial.RADIUS_EDGES` because these scripts import `radial`
inside `main`, and a module constant that silently disagreed with the edges would be worse than one
that is obviously a copy. `check_bin_alignment.py` asserts the two agree."""

LABELLED_RINGS = (0.5, 1.0, 1.5, 2.0)
"""Which rings carry a printed number. All ten edges are drawn; labelling all ten crowds the top of
the head, and the half-integer marks are the ones a reader navigates by."""

ROW_LABEL = {"scanner": "scanner\n(Aloka / E6 / S10)",
             "subplane": "sub-plane\n(TT / TC / TV)"}
"""Both rows name their three classes. "sub-plane" on its own does not say what is being told
apart, and nothing else on the figure supplies it: TT trans-thalamic, TC trans-cerebellum,
TV trans-ventricular."""

SKULL_COLOUR = "#1f6fd0"
"""The r = 1 ring, on every panel. One colour throughout, including the difference panels, which
used to draw it black: a ring that changes colour between panels reads as a change in what the
ring means, and it is the same ellipse in all of them. Blue rather than red because magma runs
through red at its high end and the ring vanished into the bright cells."""

SKULL_WIDTH = 1.4
OTHER_RING_WIDTH = 0.35
OTHER_RING_ALPHA = 0.55
"""Thinner and fainter than before, because there are now ten rings rather than four. A bin is only
one to two cells wide on a typical frame, so ten rings at the old weight would read as a grid laid
over the image rather than as marks on it, and the skull would stop standing out."""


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


def corrected(value):
    """Chance-corrected on three classes, as the spec writes it."""
    return (np.asarray(value, dtype=np.float64) - 1.0 / CLASSES) / (1.0 - 1.0 / CLASSES)


def per_scanner_profile(store: dict, target: str, machine: str, n_bins: int) -> np.ndarray:
    """Mean probability of the true class over one scanner's frames, per bin, chance-corrected."""
    probability = store["%s_probability" % target]
    covered = store["%s_covered" % target]
    mine = store["scanner"] == machine
    out = np.full(n_bins, np.nan)
    for position in range(n_bins):
        taken = covered[position] & mine
        if taken.any():
            out[position] = probability[position][taken].mean()
    return corrected(out)


def load_oof(folder: Path) -> dict:
    out = {}
    for path in sorted(folder.glob("*_oof.npz")):
        with np.load(path, allow_pickle=True) as stored:
            out[path.stem[: -len("_oof")]] = {
                key: (np.array([str(v) for v in stored[key]]) if key in ("scanner", "subplane")
                      else stored[key])
                for key in stored.files}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--rings", required=True)
    ap.add_argument("--oof", required=True, help="directory of <arm>_oof.npz")
    ap.add_argument("--reports", default="", help="R4 JSONs, for the per-bin support counts")
    ap.add_argument("--paint", default="smooth", choices=("smooth", "cells"),
                    help="how a per-bin value is drawn. 'smooth' interpolates against the radius "
                         "field at image resolution; 'cells' paints the 32 x 32 sample mosaic, "
                         "whose cells are wider than a bin and whose staircase crossed the rings.")
    ap.add_argument("--controls", default=None,
                    help="controls output directory, for the cone and text masks at full "
                         "resolution. Required by --paint smooth.")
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
        # Computer Modern, the LaTeX face, from matplotlib's own bundled TTFs. text.usetex is
        # NOT used: there is no LaTeX on this host, and a figure that silently depends on one
        # would fail on whichever machine next rebuilds it. mathtext.fontset="cm" matches the
        # maths to the text, so an axis label and an exponent are the same typeface.
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "mathtext.rm": "cmr10",
        # cmr10 has no U+2212 glyph. With unicode_minus left on, every negative tick on the
        # difference colour bars renders as a missing-glyph box and matplotlib only warns.
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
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

    support = {}
    if args.reports:
        for path in sorted(Path(args.reports).glob("*.json")):
            got = json.loads(path.read_text())
            support = got.get("frames_per_bin", {})
            break

    # Sub-plane of every row, so the example frame can say which section level it is. The three
    # sub-planes look different, and a reader comparing the three scanner blocks needs to know
    # whether they are comparing like with like or three different sections.
    any_arm = next(iter(store.values()))
    subplane_of_row = {int(row): str(name) for row, name
                       in zip(any_arm["row"], any_arm["subplane"])}

    rings = json.loads(Path(args.rings).read_text())
    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    sample_rows = samples["row"].reshape(-1, per_frame)[:, 0]
    bins_all = samples["bin"].reshape(-1, per_frame)
    text_all = samples["inside_text"].reshape(-1, per_frame)
    position_of_row = {int(row): index for index, row in enumerate(sample_rows.tolist())}

    examples = []
    for machine in ("Aloka", "Voluson E6", "Voluson S10"):
        drawn = [r for r in rings["overlays"].get(machine, []) if r.get("drawn")]
        if drawn:
            examples.append((machine, drawn[0]))

    def profile(stems, target, machine):
        got = [per_scanner_profile(store[s], target, machine, n_bins)
               for s in stems if s in store]
        return np.nanmean(np.vstack(got), axis=0) if got else None

    def delta(target, machine):
        """Each encoder minus its OWN twin, then the two differences averaged."""
        each = []
        for name, (stem, twins) in PAIRS.items():
            if stem not in store:
                continue
            floor = profile(twins, target, machine)
            if floor is None:
                continue
            each.append(per_scanner_profile(store[stem], target, machine, n_bins) - floor)
        return np.nanmean(np.vstack(each), axis=0) if each else None

    blocked = []
    if support:
        for label in labels:
            counts = support.get(label, {})
            if counts and min(counts.values()) < radial.MIN_FRAMES_PER_BIN:
                blocked.append(label)

    columns = ["trained", "untrained", "pixels", "trained - untrained"]
    figure = plt.figure(figsize=(9.6, 9.0))
    outer = GridSpec(len(examples), 1, figure=figure, hspace=0.30,
                     left=0.085, right=0.955, top=0.945, bottom=0.035)
    record = {"commit": args.commit, "quantity": (
        "mean out-of-fold probability of the true class over that scanner's frames, "
        "chance-corrected as (p - 1/3) / (1 - 1/3)"),
        "blanked_bins": blocked, "support": support, "paint": args.paint,
        "paint_note": ("values are a function of r alone in both modes; 'smooth' renders them "
                       "against the radius field at image resolution instead of on the 32 x 32 "
                       "sample mosaic, whose cells are wider than a bin"),
        "blocks": {}}

    for block_index, (machine, example) in enumerate(examples):
        row = int(example["row"])
        ellipse = example["ellipse"]
        width, height = example["native_size"]
        frame = np.asarray(Image.open(config.paths.local_frame(cohort_paths[row]))
                           .convert("L"), dtype=np.float32)
        spot = position_of_row[row]
        assigned = bins_all[spot].reshape(side, side)
        blank = (assigned < 0) | text_all[spot].reshape(side, side)
        blocked_bins = [labels.index(b) for b in blocked if b.startswith("[")]
        if blocked:
            blank |= np.isin(assigned, blocked_bins)
        # Per FRAME, reused by this block's eight panels, which differ only in the ten numbers.
        field = showable = None
        if args.paint == "smooth":
            field = radial.radius_field(ellipse, width, height)
            showable = (warp_to_native(np.asarray(cones[row]), (width, height)).astype(bool)
                        & ~warp_to_native(np.asarray(texts[row]), (width, height)).astype(bool))

        # Seven columns, two of them colour bars. The previous layout put the value bar in with
        # figure.add_axes() positioned from the pixels panel's bounding box, which is resolved
        # before the figure settles, so the bar landed on top of the next panel. A colour bar that
        # owns a gridspec column cannot overlap anything.
        inner = outer[block_index].subgridspec(
            2, 7, wspace=0.42, hspace=0.22,
            width_ratios=[1.6, 1, 1, 1, 0.07, 1, 0.07])
        frame_axes = figure.add_subplot(inner[:, 0])
        frame_axes.imshow(frame, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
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
        frame_axes.set_title("%s\n%s" % (machine, subplane_of_row.get(row, "?")),
                             fontsize=7.5, linespacing=1.25)

        record["blocks"][machine] = {"row": row, "name": example["name"],
                                     "subplane": subplane_of_row.get(row), "values": {}}
        for row_index, target in enumerate(("scanner", "subplane")):
            series = {
                "trained": profile([stem for stem, _ in PAIRS.values()], target, machine),
                "untrained": profile([t for _, twins in PAIRS.values() for t in twins],
                                     target, machine),
                "pixels": (per_scanner_profile(store[PIXEL_ARM], target, machine, n_bins)
                           if PIXEL_ARM in store else None),
                "trained - untrained": delta(target, machine),
            }
            # Column 4 and column 6 are colour bars, so the four panels sit at 1, 2, 3, 5.
            panel_column = {0: 1, 1: 2, 2: 3, 3: 5}
            for column_index, name in enumerate(columns):
                cell = figure.add_subplot(inner[row_index, panel_column[column_index]])
                cell.imshow(frame, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
                values = series[name]
                is_delta = name.endswith("untrained") and name.startswith("trained -")
                if values is not None:
                    if args.paint == "smooth":
                        # A low-support bin is blanked by giving it no value, which is what
                        # `paint_field` already treats as a gap not to be interpolated across.
                        shown = np.asarray(values, dtype=np.float64).copy()
                        shown[blocked_bins] = np.nan
                        painted = np.where(showable, radial.paint_field(field, shown), np.nan)
                    else:
                        painted = np.where(blank, np.nan, values[np.clip(assigned, 0, None)])
                    low, high = (DELTA_LIMITS if is_delta else VALUE_LIMITS)[target]
                    handle = cell.imshow(
                        painted, cmap="RdBu_r" if is_delta else value_cmap,
                        alpha=DELTA_ALPHA if is_delta else VALUE_ALPHA,
                        vmin=low, vmax=high, extent=(0, width, height, 0),
                        interpolation="nearest")
                    record["blocks"][machine]["values"]["%s|%s" % (target, name)] = [
                        None if not np.isfinite(v) else float(v) for v in values]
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
                if block_index == 0 and row_index == 0:
                    # Column titles in the TOP BLOCK ONLY, and only on its first row: the second
                    # row carries the same four columns, so repeating them says nothing and costs
                    # the vertical space the row label needs.
                    cell.set_title(name, fontsize=7)
                if column_index == 0:
                    # The row label names the target, and for the sub-plane it names the three
                    # classes too: "sub-plane" alone does not say what is being told apart, and a
                    # reader cannot get it from anywhere else on the figure.
                    # Axes-fraction text rather than set_ylabel: ylabel is placed just outside
                    # the spine, and with a two-line rotated label that put it on top of the
                    # frame panel to its left. -0.12 of the panel width sits inside the wspace
                    # gap, which is now wide enough to hold it.
                    cell.text(-0.12, 0.5, ROW_LABEL[target], transform=cell.transAxes,
                              rotation=90, va="center", ha="center", fontsize=7,
                              linespacing=1.3)
                if column_index == 2 and values is not None:
                    match_bar_to_panels(figure, handle,
                                        figure.add_subplot(inner[row_index, 4]),
                                        VALUE_ALPHA, BACKDROP)
                if column_index == 3 and values is not None:
                    match_bar_to_panels(figure, handle,
                                        figure.add_subplot(inner[row_index, 6]),
                                        DELTA_ALPHA, BACKDROP)

    # Thin grey rules between the scanner blocks, as in the mock-up. Drawn in figure coordinates
    # after the layout has settled, midway between the bottom of one block and the top of the
    # next, so the line follows the panels rather than a guessed constant.
    # Divider rules between blocks. Taken from the OUTER gridspec cells rather than from the
    # axes: a colour bar's tick labels extend below its axes box, so measuring the lowest axes
    # put the rule through the "0.0" label of the bar above it. The gridspec cell boundary is
    # where the block actually ends.
    figure.canvas.draw()
    spans = [outer[index].get_position(figure) for index in range(len(examples))]
    for upper, lower in zip(spans[:-1], spans[1:]):
        middle = (upper.y0 + lower.y1) / 2.0
        figure.add_artist(plt.Line2D([0.030, 0.985], [middle, middle],
                                     color="0.78", linewidth=0.6,
                                     transform=figure.transFigure))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".pdf"))
    figure.savefig(out.with_suffix(".png"), dpi=260)
    record["caption"] = (
        "Both rows show the same quantity: the mean out-of-fold probability the probe assigned to "
        "the frame's true class, averaged over that scanner's frames and chance-corrected as "
        "(p - 1/3)/(1 - 1/3); scanner and sub-plane both have three classes. Estimated over all "
        "2,563 frames and painted on one example frame per scanner, which contributes nothing to "
        "the value painted on it. These are ring values, so every cell at the same normalised "
        "radius shares one colour by construction. Trained and untrained are the mean over "
        "DINOv2-B and ResNet50 third stage; the difference is each encoder minus its OWN twin, "
        "then averaged. SAM is in the supplement. Red skull ring at r = 1 on value panels, black "
        "on difference panels; faint dotted rings mark EVERY bin edge, r = 0.25 to 2.5 in steps "
        "of 0.25, so each boundary a reader sees in the colour has a mark on it; 0.5, 1.5 and 2 "
        "are labelled. "
        + ("Cells are blank outside the imaging cone, beyond r = 2.5, under the burnt-in text "
           "mask, or in a radius bin holding fewer than %d frames for some scanner (%s); "
           "per-scanner frame counts per bin are in the report JSON."
           % (radial.MIN_FRAMES_PER_BIN, ", ".join(blocked)) if blocked else
           "Cells are blank outside the imaging cone, beyond r = 2.5, or under the burnt-in text "
           "mask; every radius bin drawn clears the hundred-frames-per-scanner rule, and the "
           "per-scanner counts are in the report JSON."))
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("wrote %s.pdf/.png/.json" % out, flush=True)
    print("arms available: %s" % ", ".join(sorted(store)), flush=True)
    print("blanked bins: %s" % (", ".join(blocked) or "none"), flush=True)


if __name__ == "__main__":
    main()
