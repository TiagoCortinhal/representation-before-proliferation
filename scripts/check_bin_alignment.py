#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Do the painted colour bands and the drawn rings mean the same radius?

Run::

    PYTHONPATH=src:scripts python scripts/check_bin_alignment.py \\
        --samples out/<r2>/results/samples.npz \\
        --sample-report out/<r2>/reports/sample.json \\
        --oof out/task2_final/reports/radial_decoding \\
        --row 4651 --commit <hash> --out <folder>/check_bin_alignment

The on-frame figures draw two things on one frame and a reader is entitled to assume they are the
same coordinate: a smooth ellipse at r = 1 from ``radial.ellipse_points``, and a field of painted
32 x 32 cells coloured by the bin ``radial.bin_index`` put them in. Those come down two separate
code paths -- one parametrises the ellipse, the other digitises a radius computed per point -- and
nothing in the figure forces them to agree. If they disagree the figure is wrong in the way that
is hardest to catch, because it still looks like a radial profile.

Four assertions, all on ONE frame, all printed and written to JSON:

1. **Round trip.** Feed the drawn ring's own points back through ``normalised_radius``. A ring
   drawn at scale s must come back as r = s everywhere on it. This is the direct test that the
   drawing parametrisation and the assignment metric are one coordinate, and it is independent of
   any grid, any frame and any resampling.
2. **Stored radius.** Recompute the radius at the stored sample coordinates and compare against
   the ``radius`` array in ``samples.npz``. Catches a sample file written against a different
   ellipse than the report carries.
3. **Stored bins.** Re-digitise and compare against the stored ``bin``.
4. **Grid.** Compare the stored sample coordinates against ``radial.sample_grid`` rebuilt from the
   PNG's own size, which is what confirms both objects live in ORIGINAL-frame pixels rather than
   in some model's canvas.

The image has four panels: the drawn rings alone; the radius field contoured at every bin edge
with the drawn rings over it; the painted cells as the figures draw them; and the same values
painted by interpolating against r instead. Panels b is the alignment proof. Panels c and d are
the display question: c is what the figures do now, d is the alternative.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = ("DINOv2-B_final", "DINOv2_final", "MAE-B_final", "Sup-ViT-B_final",
            "RAD-DINO_final", "ConvNeXt-B_third")
SKULL_COLOUR = "#1f6fd0"
EDGE_COLOUR = "white"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--sample-report", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--annotations", default=None,
                    help="if given with --controls and --rows, panel d masks the cone and the "
                         "burnt-in text at FULL resolution instead of upsampling the 32 x 32 "
                         "flags, which is what a production smooth panel would have to do")
    ap.add_argument("--controls", default=None)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--row", type=int, default=4651)
    ap.add_argument("--target", default="subplane", choices=("subplane", "scanner"))
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "mathtext.rm": "cmr10",
        "axes.unicode_minus": False,
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7})
    import matplotlib.pyplot as plt
    from PIL import Image

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.maps import radial

    config = Config()
    config.apply_threads()
    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        cohort_paths = np.array([str(p) for p in stored["path"]])[cohort.keep]

    report = json.loads(Path(args.sample_report).read_text())
    ellipses = report["ellipse_per_row"]
    row = int(args.row)
    key = str(row) if str(row) in ellipses else row
    ellipse = ellipses[key]

    picture = np.asarray(Image.open(config.paths.local_frame(cohort_paths[row])).convert("L"),
                         dtype=np.float32)
    height, width = picture.shape

    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    rows_of_sample = samples["row"].reshape(-1, per_frame)[:, 0]
    spot = int(np.flatnonzero(rows_of_sample == row)[0])
    take = slice(spot * per_frame, (spot + 1) * per_frame)
    stored_x = samples["x"][take]
    stored_y = samples["y"][take]
    stored_radius = samples["radius"][take]
    stored_bin = samples["bin"][take]
    inside_cone = samples["inside_cone"][take]
    inside_text = samples["inside_text"][take]

    edges = radial.RADIUS_EDGES
    checks = {}

    # 1. Round trip: a ring drawn at scale s must read back as r = s on every one of its points.
    worst = 0.0
    per_scale = {}
    for scale in edges[1:]:
        points = radial.ellipse_points(ellipse, float(scale))
        back = radial.normalised_radius(ellipse, points[:, 0], points[:, 1])
        deviation = float(np.abs(back - scale).max())
        per_scale["%.2f" % scale] = deviation
        worst = max(worst, deviation)
    checks["round_trip_max_abs_deviation"] = worst
    checks["round_trip_per_scale"] = per_scale

    # 2. Stored radius against a recomputation from the report's ellipse.
    recomputed = radial.normalised_radius(ellipse, stored_x, stored_y)
    checks["stored_radius_max_abs_deviation"] = float(np.abs(recomputed - stored_radius).max())

    # 3. Stored bins against a re-digitisation.
    rebinned = radial.bin_index(stored_radius, inside_cone)
    checks["stored_bin_mismatches"] = int((rebinned != stored_bin).sum())
    checks["n_points"] = int(stored_bin.size)

    # 4. The grid is the PNG's own, in original-frame pixels.
    grid_x, grid_y = radial.sample_grid(width, height, side)
    checks["grid_max_abs_deviation_px"] = float(
        max(np.abs(grid_x - stored_x).max(), np.abs(grid_y - stored_y).max()))
    checks["png_size_wh"] = [int(width), int(height)]
    checks["sample_x_range"] = [float(stored_x.min()), float(stored_x.max())]
    checks["sample_y_range"] = [float(stored_y.min()), float(stored_y.max())]
    checks["cell_size_px"] = [float(width / side), float(height / side)]

    # How wide is a bin, in cells? This is the display question the alignment check cannot fix.
    semi = 0.5 * (ellipse["semi_major_px"] + ellipse["semi_minor_px"])
    checks["bin_width_px_mean_axis"] = float(0.25 * semi)
    checks["bin_width_in_cells_x"] = float(0.25 * semi / (width / side))
    checks["bin_width_in_cells_y"] = float(0.25 * semi / (height / side))

    ok = (checks["round_trip_max_abs_deviation"] < 1e-9
          and checks["stored_radius_max_abs_deviation"] < 1e-9
          and checks["stored_bin_mismatches"] == 0
          and checks["grid_max_abs_deviation_px"] < 1e-9)

    # The values the figures paint, for this frame: share of the clean encoders correct per bin.
    present = []
    right = np.zeros(len(radial.bin_labels()))
    counted = np.zeros_like(right)
    for stem in ENCODERS:
        path = Path(args.oof) / ("%s_oof.npz" % stem)
        if not path.exists():
            continue
        present.append(stem)
        with np.load(path, allow_pickle=True) as got:
            where = int(np.flatnonzero(got["row"] == row)[0])
            correct = got["%s_predicted" % args.target][:, where] == got[args.target][where]
            covered = got["%s_covered" % args.target][:, where]
            right += np.where(covered, correct, 0.0)
            counted += covered
    with np.errstate(invalid="ignore"):
        values = np.where(counted > 0, right / np.maximum(counted, 1), np.nan)

    assigned = stored_bin.reshape(side, side)
    blank = (assigned < 0) | inside_text.reshape(side, side)

    figure, panels = plt.subplots(2, 2, figsize=(7.2, 7.2 * height / width + 0.6),
                                  constrained_layout=True)
    panels = panels.ravel()

    def draw_rings(axes, light="white", width_light=0.4):
        for scale in edges[1:]:
            points = radial.ellipse_points(ellipse, float(scale))
            closed = np.vstack([points, points[:1]])
            skull = abs(scale - 1.0) < 1e-9
            axes.plot(closed[:, 0], closed[:, 1],
                      color=SKULL_COLOUR if skull else light,
                      linewidth=1.4 if skull else width_light,
                      linestyle="-" if skull else (0, (1, 2)), alpha=0.95)

    def frame_axes(axes):
        axes.set_xlim(0, width)
        axes.set_ylim(height, 0)
        axes.set_xticks([])
        axes.set_yticks([])

    # (a) the drawn rings alone
    panels[0].imshow(picture, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
    draw_rings(panels[0])
    frame_axes(panels[0])
    panels[0].set_title("a  rings drawn from the ellipse, every 0.25", loc="left")

    # (b) the radius field, contoured at the SAME edges, with the drawn rings over it
    ys, xs = np.mgrid[0:height, 0:width]
    field = radial.normalised_radius(ellipse, xs.ravel(), ys.ravel()).reshape(height, width)
    panels[1].imshow(field, cmap="viridis", extent=(0, width, height, 0), vmin=0, vmax=2.5)
    panels[1].contour(xs, ys, field, levels=list(edges[1:]), colors="black", linewidths=0.9)
    draw_rings(panels[1], light="red", width_light=0.9)
    frame_axes(panels[1])
    panels[1].set_title("b  radius field contoured at the bin edges (black),\n"
                        "    drawn rings over it (red, blue at r = 1)", loc="left")

    # (c) the painted cells, as the on-frame figures draw them
    painted = np.where(blank, np.nan, values[np.clip(assigned, 0, None)])
    panels[2].imshow(picture, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
    panels[2].imshow(painted, cmap="magma", alpha=0.75, vmin=0, vmax=1,
                     extent=(0, width, height, 0), interpolation="nearest")
    draw_rings(panels[2])
    frame_axes(panels[2])
    panels[2].set_title("c  painted cells, as the figures draw them\n"
                        "    (%d x %d grid, a bin is %.1f cells wide)"
                        % (side, side, checks["bin_width_in_cells_x"]), loc="left")

    # (d) the same values interpolated against r.
    #
    # This invents no spatial structure: the painted value is a function of r alone, exactly as
    # the measurement is. What it does assume is that the profile is smooth BETWEEN bin centres,
    # and that assumption has one place it can lie -- a bin with no measurement. `np.interp` would
    # bridge straight across such a gap and paint a confident value where nothing was measured, so
    # the radii belonging to an empty bin are blanked instead.
    centres = 0.5 * (edges[:-1] + edges[1:])
    per_bin = values[:len(centres)]
    usable = np.isfinite(per_bin)
    smooth = np.interp(field, centres[usable], per_bin[usable])
    empty = np.zeros_like(field, dtype=bool)
    for index, present_bin in enumerate(usable):
        if not present_bin:
            empty |= (field >= edges[index]) & (field < edges[index + 1])
    if args.annotations and args.controls and args.rows:
        from representation_analysis.experiments.frames.controls import Controls
        from representation_analysis.experiments.frames.head_masks import HeadMasks, warp_to_native
        names = np.array([Path(p).stem for p in cohort_paths])
        heads = HeadMasks(config, args.annotations)
        found, _ = heads.read({n: i for i, n in enumerate(names.tolist())},
                              heads.fetal_planes_csv())
        wanted = np.load(args.rows)
        cones, texts = Controls(config, args.controls).grids()
        cone_pixels = warp_to_native(np.asarray(cones[row]), (width, height)).astype(bool)
        text_pixels = warp_to_native(np.asarray(texts[row]), (width, height)).astype(bool)
        checks["panel_d_masks"] = "native resolution"
        del found, wanted
    else:
        # Nearest upsample of the sample flags: good enough to show the idea, and it is why the
        # cone boundary in panel d is still a staircase while the radial bands are not.
        cone_pixels = np.repeat(np.repeat(inside_cone.reshape(side, side),
                                          int(np.ceil(height / side)), axis=0),
                                int(np.ceil(width / side)), axis=1)[:height, :width]
        text_pixels = np.repeat(np.repeat(inside_text.reshape(side, side),
                                          int(np.ceil(height / side)), axis=0),
                                int(np.ceil(width / side)), axis=1)[:height, :width]
        checks["panel_d_masks"] = "upsampled from the 32 x 32 sample flags"
    smooth = np.where(cone_pixels & ~text_pixels & (field < edges[-1]) & ~empty, smooth, np.nan)
    panels[3].imshow(picture, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
    panels[3].imshow(smooth, cmap="magma", alpha=0.75, vmin=0, vmax=1,
                     extent=(0, width, height, 0), interpolation="nearest")
    draw_rings(panels[3])
    frame_axes(panels[3])
    panels[3].set_title("d  the same values interpolated against r", loc="left")

    # No underscore in the rendered title: cmr10's OT1 encoding has no U+005F and matplotlib drew
    # "CHECK_OK" as "CHECK'OK", the same silent substitution that turned ">" into an inverted
    # question mark. The JSON keeps the machine-readable spelling.
    figure.suptitle("Bin alignment check, row %d  (%s)   %s"
                    % (row, args.target, "CHECK OK" if ok else "CHECK FAILED"), fontsize=9)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".png"), dpi=200)
    figure.savefig(out.with_suffix(".pdf"))

    record = {"commit": args.commit, "row": row, "target": args.target,
              "encoders": present, "checks": checks, "status": "CHECK_OK" if ok else "CHECK_FAILED",
              "values_per_bin": {label: (None if not np.isfinite(v) else float(v))
                                 for label, v in zip(radial.bin_labels(), values)}}
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))

    for name in ("round_trip_max_abs_deviation", "stored_radius_max_abs_deviation",
                 "stored_bin_mismatches", "grid_max_abs_deviation_px"):
        print("  %-38s %s" % (name, checks[name]), flush=True)
    print("  %-38s %s" % ("png_size_wh", checks["png_size_wh"]), flush=True)
    print("  %-38s %.1f x %.1f" % ("cell_size_px", *checks["cell_size_px"]), flush=True)
    print("  %-38s %.1f px = %.2f cells across x"
          % ("bin width (mean axis)", checks["bin_width_px_mean_axis"],
             checks["bin_width_in_cells_x"]), flush=True)
    print("%s  wrote %s.png/.pdf/.json" % (record["status"], out), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
