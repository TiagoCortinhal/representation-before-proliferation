#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R5b step a: R4's ring values painted onto the sample cells of one real frame per scanner.

Run::

    PYTHONPATH=src:scripts python scripts/run_radial_onframe.py \\
        --samples out/<commit>/results/samples.npz \\
        --rings out/<commit>/reports/rings.json \\
        --reports out/<commit>/reports/radial_decoding \\
        --commit <hash> --out <folder>/r5b_onframe_rings

**Illustration, not measurement.** Every value drawn here was estimated over all 2,563 frames.
The frame underneath is one example per scanner and contributes nothing to the number painted on
it. With RING values -- which is what this step has -- every cell at the same normalised radius
carries the same colour by construction, so the maps are concentric by definition and the only
spatial information in them is the shape of the head. Step b replaces the ring values with 2D
head-coordinate bins and the concentric structure stops being automatic; that is the point of
doing step b at all.

**Nothing is read off a plot.** The values come from the R4 report JSONs, keyed by the bin labels
``radial.bin_labels()`` produces, and the per-cell bin assignment comes from the same
``samples.npz`` R4 consumed. The example frames and their fitted ellipses come from the R2 rings
report, so the geometry drawn is the geometry that was checked against the skull by eye.

**SAM is drawn, and stamped.** An untrained SAM reads the scanner at 0.970 to 0.999 at every
radius, above the trained SAM, so the trained number says nothing about what training encoded.
That observation is settled; the CAUSE is not, and the stamp says so rather than naming a
mechanism. Two have been tested and both failed: cell selection cannot separate Voluson E6 from
S10, which share a 45 x 64 content grid, and edge propagation predicts a within-E6 frame-size
signal that is not there (0.056 to 0.173 inside the head, no better than a padding-free untrained
DINOv2-B). SAM is excluded from the trained-encoder and twin MEANS in both targets, so a mean
column is not one third of an arm nobody can yet interpret.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CLEAN_PAIRS = {
    "DINOv2-B": ("DINOv2-B_final", ["random_DINOv2-B_s0_final"]),
    "ResNet50 (3rd)": ("ResNet50_third",
                       ["random_ResNet50_s0_third", "random_ResNet50_s1_third"]),
}
"""Encoders whose arms are interpretable today, and their own matched twins."""

FLAGGED = {"SAM": ("SAM_neck", ["random_SAM_s0_neck", "random_SAM_s1_neck"])}
FLAG_TEXT = "untrained SAM at ceiling,\ncause under test"

PIXEL_ARM = "pixels"
SCANNER_LIMITS = (0.0, 1.0)
SUBPLANE_LIMITS = (0.0, 0.5)
DELTA_LIMIT = 0.8
RING_DRAW = (0.5, 1.0, 1.5, 2.0)
ALPHA = 0.6


def bin_values(report: dict, target: str, labels: list) -> np.ndarray:
    """Point estimate per bin label, nan where the bin was not measured."""
    out = np.full(len(labels), np.nan)
    for position, label in enumerate(labels):
        got = report["per_bin"].get(label, {})
        if got.get("measured"):
            out[position] = float(got[target]["point"])
    return out


def mean_values(reports: dict, stems: list, target: str, labels: list):
    present = [stem for stem in stems if stem in reports]
    if not present:
        return None
    return np.nanmean(np.vstack([bin_values(reports[stem], target, labels)
                                 for stem in present]), axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--rings", required=True)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7,
                                "axes.titlesize": 7, "axes.labelsize": 7})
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

    rings = json.loads(Path(args.rings).read_text())
    reports = {path.stem: json.loads(path.read_text())
               for path in sorted(Path(args.reports).glob("*.json"))}
    if not reports:
        raise SystemExit("no R4 reports in %s" % args.reports)
    labels = radial.bin_labels()

    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    sample_rows = samples["row"].reshape(-1, per_frame)[:, 0]
    bins_all = samples["bin"].reshape(-1, per_frame)
    text_all = samples["inside_text"].reshape(-1, per_frame)
    position_of_row = {int(row): index for index, row in enumerate(sample_rows.tolist())}

    # One example frame per scanner: the first DRAWN overlay of each, which run_radial_rings
    # picked deterministically by an even stride, so this is reproducible and points at a file a
    # reviewer has already looked at.
    examples = []
    for machine in sorted(rings["overlays"]):
        drawn = [record for record in rings["overlays"][machine] if record.get("drawn")]
        if drawn:
            examples.append((machine, drawn[0]))
    if not examples:
        raise SystemExit("no drawn overlays in %s" % args.rings)

    # Columns: the frame, then value panels. Each entry is (title, target, kind, payload).
    columns = [("example frame\n+ rings", None, "frame", None)]
    for target, shown in (("scanner", "scanner"), ("subplane", "sub-plane")):
        columns.append(("%s\ntrained encoders" % shown, target, "value",
                        ("mean_encoders", target)))
        columns.append(("%s\nuntrained twins" % shown, target, "value", ("mean_twins", target)))
        columns.append(("%s\nraw pixels" % shown, target, "value", ("pixels", target)))
    for target, shown in (("scanner", "scanner"), ("subplane", "sub-plane")):
        for name in CLEAN_PAIRS:
            columns.append(("%s\n%s - own twin" % (shown, name), target, "delta", (name, target)))
    for target, shown in (("scanner", "scanner"), ("subplane", "sub-plane")):
        columns.append(("%s\nSAM" % shown, target, "flagged", ("SAM", target)))

    def series_for(payload, target):
        kind = payload[0]
        if kind == "mean_encoders":
            return mean_values(reports, [stem for stem, _ in CLEAN_PAIRS.values()], target,
                               labels)
        if kind == "mean_twins":
            twins = [stem for _, stems in CLEAN_PAIRS.values() for stem in stems]
            return mean_values(reports, twins, target, labels)
        if kind == "pixels":
            return bin_values(reports[PIXEL_ARM], target, labels) if PIXEL_ARM in reports else None
        if kind == "SAM":
            stem, _ = FLAGGED["SAM"]
            return bin_values(reports[stem], target, labels) if stem in reports else None
        stem, twins = CLEAN_PAIRS[kind]
        if stem not in reports:
            return None
        floor = mean_values(reports, twins, target, labels)
        return None if floor is None else bin_values(reports[stem], target, labels) - floor

    figure, grid = plt.subplots(len(examples), len(columns),
                                figsize=(1.28 * len(columns), 1.42 * len(examples) + 1.1))
    if len(examples) == 1:
        grid = grid[None, :]
    record = {"commit": args.commit, "examples": [], "columns": [c[0] for c in columns],
              "values": {}}

    scanner_image = subplane_image = delta_image = None

    for row_index, (machine, example) in enumerate(examples):
        row = int(example["row"])
        ellipse = example["ellipse"]
        width, height = example["native_size"]
        frame = np.asarray(Image.open(config.paths.local_frame(cohort_paths[row]))
                           .convert("L"), dtype=np.float32)
        position = position_of_row[row]
        assigned = bins_all[position].reshape(side, side)
        text = text_all[position].reshape(side, side)
        # -1 outside the cone, -2 inside the cone but past r = 2.5: both blank, per the spec.
        # Text cells are blanked too, because every arm excluded them, so painting a value there
        # would show a number that no probe in this figure ever saw.
        blank = (assigned < 0) | text
        record["examples"].append({"scanner": machine, "row": row, "name": example["name"],
                                   "native_size": [width, height],
                                   "blank_cells": int(blank.sum()), "n_cells": int(blank.size)})

        for column_index, (title, target, kind, payload) in enumerate(columns):
            cell = grid[row_index, column_index]
            cell.imshow(frame, cmap="gray", extent=(0, width, height, 0), vmin=0, vmax=255)
            cell.set_xlim(0, width)
            cell.set_ylim(height, 0)
            cell.set_xticks([])
            cell.set_yticks([])
            for spine in cell.spines.values():
                spine.set_linewidth(0.4)

            if kind != "frame":
                values = series_for(payload, target)
                if values is None:
                    cell.text(0.5, 0.5, "absent", transform=cell.transAxes, ha="center",
                              fontsize=6, color="white")
                else:
                    painted = np.where(blank, np.nan, values[np.clip(assigned, 0, None)])
                    if kind == "delta":
                        handle = cell.imshow(painted, cmap="RdBu_r", alpha=ALPHA,
                                             vmin=-DELTA_LIMIT, vmax=DELTA_LIMIT,
                                             extent=(0, width, height, 0), interpolation="nearest")
                        delta_image = handle
                    else:
                        limits = SCANNER_LIMITS if target == "scanner" else SUBPLANE_LIMITS
                        handle = cell.imshow(painted, cmap="magma", alpha=ALPHA,
                                             vmin=limits[0], vmax=limits[1],
                                             extent=(0, width, height, 0), interpolation="nearest")
                        if target == "scanner":
                            scanner_image = handle
                        else:
                            subplane_image = handle
                    key = "%s|%s" % (title.replace("\n", " "), machine)
                    record["values"][key] = [None if not np.isfinite(v) else float(v)
                                             for v in values]
                if kind == "flagged":
                    cell.text(0.5, 0.04, FLAG_TEXT, transform=cell.transAxes, ha="center",
                              va="bottom", fontsize=4.6, color="#FFD400", linespacing=0.9)

            for scale in RING_DRAW:
                points = radial.ellipse_points(ellipse, float(scale))
                closed = np.vstack([points, points[:1]])
                if scale == 1.0:
                    cell.plot(closed[:, 0], closed[:, 1], color="red", linewidth=0.7)
                else:
                    cell.plot(closed[:, 0], closed[:, 1], color="white", linewidth=0.4,
                              linestyle=":", alpha=0.8)

            if row_index == 0:
                cell.set_title(title, fontsize=6, linespacing=1.1)
            if column_index == 0:
                cell.set_ylabel(machine, fontsize=7)

    figure.subplots_adjust(left=0.035, right=0.995, top=0.86, bottom=0.17, wspace=0.04,
                           hspace=0.04)
    for image, label, left in ((scanner_image, "scanner decodability (chance-corrected)", 0.08),
                               (subplane_image, "sub-plane decodability (chance-corrected)", 0.40),
                               (delta_image, "trained - own twin", 0.72)):
        if image is None:
            continue
        bar_axes = figure.add_axes([left, 0.07, 0.20, 0.022])
        bar = figure.colorbar(image, cax=bar_axes, orientation="horizontal")
        bar.set_label(label, fontsize=6)
        bar.ax.tick_params(labelsize=5.5)
        bar.solids.set_alpha(1.0)

    figure.suptitle(
        "R5b (step a): R4 RING values painted on one example frame per scanner. "
        "Red = skull (r = 1); dotted = r = 0.5, 1.5, 2. Blank = outside the cone, beyond "
        "r = 2.5, or under the text mask.", fontsize=6.5, y=0.975)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".pdf"))
    figure.savefig(out.with_suffix(".png"), dpi=220)
    record["caption"] = (
        "Decodability is estimated over all 2,563 frames and painted on an example frame for "
        "illustration; the frame shown contributes nothing to the value painted on it. These are "
        "RING values, so every cell at the same normalised radius shares one colour and the "
        "concentric structure is a property of the mapping, not a finding; the 2D-binned version "
        "replaces it. Example frames and ellipses are the R2 overlays, chosen by an even stride "
        "through each scanner's rows. Blank cells are outside the imaging cone, beyond r = 2.5, "
        "or under the burnt-in text mask, which every arm excluded. Trained-encoder and twin "
        "means are over DINOv2-B and ResNet50 third stage only: SAM is excluded from both means "
        "and shown in its own stamped columns, because SAM's visible extent after the pad "
        "transform is a perfect scanner label on these rows (2,563 of 2,563 frames), so its "
        "scanner arm measures frame geometry rather than representation. The profile shows where "
        "a signal is expressed in the token map, not where it comes from.")
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("wrote %s.pdf/.png/.json" % out, flush=True)
    for entry in record["examples"]:
        print("  %-12s row %5d  %-34s %4d of %d cells blank"
              % (entry["scanner"], entry["row"], entry["name"], entry["blank_cells"],
                 entry["n_cells"]), flush=True)


if __name__ == "__main__":
    main()
