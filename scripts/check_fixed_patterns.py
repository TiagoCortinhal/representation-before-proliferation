#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Do the other scanners carry fixed patterns too, as Voluson E6 carries its five bands? CPU.

`check_e6_bands.py` settled one frame and then counted how many E6 frames shared its signature:
1,857 of 1,858. That is a per-frame question asked of a scanner. This asks the scanner-level
question directly -- is there a pattern at a FIXED POSITION that most of this scanner's frames
carry -- for all three scanners and in both axes.

**Columns and rows.** A vertical band is a column run; the E6 finding was vertical because that
is what was visible in one panel. A horizontal artefact is just as possible and would be invisible
to a column profile, so both profiles are computed and reported the same way.

**Prevalence is computed WITHIN A FRAME SIZE, never across sizes.** This is the trap the script
exists to avoid. A fixed overlay is burned in by the machine at a fixed pixel offset, so column
131 means the same thing in two frames only when the two frames have the same width. Pooling a
1080-wide and an 800-wide frame and averaging their column-131 membership produces a prevalence
for a column that is not the same column, and the answer would look like a weaker version of a
real pattern rather than a mistake. So frames are grouped by exact (height, width), prevalence is
computed per group, and every group holding at least ``--min-share`` of the scanner is reported
with its own geometry. The size distribution is reported too, because "the pattern is in 60% of
this scanner" and "this scanner has two sensor geometries" are different findings and the second
one explains the first.

**The cone margin is not a finding, and it dominates a naive profile.** The imaged sector is a
cone, so the columns at the left and right of every frame are mostly outside it and therefore
mostly black. A brightness profile over the whole column height registers that as a deep, almost
perfectly recurring dark band -- the first smoke run reported a 250 px band at 85% prevalence and
depth 0.43 on Voluson S10, which is the sector edge and nothing else. Reporting it as a "fixed
pattern" would be true and useless, and it would bury any real burned-in artefact in the same
list. So the profile is taken over CONE PIXELS ONLY, and columns whose cone coverage falls below
``--min-cone`` are excluded from detection outright. The unrestricted profile is still computed
and reported beside it, because the difference between the two is itself the evidence that a
given band is or is not just the sector.

**A band is a column, not an object.** Matching per-frame band objects across frames needs a rule
for when two bands are "the same band", and that rule would do the work the result is supposed to
report. Instead each frame votes per column -- is this column inside any band of this frame --
and prevalence is the share of frames voting yes. Runs of columns above ``--prevalence`` are then
the recurring patterns, and their depth is averaged over the frames that carry them.

Output: a JSON report, plus one figure with the mean column profile per scanner and the mean
no-text frame per scanner, so a reader can see the pattern rather than take the table's word.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.frames.detector_masks import masking_transform
from representation_analysis.experiments.frames import block_m
from representation_analysis.experiments.frames.controls import Controls
from representation_analysis.experiments.frames.head_masks import warp_to_native

# The same band rule the E6 diagnosis used. Imported rather than copied: a second definition of
# `bands_in` with a different default would make the two reports disagree for a reason no reader
# could see. `python scripts/check_fixed_patterns.py` puts `scripts/` first on sys.path, which is
# what makes this resolve.
from check_e6_bands import bands_in


def cone_profiles(grey: np.ndarray, cone: np.ndarray):
    """Column and row profiles over CONE PIXELS ONLY, with the per-position cone coverage.

    A position with no cone pixel has no brightness to report and is returned as NaN rather than
    as zero: zero is a legitimate brightness and would be read as the darkest possible band,
    turning "nothing was imaged here" into the strongest finding in the frame.
    """
    inside = np.asarray(cone, dtype=bool)
    counts_columns = inside.sum(axis=0).astype(np.float64)
    counts_rows = inside.sum(axis=1).astype(np.float64)
    masked_grey = np.where(inside, grey, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        columns = np.where(counts_columns > 0, masked_grey.sum(axis=0) / counts_columns, np.nan)
        rows_p = np.where(counts_rows > 0, masked_grey.sum(axis=1) / counts_rows, np.nan)
    return (columns, rows_p,
            counts_columns / max(grey.shape[0], 1), counts_rows / max(grey.shape[1], 1))


def bands_in_finite(values: np.ndarray, drop: float, min_width: int) -> list:
    """`bands_in` over the finite positions only, with NaN treated as "not a band".

    The median that defines a band has to be taken over the positions that HAVE a brightness.
    Passing NaN straight to `np.median` returns NaN and every comparison against it is False, so
    the detector would silently find nothing at all rather than fail.
    """
    finite = np.isfinite(values)
    if not finite.any():
        return []
    filled = np.where(finite, values, float(np.median(values[finite])))
    return [b for b in bands_in(filled, drop=drop, min_width=min_width)
            if finite[b["start"]:b["stop"]].any()]


def membership(values: np.ndarray, drop: float, min_width: int) -> np.ndarray:
    """Boolean per position: is it inside any band of this frame?"""
    flags = np.zeros(values.size, dtype=bool)
    for band in bands_in_finite(values, drop, min_width):
        flags[band["start"]:band["stop"]] = True
    return flags


def runs_above(prevalence: np.ndarray, threshold: float, min_width: int) -> list:
    """Contiguous positions whose prevalence exceeds ``threshold``."""
    high = prevalence > threshold
    out, start = [], None
    for index, flag in enumerate(high.tolist()):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= min_width:
                out.append((start, index))
            start = None
    if start is not None and high.size - start >= min_width:
        out.append((start, high.size))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--controls", required=True,
                    help="the controls root holding the cached cone and text grids")
    ap.add_argument("--listing", required=True)
    ap.add_argument("--min-cone", type=float, default=0.20,
                    help="exclude positions whose mean cone coverage is below this; the sector "
                         "edge is dark in every frame and is not a burned-in pattern")
    ap.add_argument("--rows", default=None,
                    help="row set file; the shared_both_windows set when omitted")
    ap.add_argument("--scanners", nargs="*",
                    default=["Aloka", "Voluson S10", "Voluson E6"])
    ap.add_argument("--drop", type=float, default=0.25,
                    help="a band is a run this far below the profile median")
    ap.add_argument("--min-width", type=int, default=3)
    ap.add_argument("--prevalence", type=float, default=0.5,
                    help="report patterns carried by more than this share of a size group")
    ap.add_argument("--min-share", type=float, default=0.05,
                    help="report a size group holding at least this share of the scanner")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N frames per scanner, for the smoke test")
    ap.add_argument("--commit", default="")
    ap.add_argument("--figure", required=True, help="the PNG/PDF stem for the figure")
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

    # The 2,563 shared set by LOGICAL name, so the md5 is checked and the 2,717-row superseded
    # file cannot be loaded by accident. An explicit --rows is still honoured for the smoke test.
    if args.rows:
        rows = np.load(args.rows)
        row_record = {"source": args.rows}
    else:
        rows = np.load(config.row_set(block_m.SHARED_ROWS))
        row_record = config.row_set_record(block_m.SHARED_ROWS)

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")
    cones, _ = Controls(config, args.controls).grids()

    record: dict = {"design": __doc__, "commit": args.commit,
                    "provenance": config.provenance(),
                    "row_set": row_record, "n_rows": int(len(rows)),
                    "band_rule": {"drop": args.drop, "min_width": args.min_width,
                                  "prevalence": args.prevalence},
                    "per_scanner": {}}
    figure_data: dict = {}

    for machine in args.scanners:
        chosen = [int(r) for r in rows if scanner_all[r] == machine]
        if args.limit:
            chosen = chosen[:args.limit]
        if not chosen:
            record["per_scanner"][machine] = {"n_frames": 0,
                                              "note": "no frames of this scanner in the row set"}
            continue

        # Pass one: sizes. Grouping before profiling, so nothing is averaged across geometries.
        by_size: dict = {}
        for row in chosen:
            frame = masked(Image.open(str(every[row])).convert("RGB"), str(every[row]))
            shape = np.asarray(frame).shape
            by_size.setdefault((int(shape[0]), int(shape[1])), []).append(row)

        sizes = sorted(by_size, key=lambda k: -len(by_size[k]))
        groups: dict = {}
        for size in sizes:
            members = by_size[size]
            share = len(members) / float(len(chosen))
            if share < args.min_share:
                groups["%dx%d" % size] = {"n_frames": len(members), "share": share,
                                          "note": "below --min-share, not profiled"}
                continue

            height, width = size
            column_votes = np.zeros(width, dtype=np.float64)
            row_votes = np.zeros(height, dtype=np.float64)
            column_sum = np.zeros(width, dtype=np.float64)
            row_sum = np.zeros(height, dtype=np.float64)
            plain_column_sum = np.zeros(width, dtype=np.float64)
            cone_columns = np.zeros(width, dtype=np.float64)
            cone_rows = np.zeros(height, dtype=np.float64)
            frame_sum = np.zeros((height, width), dtype=np.float64)
            seen_columns = np.zeros(width, dtype=np.float64)
            seen_rows = np.zeros(height, dtype=np.float64)

            for row in members:
                frame = np.asarray(masked(Image.open(str(every[row])).convert("RGB"),
                                          str(every[row])), dtype=np.uint8)
                grey = frame.astype(np.float64).mean(axis=2)
                cone = warp_to_native(np.asarray(cones[row]), (width, height))
                columns, rows_p, cover_c, cover_r = cone_profiles(grey, cone)
                finite_c, finite_r = np.isfinite(columns), np.isfinite(rows_p)
                column_sum += np.where(finite_c, columns, 0.0)
                row_sum += np.where(finite_r, rows_p, 0.0)
                seen_columns += finite_c
                seen_rows += finite_r
                plain_column_sum += grey.mean(axis=0)
                cone_columns += cover_c
                cone_rows += cover_r
                frame_sum += grey
                column_votes += membership(columns, args.drop, args.min_width)
                row_votes += membership(rows_p, args.drop, args.min_width)

            n = float(len(members))
            column_prev, row_prev = column_votes / n, row_votes / n
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_columns = np.where(seen_columns > 0, column_sum / seen_columns, np.nan)
                mean_rows = np.where(seen_rows > 0, row_sum / seen_rows, np.nan)
            mean_cone_columns, mean_cone_rows = cone_columns / n, cone_rows / n
            mean_plain_columns = plain_column_sum / n

            # The cone gate. A position the sector barely reaches cannot carry a burned-in
            # pattern, and its darkness is the sector's shape rather than the machine's overlay.
            enough = {"columns": mean_cone_columns >= args.min_cone,
                      "rows": mean_cone_rows >= args.min_cone}

            found: dict = {}
            for axis, prev, mean_profile, coverage in (
                    ("columns", column_prev, mean_columns, mean_cone_columns),
                    ("rows", row_prev, mean_rows, mean_cone_rows)):
                usable = np.isfinite(mean_profile) & enough[axis]
                median = float(np.median(mean_profile[usable])) if usable.any() else 0.0
                gated = np.where(enough[axis], prev, 0.0)
                patterns = []
                for start, stop in runs_above(gated, args.prevalence, args.min_width):
                    segment = mean_profile[start:stop]
                    segment = segment[np.isfinite(segment)]
                    patterns.append({
                        "start": int(start), "stop": int(stop), "width": int(stop - start),
                        "prevalence": float(prev[start:stop].mean()),
                        "mean_cone_coverage": float(coverage[start:stop].mean()),
                        "depth_below_median": (float(1.0 - segment.mean() / median)
                                               if median > 0 and segment.size else None)})
                found[axis] = patterns
            found["n_positions_gated_out"] = {
                "columns": int((~enough["columns"]).sum()),
                "rows": int((~enough["rows"]).sum())}

            groups["%dx%d" % size] = {
                "n_frames": len(members), "share": share,
                "height": height, "width": width,
                "fixed_patterns": found,
                "n_column_patterns": len(found["columns"]),
                "n_row_patterns": len(found["rows"]),
                "max_column_prevalence": float(column_prev.max()),
                "max_row_prevalence": float(row_prev.max()),
                "cone": {"min_cone": args.min_cone,
                         "n_columns_inside": int((mean_cone_columns >= args.min_cone).sum()),
                         "n_rows_inside": int((mean_cone_rows >= args.min_cone).sum()),
                         "mean_coverage": float(mean_cone_columns.mean())},
            }
            print("%-14s %-10s n=%4d  column patterns=%d  row patterns=%d  max prev %.3f/%.3f"
                  % (machine, "%dx%d" % size, len(members), len(found["columns"]),
                     len(found["rows"]), column_prev.max(), row_prev.max()), flush=True)
            for axis in ("columns", "rows"):
                for pattern in found[axis]:
                    print("    %-7s %4d-%4d w=%3d prevalence %.3f depth %s"
                          % (axis, pattern["start"], pattern["stop"], pattern["width"],
                             pattern["prevalence"],
                             "n/a" if pattern["depth_below_median"] is None
                             else "%.3f" % pattern["depth_below_median"]), flush=True)

            # Only the LARGEST group of each scanner goes into the figure. Three scanners with
            # two geometries each would be six panels of which three are near-duplicates.
            if machine not in figure_data:
                figure_data[machine] = {"mean_columns": mean_columns,
                                        "mean_plain_columns": mean_plain_columns,
                                        "cone_coverage": mean_cone_columns,
                                        "mean_frame": frame_sum / n,
                                        "prevalence": np.where(enough["columns"], column_prev,
                                                               0.0),
                                        "size": size, "n": len(members)}

        record["per_scanner"][machine] = {
            "n_frames": len(chosen),
            "n_size_groups": len(by_size),
            "sizes": {"%dx%d" % size: len(by_size[size]) for size in sizes},
            "groups": groups,
        }

    # ---- the figure ---------------------------------------------------------------------------
    if figure_data:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order = [m for m in args.scanners if m in figure_data]
        fig, axes = plt.subplots(2, len(order), figsize=(4.2 * len(order), 6.4),
                                 squeeze=False)
        for column, machine in enumerate(order):
            got = figure_data[machine]
            height, width = got["size"]

            top = axes[0][column]
            # BOTH profiles. The grey one is over the whole column and is dominated by the sector
            # edge; the black one is over cone pixels only and is what the bands are read from.
            # Drawing only the second would hide the correction rather than show it.
            top.plot(np.arange(width), got["mean_plain_columns"], linewidth=0.8,
                     color="#bbbbbb", label="whole column")
            top.plot(np.arange(width), got["mean_columns"], linewidth=1.0, color="#222222",
                     label="cone pixels only")
            usable = np.isfinite(got["mean_columns"]) & (got["cone_coverage"] >= args.min_cone)
            median = float(np.median(got["mean_columns"][usable])) if usable.any() else 0.0
            top.axhline(median, linewidth=0.7, color="#888888", linestyle="--")
            # Hatch the gated-out margin, so a reader sees what was excluded and why.
            for start, stop in runs_above((got["cone_coverage"] < args.min_cone).astype(float),
                                          0.5, 1):
                top.axvspan(start, stop, color="#4477aa", alpha=0.13, linewidth=0)
            # Shade where the pattern recurs, so the curve and the table cannot disagree.
            for start, stop in runs_above(got["prevalence"], args.prevalence, args.min_width):
                top.axvspan(start, stop, color="#d62728", alpha=0.22, linewidth=0)
            if column == 0:
                top.legend(fontsize=6, loc="lower right", framealpha=0.9)
            top.set_title("%s\n%d frames at %d x %d" % (machine, got["n"], width, height),
                          fontsize=9)
            top.set_xlabel("column (px)", fontsize=8)
            top.set_xlim(0, width)
            if column == 0:
                top.set_ylabel("mean brightness", fontsize=8)
            top.tick_params(labelsize=7)

            bottom = axes[1][column]
            bottom.imshow(got["mean_frame"], cmap="gray", vmin=0, vmax=255)
            bottom.set_title("mean no-text frame", fontsize=8)
            bottom.axis("off")

        fig.suptitle("Fixed patterns per scanner: red columns recur in more than %d%% of frames; "
                     "blue is the sector margin, excluded" % round(100 * args.prevalence),
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        stem = Path(args.figure)
        stem.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".png", ".pdf"):
            fig.savefig(stem.with_suffix(suffix), dpi=200, bbox_inches="tight")
        plt.close(fig)
        record["figure"] = [str(stem.with_suffix(s)) for s in (".png", ".pdf")]
        print("wrote %s" % record["figure"], flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
