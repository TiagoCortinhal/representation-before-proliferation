#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R3 pass 2: per-point agreement between two arms, by ring and by head-coordinate cell.

One array task per PAIR. Reads the two sampled-point caches pass 1 wrote, never the dense maps.

Run::

    PYTHONPATH=src:scripts python scripts/run_within_frame_pass2.py \\
        --cache-dir out/<commit>/results/within_frame \\
        --left DINOv2-B_final --right ResNet50_third --pair-name encoders \\
        --samples out/<commit>/results/samples16.npz \\
        --sample-report out/<commit>/reports/samples16.json \\
        --rows .../block_m_rows_both_windows.npy \\
        --commit <hash> --out out/<commit>/reports/within_frame/encoders.json

**What one number is.** For a point ``p`` of a frame: the Spearman correlation between how arm A
ranks ``p``'s similarity to every other usable point of that frame and how arm B ranks the same
thing, after each arm's own position correction. A ring's value is the mean over its points and
frames. So this is agreement about LOCAL STRUCTURE inside a single image, and the scanner, being
constant within a frame, cannot carry it.

**Intervals are a patient jackknife, with no refit.** The per-frame sums and counts are kept, so
deleting a patient group is a subtraction. A patient contributes many frames of the same anatomy
on the same machine, so frames are not independent and a frame-level interval would be too narrow;
the deletion is therefore by patient, matching R3b and R4.

**The ring marks are context, not a bound.** Rings where the trained scanner probe is above 0.95
are marked because a reader moving from R3b will expect the mark, but the reason it compromises
R3b -- both arms sorting frames by scanner first -- has no counterpart within a frame. Said once
here and recorded in the artefact so it is not re-argued per ring.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="where pass 1 wrote its caches")
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--pair-name", required=True)
    ap.add_argument("--pair-kind", default="",
                    help="encoders | untrained_floor | vs_pixels | same_architecture")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--sample-report", required=True, help="R3 sample json, for ellipse_per_row")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cell", type=float, default=None, help="head-coordinate cell side")
    ap.add_argument("--reports", default="",
                    help="R4 radial_decoding JSONs, for the >0.95 scanner ring marks (context)")
    ap.add_argument("--scanner-ceiling", type=float, default=0.95)
    ap.add_argument("--min-points", type=int, default=8,
                    help="a frame needs this many usable points shared by both arms before its "
                         "rows are ranked at all; below it the Spearman is noise")
    ap.add_argument("--commit", default="")
    ap.add_argument("--per-frame-out", default="", help="npz of the per-frame per-ring values")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def scanner_marks(reports: str, labels: list, threshold: float) -> dict:
    """Median trained scanner balanced accuracy per ring, and whether it is above ``threshold``.

    Lifted unchanged from R3b so the two artefacts cannot mark the same ring differently: the R4
    reports carry the CHANCE-CORRECTED value and the threshold is on raw balanced accuracy, so it
    is converted rather than compared directly.
    """
    marks: dict = {}
    if not reports:
        return marks
    trained = [p for p in sorted(Path(reports).glob("*.json"))
               if not p.stem.startswith("random") and p.stem != "pixels"]
    for label in labels:
        values = []
        for path in trained:
            block = json.loads(path.read_text())["per_bin"].get(label, {})
            if block.get("measured") and block.get("scanner", {}).get("point") is not None:
                point = block["scanner"]["point"]
                if point == point:
                    values.append(point * (1.0 - 1.0 / 3.0) + 1.0 / 3.0)
        if values:
            marks[label] = {"median_scanner_balanced_accuracy": round(float(np.median(values)), 4),
                            "n_trained_arms": len(values),
                            "above_ceiling": bool(np.median(values) > threshold)}
    return marks


def main() -> None:
    args = parse()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.experiments.maps import radial, radial_decoding, within_frame
    from representation_analysis.resampling import Resampler

    started = time.time()
    config = Config()
    config.apply_threads()
    cell_side = args.cell if args.cell is not None else radial_decoding.CELL

    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")

    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    sample_rows = samples["row"].reshape(-1, per_frame)
    frame_rows_all = sample_rows[:, 0]
    xs_all = samples["x"].reshape(-1, per_frame)
    ys_all = samples["y"].reshape(-1, per_frame)
    bins_all = samples["bin"].reshape(-1, per_frame)

    cache = Path(args.cache_dir)
    meta = {}
    for role, stem in (("left", args.left), ("right", args.right)):
        with np.load(cache / ("%s.meta.npz" % stem), allow_pickle=True) as got:
            meta[role] = {"position_mean": got["position_mean"], "usable": got["usable"],
                          "tokens_distinct": got["tokens_distinct"], "row": got["row"]}
    if not (meta["left"]["row"] == meta["right"]["row"]).all():
        raise ValueError("the two arms were sampled on different frame sets; a pair built from "
                         "them would correlate different frames")
    frame_rows = meta["left"]["row"]
    if not (frame_rows == frame_rows_all[: len(frame_rows)]).all():
        raise ValueError("the caches' frame order does not match the sample file's; the point "
                         "coordinates and the sampled features would be misaligned")
    xs_all, ys_all, bins_all = (xs_all[: len(frame_rows)], ys_all[: len(frame_rows)],
                                bins_all[: len(frame_rows)])

    points = {role: np.load(cache / ("%s.points.npy" % stem), mmap_mode="r")
              for role, stem in (("left", args.left), ("right", args.right))}

    labels = radial.bin_labels()
    n_rings = len(labels)
    radius_bins = n_rings - 2
    _, n_cells, cell_shape, _ = radial_decoding.cell_index(
        np.zeros(1), np.zeros(1), cell_side)
    ellipses = json.loads(Path(args.sample_report).read_text())["ellipse_per_row"]

    n_frames = len(frame_rows)
    rings = within_frame.GroupedMean(n_frames, n_rings)
    cells = within_frame.GroupedMean(n_frames, n_cells + 1)  # last slot: beyond the extent
    shared_points = np.zeros(n_frames, dtype=np.int64)
    skipped = []

    for position, row in enumerate(frame_rows.tolist()):
        keep = meta["left"]["usable"][position] & meta["right"]["usable"][position]
        shared_points[position] = int(keep.sum())
        if keep.sum() < args.min_points:
            skipped.append({"row": int(row), "shared_points": int(keep.sum())})
            continue

        left_rows = within_frame.corrected_rows(
            np.asarray(points["left"][position], dtype=np.float32),
            meta["left"]["position_mean"], keep)
        right_rows = within_frame.corrected_rows(
            np.asarray(points["right"][position], dtype=np.float32),
            meta["right"]["position_mean"], keep)
        agreement = within_frame.per_point_agreement(left_rows, right_rows)

        index = np.flatnonzero(keep)
        assigned = bins_all[position][index]
        ring_codes = np.where(assigned >= 0, assigned,
                              np.where(assigned == -2, radius_bins, radius_bins + 1))
        rings.add(position, ring_codes, agreement)

        ellipse = ellipses[str(row)] if str(row) in ellipses else ellipses[row]
        u_x, u_y = radial_decoding.head_coordinates(ellipse, xs_all[position][index],
                                                    ys_all[position][index])
        flat_cell, _, _, beyond = radial_decoding.cell_index(u_x, u_y, cell_side)
        cell_codes = np.where(beyond, n_cells, flat_cell)
        cells.add(position, cell_codes, agreement)

        if position % 250 == 0:
            print("  %d/%d  %.1fs" % (position, n_frames, time.time() - started), flush=True)

    patient = cohort.patient[frame_rows]
    scanner = np.array([cohort.machine_names[m] for m in cohort.machine])[frame_rows]
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    deletions = list(resampler.leave_one_group_out(patient))
    every = np.arange(n_frames)

    def summarise(store: within_frame.GroupedMean, count: int) -> list:
        point = store.mean_over(every)
        replicates = np.stack([store.mean_over(keep) for keep in deletions])
        out = []
        for index in range(count):
            values = replicates[:, index]
            live = values[np.isfinite(values)]
            frames = int((store.counts[:, index] > 0).sum())
            if not np.isfinite(point[index]) or live.size < 2:
                out.append({"measured": False, "n_frames": frames,
                            "n_points": int(store.counts[:, index].sum())})
                continue
            entry = Resampler.jackknife(float(point[index]), live.tolist()).as_dict()
            entry.update({"measured": True, "n_frames": frames,
                          "n_points": int(store.counts[:, index].sum()),
                          "n_patients": int(np.unique(
                              patient[store.counts[:, index] > 0]).size)})
            out.append(entry)
        return out

    ring_summary = summarise(rings, n_rings)
    cell_summary = summarise(cells, n_cells + 1)
    marks = scanner_marks(args.reports, labels, args.scanner_ceiling)

    per_ring = {}
    for index, label in enumerate(labels):
        entry = dict(ring_summary[index])
        if label in marks:
            entry["scanner_above_ceiling"] = marks[label]["above_ceiling"]
            entry["median_scanner_balanced_accuracy"] = \
                marks[label]["median_scanner_balanced_accuracy"]
        per_ring[label] = entry

    granularity = within_frame.granularity_note(
        float(np.median(meta["left"]["tokens_distinct"])),
        float(np.median(meta["right"]["tokens_distinct"])), per_frame)

    if args.per_frame_out:
        out_frames = Path(args.per_frame_out)
        out_frames.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_frames, ring_per_frame=rings.per_frame(),
                            ring_counts=rings.counts, cell_per_frame=cells.per_frame(),
                            cell_counts=cells.counts, row=frame_rows, patient=patient,
                            scanner=scanner, labels=np.array(labels),
                            cell_shape=np.array(cell_shape), shared_points=shared_points)
        print("wrote %s" % out_frames, flush=True)

    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "pair": {"name": args.pair_name, "kind": args.pair_kind,
                 "left": args.left, "right": args.right},
        "sample_side": side, "points_per_frame": per_frame, "n_frames": n_frames,
        "min_points": int(args.min_points),
        "frames_skipped_for_too_few_shared_points": skipped,
        "shared_usable_points": {"mean_per_frame": float(shared_points.mean()),
                                 "min_per_frame": int(shared_points.min())},
        "granularity": granularity,
        "per_ring": per_ring,
        "per_cell": {"cell_side": float(cell_side), "shape": list(cell_shape),
                     "n_cells": int(n_cells),
                     "values": cell_summary[:n_cells],
                     "beyond_extent": cell_summary[n_cells]},
        "scanner_ceiling_threshold": float(args.scanner_ceiling),
        "scanner_ceiling_per_ring": marks,
        "scanner_ceiling_note": (
            "marked for continuity with R3b, where a ring above %.2f cannot carry the usual "
            "reading because both arms sort FRAMES by scanner first. That mechanism needs "
            "variation in the scanner, and within a single frame there is none, so these marks "
            "do not bound a within-frame agreement. No value here was changed by them."
            % args.scanner_ceiling),
        "per_frame_values": args.per_frame_out or None,
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\n%-22s rings measured %d/%d  %.1fs"
          % (args.pair_name, sum(1 for v in per_ring.values() if v.get("measured")), n_rings,
             time.time() - started), flush=True)
    print("wrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
