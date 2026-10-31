#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Landmark ellipse against mask-fit ellipse, on FETAL PLANES only.

The ring system every radial result is expressed in comes from ``radial.fit_ellipse``, fitted to
the hand-drawn head mask in the three ``Trans-*`` exports. The multicentre fetal biometry release
(surgical-vision, MIT) independently annotates the SAME FETAL PLANES images with expert landmarks:
``FP_Head.csv``, occipito-frontal (OFD) and bi-parietal (BPD) endpoints plus a per-image
``px_to_mm_rate``. 1,635 of its 1,637 head rows carry that rate.

The two ellipses are independent -- the masks are segmentation exports, the landmarks are
caliper endpoints -- so this is a calibration and not a consistency check of one source against
itself.

**Both live in the same grid, and that is asserted rather than assumed.** The annotation grid's
width is ``2 * center_w``: ``center_w``/``center_h`` is the IMAGE centre, which is how
``fp_biometry.py`` already reads this table (``W = 2 * a["center_w"]``). The mask ellipse is fitted
after ``warp_to_native``, so it is in the frame's own native pixels. A row whose annotation grid
disagrees with the PNG's native size by more than half a pixel is reported in
``grid_mismatch`` and excluded, because rescaling it would silently convert a grid fault into a
plausible offset. The ``scale`` column is NOT used: nothing in the project reads it, so its
meaning is unverified here.

Landmark ellipse, from the endpoints only:

* centre -- the midpoint of OFD and of BPD, averaged. The two midpoints should coincide; the
  distance between them is reported as ``axis_midpoint_disagreement_px``, which bounds how much of
  any centre offset is the annotation's own internal slack rather than a mask-vs-landmark
  difference.
* semi-major ``|OFD| / 2``, semi-minor ``|BPD| / 2``. OFD is the long axis of a fetal head by
  definition, so the assignment is not read off which is larger; rows where ``|BPD| > |OFD|`` are
  counted in ``bpd_exceeds_ofd`` and kept, since inverting them would hide the disagreement.
* orientation -- the direction of the OFD vector.

Reported, per scanner and pooled, as median with the interquartile range:

* ``centre_offset_px`` and ``centre_offset_mm`` (via ``px_to_mm_rate``)
* ``centre_offset_rings`` -- ``radial.normalised_radius`` of the landmark centre in the MASK
  ellipse's own frame. This is the quantity the per-ring R3 difference depends on: it says how far
  the two ring origins sit apart measured in the ring units R3 bins by, so a value of 0.1 means
  the two systems disagree by a tenth of a ring at the centre.
* ``semi_major_ratio``, ``semi_minor_ratio`` -- landmark over mask
* ``elongation_landmark`` / ``elongation_mask`` -- semi-major over semi-minor, each on its own,
  because a ratio of ratios hides which side is round
* ``orientation_difference_degrees`` -- folded to [0, 90], since an ellipse axis has no sign

**What this does not do.** It does not re-run R3. The per-ring R3 difference needs the landmark
ellipse plumbed through ``run_within_frame_pass1.py``, whose sampling and bin assignment are what
fix a point's ring; the pass-2 per-frame ``npz`` files carry per-ring aggregates only, so they
cannot be re-binned after the fact. ``centre_offset_rings`` and the axis ratios here are what
bound that difference in advance.

CPU only, compute nodes only. Reads the mask exports, the frame cache and ``FP_Head.csv``; writes
one json.

Run::

    PYTHONPATH=src:scripts python scripts/run_landmark_ellipse_calibration.py \
      --landmarks /path/FP_Head.csv --rows /path/block_m_rows_both_windows.npy \
      --commit $(git rev-parse HEAD) --out reports/landmark_ellipse_calibration.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

OFD = (("ofd_1_x", "ofd_1_y"), ("ofd_2_x", "ofd_2_y"))
BPD = (("bpd_1_x", "bpd_1_y"), ("bpd_2_x", "bpd_2_y"))
GRID_TOLERANCE_PX = 0.5


def read_landmarks(path: Path) -> tuple:
    """One landmark ellipse per image stem, plus the rows that had to be dropped and why."""
    kept, dropped = {}, {"no_px_to_mm_rate": [], "unparsable": []}
    with open(path, newline="") as handle:
        for record in csv.DictReader(handle):
            stem = Path(record["image_name"]).stem
            rate = (record.get("px_to_mm_rate") or "").strip()
            if rate in ("", "nan", "NaN", "None"):
                dropped["no_px_to_mm_rate"].append(stem)
                continue
            try:
                values = {key: float(record[key])
                          for pair in (OFD, BPD) for point in pair for key in point}
                centre_w = float(record["center_w"])
                centre_h = float(record["center_h"])
                rate_value = float(rate)
            except (KeyError, TypeError, ValueError):
                dropped["unparsable"].append(stem)
                continue
            kept[stem] = {"values": values, "grid_wh": (2.0 * centre_w, 2.0 * centre_h),
                          "px_to_mm_rate": rate_value}
    return kept, dropped


def landmark_ellipse(entry: dict) -> dict:
    """Centre, semi-axes and orientation from the OFD and BPD endpoints."""
    v = entry["values"]
    ofd = np.array([[v["ofd_1_x"], v["ofd_1_y"]], [v["ofd_2_x"], v["ofd_2_y"]]])
    bpd = np.array([[v["bpd_1_x"], v["bpd_1_y"]], [v["bpd_2_x"], v["bpd_2_y"]]])
    ofd_mid, bpd_mid = ofd.mean(axis=0), bpd.mean(axis=0)
    ofd_vector = ofd[1] - ofd[0]
    ofd_length = float(np.hypot(*ofd_vector))
    bpd_length = float(np.hypot(*(bpd[1] - bpd[0])))
    if ofd_length <= 0 or bpd_length <= 0:
        return {}
    centre = (ofd_mid + bpd_mid) / 2.0
    return {"centre_xy": [float(centre[0]), float(centre[1])],
            "semi_major_px": ofd_length / 2.0,
            "semi_minor_px": bpd_length / 2.0,
            "angle_degrees": float(math.degrees(math.atan2(ofd_vector[1], ofd_vector[0]))),
            "axis_midpoint_disagreement_px": float(np.hypot(*(ofd_mid - bpd_mid))),
            "bpd_exceeds_ofd": bool(bpd_length > ofd_length)}


def axis_angle_difference(first: float, second: float) -> float:
    """Degrees between two undirected axes, folded to [0, 90]."""
    delta = abs(first - second) % 180.0
    return float(min(delta, 180.0 - delta))


def summarise(values: list) -> dict:
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0}
    return {"n": int(array.size),
            "median": float(np.median(array)),
            "iqr": [float(np.percentile(array, 25)), float(np.percentile(array, 75))],
            "p5_p95": [float(np.percentile(array, 5)), float(np.percentile(array, 95))],
            "mean": float(array.mean()), "min": float(array.min()), "max": float(array.max())}


METRICS = ("centre_offset_px", "centre_offset_mm", "centre_offset_rings",
           "centre_offset_over_semi_minor", "semi_major_ratio", "semi_minor_ratio",
           "elongation_landmark", "elongation_mask", "orientation_difference_degrees",
           "axis_midpoint_disagreement_px", "px_to_mm_rate")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--landmarks", required=True, type=Path)
    parser.add_argument("--rows", required=True, type=Path)
    parser.add_argument("--annotations", default=None)
    parser.add_argument("--commit", default="")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.maps import radial
    from representation_analysis.experiments.frames.head_masks import HeadMasks, png_size, warp_to_native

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

    landmarks, landmark_dropped = read_landmarks(args.landmarks)
    print("landmark table: %d usable rows, %d without px_to_mm_rate, %d unparsable"
          % (len(landmarks), len(landmark_dropped["no_px_to_mm_rate"]),
             len(landmark_dropped["unparsable"])), flush=True)

    per_row, excluded = [], {"no_landmark": [], "no_mask": [], "degenerate_mask": [],
                             "degenerate_landmark": [], "grid_mismatch": []}

    for position, row in enumerate(rows.tolist()):
        name = names[row]
        entry = landmarks.get(name)
        if entry is None:
            excluded["no_landmark"].append(name)
            continue
        if row not in masks:
            excluded["no_mask"].append(name)
            continue
        local = config.paths.local_frame(paths[row])
        width, height = png_size(local)
        grid_width, grid_height = entry["grid_wh"]
        if (abs(grid_width - width) > GRID_TOLERANCE_PX
                or abs(grid_height - height) > GRID_TOLERANCE_PX):
            excluded["grid_mismatch"].append(
                {"name": name, "annotation_grid": [grid_width, grid_height],
                 "native_png": [width, height]})
            continue
        mask_fit = radial.fit_ellipse(warp_to_native(masks[row], (width, height)))
        if not mask_fit:
            excluded["degenerate_mask"].append(name)
            continue
        landmark = landmark_ellipse(entry)
        if not landmark:
            excluded["degenerate_landmark"].append(name)
            continue

        offset = np.asarray(landmark["centre_xy"]) - np.asarray(mask_fit["centre_xy"])
        offset_px = float(np.hypot(*offset))
        rings = float(radial.normalised_radius(
            mask_fit, [landmark["centre_xy"][0]], [landmark["centre_xy"][1]])[0])
        per_row.append({
            "row": int(row), "name": name, "scanner": str(scanner_of_row[row]),
            "centre_offset_px": offset_px,
            "centre_offset_mm": offset_px * entry["px_to_mm_rate"],
            "centre_offset_rings": rings,
            "centre_offset_over_semi_minor": offset_px / mask_fit["semi_minor_px"],
            "semi_major_ratio": landmark["semi_major_px"] / mask_fit["semi_major_px"],
            "semi_minor_ratio": landmark["semi_minor_px"] / mask_fit["semi_minor_px"],
            "elongation_landmark": landmark["semi_major_px"] / landmark["semi_minor_px"],
            "elongation_mask": mask_fit["semi_major_px"] / mask_fit["semi_minor_px"],
            "orientation_difference_degrees": axis_angle_difference(
                landmark["angle_degrees"], mask_fit["angle_degrees"]),
            "axis_midpoint_disagreement_px": landmark["axis_midpoint_disagreement_px"],
            "px_to_mm_rate": entry["px_to_mm_rate"],
            "bpd_exceeds_ofd": landmark["bpd_exceeds_ofd"]})
        if position % 250 == 0:
            print("  %d/%d  (%d compared)" % (position, rows.size, len(per_row)), flush=True)

    scanners = sorted({record["scanner"] for record in per_row})
    report = {
        "design": __doc__,
        "commit": args.commit,
        "provenance": config.provenance(),
        "cohort": "FETAL_PLANES",
        "landmark_table": str(args.landmarks),
        "row_set": str(args.rows),
        "n_rows_requested": int(rows.size),
        "n_compared": len(per_row),
        "n_landmark_rows_usable": len(landmarks),
        "landmark_rows_dropped": {key: len(value) for key, value in landmark_dropped.items()},
        "excluded": {key: (len(value) if key != "grid_mismatch" else value)
                     for key, value in excluded.items()},
        "n_bpd_exceeds_ofd": sum(1 for r in per_row if r["bpd_exceeds_ofd"]),
        "pooled": {metric: summarise([r[metric] for r in per_row]) for metric in METRICS},
        "per_scanner": {
            scanner: {"n": sum(1 for r in per_row if r["scanner"] == scanner),
                      **{metric: summarise([r[metric] for r in per_row
                                            if r["scanner"] == scanner])
                         for metric in METRICS}}
            for scanner in scanners},
        "per_row": per_row,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))

    print("\ncompared %d of %d rows; excluded %s"
          % (len(per_row), rows.size,
             {k: (len(v) if isinstance(v, list) else v) for k, v in excluded.items()}), flush=True)
    for scope, block in [("POOLED", report["pooled"])] + \
            [(s, report["per_scanner"][s]) for s in scanners]:
        n = block.get("n") if isinstance(block.get("n"), int) else block["centre_offset_px"]["n"]
        print("\n%s  n=%s" % (scope, n))
        for metric in ("centre_offset_px", "centre_offset_mm", "centre_offset_rings",
                       "semi_major_ratio", "semi_minor_ratio",
                       "orientation_difference_degrees", "axis_midpoint_disagreement_px"):
            summary = block[metric]
            if summary.get("n"):
                print("  %-34s median %8.4f   IQR [%8.4f, %8.4f]"
                      % (metric, summary["median"], summary["iqr"][0], summary["iqr"][1]))
    print("\nwrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
