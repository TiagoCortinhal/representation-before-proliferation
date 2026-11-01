#!/usr/bin/env python
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Share of dark pixels per scanner in each Task 1 crop -- the outside_window caveat.

E6's outside crops sit further into the letterbox than Aloka's, so an `outside_window` scanner
result can be read off how much black is in the crop rather than off anything in the image. This
measures that directly, per scanner, per arm.

The crop is produced by ``Controls.window_crop`` -- the same call the extraction makes, reached
through ``Controls.prepared`` -- so the pixels measured here are the pixels the encoder saw, not
a second implementation of the placement. The no-text frame comes from the same
``CachedFrames`` the lanes used, keyed by the stored path.

Reported at four thresholds rather than one, because "dark" is a choice and a single cut can be
made to say either thing: a pixel is dark if its grey value is <= t for t in 5, 10, 16, 32, on
the 0-255 scale. Mean and median grey are reported alongside so the thresholds can be read
against the actual distribution.

Stamp: the report carries ``checks/stamp.py``'s ``stamp(require_clean=True)``, taken as the file is
written. See ``_write``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checks"))
from stamp import stamp  # noqa: E402

ROWFILE = {"none": "block_m_rows_mask_bearing.npy",
           "head_window": "block_m_rows_both_windows.npy",
           "outside_window": "block_m_rows_both_windows.npy"}
THRESHOLDS = (5, 10, 16, 32)


def _write(report: dict, path: str) -> None:
    """Write the report, taking its stamp at the moment it is written.

    Same contract as ``scripts/run_task1_probes.py._write``: ``require_clean=True`` because this
    report is handed over, re-taken on every write so a partial file describes itself, and assigned
    last so the report's original key order is untouched.
    """
    report["stamp"] = stamp(require_clean=True)
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--frame-cache", required=True)
    ap.add_argument("--cache-root", default="data")
    ap.add_argument("--arms", default="none,head_window,outside_window")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N rows only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from pathlib import Path

    from representation_analysis.config import Config
    from representation_analysis.experiments.frames.controls import Controls
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames import head_windows
    from representation_analysis.experiments.frames.detector_masks import masking_transform
    from representation_analysis.experiments.frames.frame_cache import CachedFrames

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    labels_path = config.paths.data / "fp_emb" / "fp_labels.npz"
    cohort = source.cohort("FETAL_PLANES", labels_path=labels_path)
    frames_npz = config.paths.cohort_cache("FETAL_PLANES") / "frames.npz"
    with np.load(frames_npz, allow_pickle=True) as stored:
        all_paths = [str(p) for p in np.array([str(q) for q in stored["path"]])[cohort.keep]]
    machine_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    store = source.masks(Path(a.masks), "FETAL_PLANES")
    index_of = source.frame_index(a.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")
    controls = Controls(config, a.controls)

    report = {"thresholds": list(THRESHOLDS), "crops": a.crops, "arms": {}}
    for arm in [x for x in a.arms.split(",") if x]:
        rows = np.load(os.path.join(a.cache_root, "masks", ROWFILE[arm]))
        if a.limit:
            rows = rows[:a.limit]
        paths = [all_paths[int(r)] for r in rows]
        local = config.paths.local_frames(paths)
        local_paths = [str(local[p]) for p in paths]
        cached = CachedFrames(a.frame_cache, paths)
        scanner = machine_all[rows]

        if arm in ("head_window", "outside_window"):
            side = head_windows.CHOSEN_SIDE
            crops = head_windows.load_crops(a.crops, rows, side, (661, 959))
            controls.attach_windows(crops, rows)

        per_row = {"grey_mean": [], "grey_median": [], "pixels": []}
        for t in THRESHOLDS:
            per_row["dark_%d" % t] = []
        for position in range(len(rows)):
            image = controls.prepared(position, local_paths[position], arm, masked,
                                      fill=0.0, key=paths[position], frames=cached)
            grey = np.asarray(image.convert("L"), dtype=np.uint8)
            flat = grey.reshape(-1)
            per_row["pixels"].append(int(flat.size))
            per_row["grey_mean"].append(float(flat.mean()))
            per_row["grey_median"].append(float(np.median(flat)))
            for t in THRESHOLDS:
                per_row["dark_%d" % t].append(float((flat <= t).mean()))

        arm_out = {"n_rows": int(len(rows)), "per_scanner": {}}
        for name in sorted(set(scanner.tolist())):
            inside = scanner == name
            entry = {"n": int(inside.sum()),
                     "crop_pixels_median": float(np.median(np.asarray(per_row["pixels"])[inside])),
                     "grey_mean": float(np.asarray(per_row["grey_mean"])[inside].mean()),
                     "grey_median": float(np.median(np.asarray(per_row["grey_median"])[inside]))}
            for t in THRESHOLDS:
                vals = np.asarray(per_row["dark_%d" % t])[inside]
                entry["dark_share_le_%d" % t] = {
                    "mean": float(vals.mean()), "median": float(np.median(vals)),
                    "p10": float(np.percentile(vals, 10)),
                    "p90": float(np.percentile(vals, 90))}
            arm_out["per_scanner"][name] = entry
        report["arms"][arm] = arm_out

        print("== %s  (%d rows)" % (arm, len(rows)), flush=True)
        print("   %-12s %6s %10s %10s %10s %10s %9s" % (
            "scanner", "n", "dark<=5", "dark<=10", "dark<=16", "dark<=32", "grey_mu"))
        for name, entry in arm_out["per_scanner"].items():
            print("   %-12s %6d %9.4f %10.4f %10.4f %10.4f %9.2f" % (
                name, entry["n"], entry["dark_share_le_5"]["mean"],
                entry["dark_share_le_10"]["mean"], entry["dark_share_le_16"]["mean"],
                entry["dark_share_le_32"]["mean"], entry["grey_mean"]), flush=True)
        print(flush=True)
        _write(report, a.out)

    _write(report, a.out)
    print("json -> %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
