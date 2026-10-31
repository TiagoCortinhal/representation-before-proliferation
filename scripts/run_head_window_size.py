#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Derive the one window side both arms of the head-only control use, and the rows they share.

**Why the rule changed.** The side was first set as the largest square fitting inside the Brain
mask in at least 95% of masked frames. That sizes on ``head_window`` alone and gives 281 px, at
which ``outside_window`` cannot be placed on 2,202 of 2,677 frames -- it fits 17%, and the drop is
scanner-skewed (Voluson E6 1,603, Aloka 422, Voluson S10 177). A square large enough to sit inside
a fetal skull usually cannot also be placed in the cone beside it, so ``outside_window`` is the
binding constraint and the rule has to see it.

**The rule used instead.** The largest side at which BOTH windows can be placed in at least 95% of
masked frames, **for each scanner separately**. Per scanner rather than pooled because the whole
control is a scanner contrast: a pooled 95% can be met while one scanner loses a quarter of its
frames, and that scanner's arm would then be a different population from the others. Voluson E6 is
two thirds of the cohort, so a pooled rule is close to E6's rule alone and Aloka and S10 pay for it.

Both quantities are computed exactly per frame -- the largest centred square inside the mask, and
the largest admissible outside square by binary search -- so the side follows from the per-scanner
5th percentile of their minimum rather than from a sweep over candidate values.

Writes the shared row set: the frames where both windows place at the chosen side. All three arms
of the control use it, ``none`` included, so the three are one population and a difference between
them cannot be a difference in which frames they contain.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

SWEEP_SIDES = (281, 241, 201, 161, 129, 97, 65)
"""Sides reported in the table, so the record shows the trade-off and not only its conclusion."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--share", type=float, default=0.95,
                    help="required share of each scanner's frames carrying both windows")
    ap.add_argument("--rows-out", required=True, help="npy for the shared row set")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.frames.controls import Controls
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames.head_masks import HeadMasks
    from representation_analysis.experiments.frames.head_windows import HeadWindows

    config = Config()
    config.apply_threads()
    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    row_of_name = {Path(p).stem: i for i, p in enumerate(paths.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    rows = heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows
    controls = Controls(config, args.controls)
    cones, texts = controls.grids()
    windows = HeadWindows(heads.masks_on_grid(found, rows), cones, texts)

    head_max, outside_max = {}, {}
    for position, row in enumerate(rows.tolist()):
        head_max[row] = windows.largest_head_square(row)
        outside_max[row] = windows.largest_outside_square(row, ceiling=max(SWEEP_SIDES))
        if position % 250 == 0:
            print("  %d/%d" % (position, rows.size), flush=True)

    both = np.array([min(head_max[row], outside_max[row]) for row in rows.tolist()])
    scanners = scanner_of_row[rows]

    # The largest side meeting the share for EVERY scanner is the smallest per-scanner quantile.
    per_scanner = {}
    for machine in sorted(set(scanners.tolist())):
        values = both[scanners == machine]
        per_scanner[machine] = {
            "n": int(values.size),
            "largest_side_for_share": int(np.floor(np.quantile(values, 1.0 - args.share))),
            "median_both": float(np.median(values)),
            "median_head_only": float(np.median([head_max[r] for r in
                                                 rows[scanners == machine].tolist()])),
            "median_outside_only": float(np.median([outside_max[r] for r in
                                                    rows[scanners == machine].tolist()])),
        }
    side = min(v["largest_side_for_share"] for v in per_scanner.values())
    if side % 2 == 0:
        side -= 1  # odd, so the head window can be exactly centred on an integer centroid
    binding = [m for m, v in per_scanner.items() if v["largest_side_for_share"] <= side + 1]

    keep = np.array([row for row in rows.tolist()
                     if head_max[row] >= side and outside_max[row] >= side], dtype=np.int64)
    kept = collections.Counter(scanner_of_row[keep].tolist())
    dropped = {m: int((scanners == m).sum()) - int(kept.get(m, 0))
               for m in sorted(set(scanners.tolist()))}

    sweep = []
    for candidate in SWEEP_SIDES:
        row = {"side": candidate}
        for machine in sorted(set(scanners.tolist())):
            mask = scanners == machine
            h = np.array([head_max[r] for r in rows[mask].tolist()]) >= candidate
            o = np.array([outside_max[r] for r in rows[mask].tolist()]) >= candidate
            row[machine] = {"head": round(float(h.mean()), 4),
                            "outside": round(float(o.mean()), 4),
                            "both": round(float((h & o).mean()), 4)}
        row["all"] = round(float((both >= candidate).mean()), 4)
        sweep.append(row)

    height, width = windows.grid
    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "rule": ("the largest side at which BOTH windows place in at least %.0f%% of each "
                 "scanner's masked frames" % (100 * args.share)),
        "previous_rule": ("the largest square fitting inside the Brain mask in at least 95%% of "
                          "masked frames, which gave 281 px and placed outside_window on only "
                          "17%% of frames, scanner-skewed"),
        "side": int(side), "grid": [height, width],
        "share_of_frame_area": round(float(side ** 2) / float(height * width), 5),
        "binding_scanners": binding,
        "per_scanner_largest_side": per_scanner,
        "rows": {"mask_bearing": int(rows.size), "both_windows": int(keep.size),
                 "kept_by_scanner": dict(sorted(kept.items())),
                 "dropped_by_scanner": dropped,
                 "checksum_row_sum": int(keep.sum())},
        "sweep": sweep,
    }
    Path(args.rows_out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.rows_out, keep)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))

    print("\nside %d px on %dx%d, %.4f of frame area; binding scanner(s): %s"
          % (side, height, width, report["share_of_frame_area"], ", ".join(binding)), flush=True)
    print("per scanner, largest side meeting the share:", flush=True)
    for machine, value in per_scanner.items():
        print("   %-14s n=%4d  side=%3d  median both=%5.1f (head %5.1f, outside %5.1f)"
              % (machine, value["n"], value["largest_side_for_share"], value["median_both"],
                 value["median_head_only"], value["median_outside_only"]), flush=True)
    print("rows: %d of %d kept" % (keep.size, rows.size), flush=True)
    print("   kept   %s" % dict(sorted(kept.items())), flush=True)
    print("   dropped %s" % dropped, flush=True)
    print("wrote %s and %s" % (args.rows_out, out), flush=True)


if __name__ == "__main__":
    main()
