#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R2 geometry: fit the head ellipse, report the radius field, and draw rings to be looked at.

The radial coordinate is only as good as the ellipse it is built on, and every numeric statement
about that ellipse can hold while it sits in the wrong place: a fit to the second moments of a
mask that is not the head, or an orientation taken off the wrong eigenvector, still yields a
plausible axis ratio and a plausible median radius. So the ring at ``r = 1`` is drawn on the frame
and compared against the skull a reader can see, the same way the warped masks were checked before
anything was extracted from them.

Frames are chosen deterministically, evenly spaced through each scanner's rows, so a rerun returns
the same frames and a reviewer can be pointed at a file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--rows", default=None, help="npy row set; default is the shared set")
    ap.add_argument("--per-scanner", type=int, default=5)
    ap.add_argument("--overlays", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from PIL import Image

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames.head_masks import HeadMasks, warp_to_native
    from representation_analysis.experiments.maps.radial import (
        RING_SCALES, fit_ellipse, radius_report, ring_overlay)

    config = Config()
    config.apply_threads()
    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    stored_of_row = dict(enumerate(paths.tolist()))
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    rows = (np.load(args.rows) if args.rows
            else heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows)
    masks = heads.masks_on_grid(found, rows)

    records: dict = {}
    for machine in sorted(set(scanner_of_row[rows].tolist())):
        mine = rows[scanner_of_row[rows] == machine]
        step = max(mine.size // args.per_scanner, 1)
        sample = mine[::step][: args.per_scanner]
        out_dir = Path(args.overlays) / machine.replace(" ", "_")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows_out = []
        for row in sample.tolist():
            name = names[row]
            native = found[name].native
            local = config.paths.local_frame(stored_of_row[row])
            frame = Image.open(local).convert("RGB")
            # The ellipse is fitted on the NATIVE mask, not the annotation grid: the radial
            # coordinate is used against dense maps in original-frame coordinates, and Aloka's
            # resize is anisotropic, so an ellipse fitted on the 959 grid would carry that
            # anisotropy into every radius on that scanner.
            warped = warp_to_native(masks[row], (frame.width, frame.height))
            ellipse = fit_ellipse(warped)
            if not ellipse:
                rows_out.append({"row": int(row), "name": name, "drawn": False,
                                 "reason": "degenerate mask"})
                continue
            report = radius_report(ellipse, warped)
            destination = out_dir / ("%s.png" % name)
            Image.fromarray(ring_overlay(np.asarray(frame, dtype=np.uint8), ellipse)).save(
                destination)
            rows_out.append({"row": int(row), "name": name, "drawn": True,
                             "written_to": str(destination),
                             "native_size": [frame.width, frame.height],
                             "ellipse": ellipse, "radius": report})
            print("   %-34s axis_ratio=%.3f angle=%+7.1f deg  median_r=%.3f (ideal %.3f)  "
                  "within_r1=%.3f"
                  % (name, report["axis_ratio"], ellipse["angle_degrees"],
                     report["median_radius_over_mask"], report["filled_ellipse_median"],
                     report["share_within_unit_radius"]), flush=True)
        records[machine] = rows_out
        print("%-14s %d/%d drawn -> %s"
              % (machine, sum(1 for r in rows_out if r.get("drawn")), len(rows_out), out_dir),
              flush=True)

    report = {"design": __doc__, "commit": args.commit, "provenance": config.provenance(),
              "ring_scales": list(RING_SCALES), "per_scanner": args.per_scanner,
              "n_rows": int(rows.size), "overlays": records}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
