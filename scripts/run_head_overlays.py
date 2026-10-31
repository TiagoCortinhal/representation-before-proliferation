#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Draw warped Brain masks on their native frames, N per scanner, and record their geometry.

Step A of the head-only control requires the warp to be looked at before anything is extracted
from it. Every numeric check on ``warp_to_native`` can pass while the mask sits in the wrong
place, because the warp indexes rows and columns independently: a transposed native size still
gives a plausible area, ellipse and anisotropy. So the frames are drawn and the per-frame geometry
is written beside them.

Frames are chosen deterministically -- evenly spaced through each scanner's rows in cache order --
so the same five frames come back on a rerun and a reviewer can be pointed at a specific file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.frames.head_masks import HeadMasks


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True, help="the Large-Scale_Fetal_Head_Biometry root")
    ap.add_argument("--definition", default="mask_bearing",
                    choices=("mask_bearing", "image_present"))
    ap.add_argument("--per-scanner", type=int, default=5)
    ap.add_argument("--overlays", required=True, help="directory for the PNGs")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse()
    config = Config()
    config.apply_threads()
    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    stored_of_name = dict(zip(names.tolist(), paths.tolist()))
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, annotations = heads.read(row_of_name, heads.fetal_planes_csv())
    row_sets = heads.rows(found, scanner_of_row)
    selected = row_sets["sets"][args.definition].rows

    # Evenly spaced through each scanner's rows, so the sample is reproducible and spread rather
    # than clustered at whichever patients happen to sort first.
    chosen: dict = {}
    for machine in sorted(set(scanner_of_row[selected].tolist())):
        rows = selected[scanner_of_row[selected] == machine]
        if rows.size == 0:
            continue
        step = max(rows.size // args.per_scanner, 1)
        chosen[machine] = [names[row] for row in rows[::step][: args.per_scanner].tolist()]

    records = {}
    for machine, sample in chosen.items():
        out_dir = Path(args.overlays) / machine.replace(" ", "_")
        # Resolved for the sample only: the frame list records absolute paths on the machine the
        # cohort was built on, and local_frame raises on a frame this host does not have, so
        # resolving all 12,058 would fail a five-frame check on an unrelated gap.
        local = {name: str(config.paths.local_frame(stored_of_name[name])) for name in sample}
        records[machine] = heads.overlays(sample, local, out_dir)
        drawn = sum(1 for r in records[machine] if r.get("drawn"))
        print("%-14s %d/%d drawn -> %s" % (machine, drawn, len(sample), out_dir), flush=True)
        for record in records[machine]:
            if not record.get("drawn"):
                print("   NOT DRAWN %s: %s" % (record["name"], record.get("reason")), flush=True)
                continue
            print("   %-34s native=%s area_native=%.4f area_grid=%.4f centroid=%s edge=%s"
                  % (record["name"], record["native_size"],
                     record["mask_area_share_native"], record["mask_area_share_annotation_grid"],
                     record["centroid_fraction_of_frame"], record["touches_frame_edge"]),
                  flush=True)

    report = {"design": __doc__, "commit": args.commit, "provenance": config.provenance(),
              "definition": args.definition, "per_scanner": args.per_scanner,
              "annotations_summary": {k: annotations[k] for k in
                                      ("images_in_exports", "with_brain_mask",
                                       "without_brain_mask")},
              "row_set": row_sets[args.definition], "overlays": records}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
