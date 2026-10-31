#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Map the Alzubaidi head annotations onto the cohort and write both row sets. CPU only.

Argument parsing, I/O and nothing else. The row indices are written only when ``--rows`` names a
destination, and the destination has to say which definition it holds, because the two differ by
40 rows and a file called ``block_m_rows.npy`` has already meant the wrong one once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.frames.head_masks import HeadMasks
from representation_analysis.measures import Resampler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True,
                    help="the Large-Scale_Fetal_Head_Biometry directory")
    ap.add_argument("--rows", default=None,
                    help="where to write the row indices; the chosen definition is appended "
                         "to the stem so the two sets cannot be confused on disk")
    ap.add_argument("--definition", default="mask_bearing",
                    choices=("mask_bearing", "image_present", "both"))
    ap.add_argument("--commit", default="", help="the commit this run was produced from")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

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
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    metadata = heads.fetal_planes_csv()
    found, annotations = heads.read(row_of_name, metadata)
    rows = heads.rows(found, scanner_of_row)
    sets = rows.pop("sets")

    report = {"design": HeadMasks.__doc__, "commit": args.commit,
              "provenance": config.provenance(),
              "annotation_source": {
                  "citation": "Alzubaidi et al., Data in Brief 51 (2023) 109708, "
                              "doi:10.1016/j.dib.2023.109708",
                  "licence": "CC BY 4.0",
                  "note": "A re-annotation of frames this project already embeds, not an "
                          "independent cohort."},
              "cohort": {"cache": config.paths.label(cache),
                         "cache_rows": int(len(names)),
                         "duplicate_names": int(len(names) - len(set(names.tolist()))),
                         "scanners_in_cache": sorted(set(scanner_of_row.tolist()))},
              "annotations": annotations, "row_sets": rows}

    chosen = ("mask_bearing", "image_present") if args.definition == "both" else (args.definition,)
    report["row_set_used"] = list(chosen)
    for definition in chosen:
        selected = sets[definition].rows
        if args.rows:
            destination = Path(args.rows)
            destination = destination.with_name("%s_%s.npy" % (destination.stem, definition))
            np.save(destination, selected)
            report["row_sets"][definition]["written_to"] = str(destination)
        report[definition] = {
            "silhouette_probe": heads.silhouette_probe(found, selected,
                                                       Resampler(config.probes.jackknife_groups,
                                                                 config.probes.seed)),
            "m4_floors": heads.floors(found, selected)}
    report["grid_question"] = heads.geometry(found)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % out)
    for definition in ("image_present", "mask_bearing"):
        row = report["row_sets"][definition]
        print("  %-14s %5d rows  %s" % (definition, row["n"], row["by_scanner"]))
    print("  maskless in image_present  %d  %s"
          % (report["row_sets"]["maskless_rows_in_image_present"]["n"],
             report["row_sets"]["maskless_rows_in_image_present"]["by_scanner"]))


if __name__ == "__main__":
    main()
