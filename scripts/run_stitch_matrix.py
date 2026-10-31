#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""All-pairs stitching retention matrix for plane classification.

Run::

    PYTHONPATH=src:scripts python scripts/run_stitch_matrix.py \\
        --out results/stitch_matrix.json

n = 12,058 with the catch-all machine dropped. Retention is stitched accuracy over the target's
own accuracy. Within-group and across-group means are reported for three groupings
(architecture, objective, pretraining domain).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.cohorts import CATCH_ALL
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import stitching
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.agreement.stitching import Stitching


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--width", type=int, default=stitching.WIDTH)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--include-catch-all",
        action="store_true",
        help="keep the 342 '%s'-machine frames" % CATCH_ALL,
    )
    add_labels_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse()
    labels, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(labels, args.include_catch_all)
    plane = labels["plane"][keep].astype(int)
    patient = np.asarray(labels["patient"])[keep].astype(str)

    encoders = FrameSource.available(args.cache, args.encoders)
    missing = [name for name in args.encoders if name not in encoders]
    print(
        "%d encoders | %d of %d frames (catch-all %s) | width %d"
        % (
            len(encoders),
            keep.sum(),
            len(keep),
            "kept" if args.include_catch_all else "dropped",
            args.width,
        ),
        flush=True,
    )
    if missing:
        print(
            "  not in this cache, excluded and named in the output: %s" % ", ".join(missing),
            flush=True,
        )

    spaces = Stitching().load_spaces(args.cache, encoders, keep, args.width)
    matrix = stitching.MatrixBuilder(spaces, plane, patient).run()

    report = matrix.as_json()
    report["cache"] = str(args.cache)
    report["labels"] = provenance
    report["encoders_absent"] = missing
    report["groupings"] = stitching.all_groupings(matrix)

    args.out.write_text(json.dumps(report, indent=1))
    summary = report["summary"]
    print("\nmean retention (target-normalised)  %.4f" % summary["mean_retention"])
    print(
        "more accurate -> less accurate       %.4f  (%d pairs)"
        % (summary["more_into_less_accurate"], summary["n_more_into_less"])
    )
    print(
        "less accurate -> more accurate       %.4f  (%d pairs)"
        % (summary["less_into_more_accurate"], summary["n_less_into_more"])
    )
    print(
        "pairs with retention above 1         %d  (max %.4f)"
        % (summary["pairs_above_one"], summary["max_retention"])
    )
    for name, block in report["groupings"].items():
        print(
            "%-14s within %.4f (n=%d) | across %.4f (n=%d) | diff %+.4f"
            % (
                name,
                block["mean_within_group"],
                block["n_within"],
                block["mean_across_group"],
                block["n_across"],
                block["difference_within_minus_across"],
            )
        )
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
