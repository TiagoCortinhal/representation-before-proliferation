#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every mean over model pairs, with and without the seven pairs that share weights or a recipe.

Backs the sentence "Removing the seven pairs that share initial weights or a training recipe
changes no mean over all pairs by more than 0.004." Three models descend from SAM, three from DINOv2
and FetalCLIP from a CLIP checkpoint, so seven of the 120 unordered pairs are not two independent
draws, and every pair mean the paper prints has to survive their removal.

Reads only ``results/``: every pair-level quantity is already stored per pair, so this is a
re-reading and not a rerun. The pairs themselves are in ``configs/lineage.yaml`` with the basis for
each, because the model cards record a checkpoint's digest but not what it was initialised from.

Run::

    PYTHONPATH=src:scripts python scripts/run_lineage.py \\
        --results results --lineage configs/lineage.yaml --out results/lineage.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from representation_analysis.legacy import environment
from representation_analysis.legacy.experiments import lineage


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, default=Path("configs/lineage.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def report(args: argparse.Namespace) -> dict:
    """The sweep, the information-only groupings, and the pairs it removed."""
    pairs = lineage.load_lineage(args.lineage)
    swept = lineage.sweep(args.results, pairs)
    return {
        "design": __doc__,
        "provenance": {"environment": environment.describe()},
        "results_read": str(args.results),
        "lineage_config": str(args.lineage),
        "lineage_pairs": {" | ".join(sorted(pair)): basis for pair, basis in pairs.items()},
        "n_lineage_pairs": len(pairs),
        **swept,
        "groupings_without_lineage_directed": lineage.groupings_without_lineage(
            args.results, pairs
        ),
    }


def main() -> None:
    args = parse()
    body = report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(body, indent=1, default=str))
    print("wrote %s" % args.out, flush=True)
    print(
        "%d statistics | largest absolute change %.4f in %r | bound %.3f | within: %s"
        % (
            body["n_statistics"],
            body["largest_absolute_change"],
            body["largest_absolute_change_in"],
            body["bound_the_paper_claims"],
            body["every_statistic_within_the_bound"],
        ),
        flush=True,
    )
    for label, entry in sorted(
        body["per_statistic"].items(), key=lambda i: -i[1]["absolute_change"]
    ):
        print(
            "  %-40s %.4f -> %.4f  (%+.4f)  %d -> %d pairs"
            % (
                label[:40],
                entry["value_all_pairs"],
                entry["value_without_lineage"],
                entry["change"],
                entry["n_pairs_all"],
                entry["n_pairs_without_lineage"],
            )
        )


if __name__ == "__main__":
    main()
