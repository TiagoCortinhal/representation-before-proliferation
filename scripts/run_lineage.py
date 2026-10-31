#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every mean over model pairs, with and without the seven pairs that share weights or a recipe.

Run::

    PYTHONPATH=src:scripts python scripts/run_lineage.py \\
        --results results --lineage configs/lineage.yaml --out results/lineage.json

Three models descend from SAM, three from DINOv2 and FetalCLIP from a CLIP checkpoint, so seven of
the 120 unordered pairs are not independent. The paper bounds the change from removing them at
0.004. Per-pair values are re-read from the result files, and the pairs, with the basis for each,
are listed in ``configs/lineage.yaml``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from representation_analysis.experiments.agreement import lineage


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, default=Path("configs/lineage.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def report(args: argparse.Namespace) -> dict:
    """Build the sweep, the groupings without lineage pairs, and the removed pairs."""
    pairs = lineage.load_lineage(args.lineage)
    swept = lineage.sweep(args.results, pairs)
    return {
        "design": __doc__,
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
