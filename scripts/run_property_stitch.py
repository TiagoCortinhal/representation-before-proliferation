# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Read the plane-stitching maps with scanner, operator and sub-plane probes.

Run::

    PYTHONPATH=src python scripts/run_property_stitch.py --out results/property_stitch.json

Each ordered pair's map is refitted on the restricted sample, without the catch-all ``Other``
machine (scanner chance: majority 0.486, balanced 0.333), and read by each property's own probe.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import paths
from representation_analysis.cohorts import CATCH_ALL
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import property_stitch
from representation_analysis.experiments.agreement.stitching import prepare
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource

CACHE = paths.cohort_cache("FETAL_PLANES")


def build_properties(labels, keep: np.ndarray) -> list:
    """Return the four readouts, each with the rows on which it is defined.

    Operator excludes the unlabelled catch-all bucket. Sub-plane is defined on brain frames only.
    """
    operators = [str(name) for name in labels["op_names"]]
    named_operator = labels["operator"].astype(int) != operators.index(CATCH_ALL)
    brain = labels["brain"].astype(int)

    return [
        property_stitch.Property("plane", labels["plane"].astype(int), keep),
        property_stitch.Property("sub-plane", np.where(brain < 0, 0, brain), keep & (brain >= 0)),
        property_stitch.Property("scanner", labels["machine"].astype(int), keep),
        property_stitch.Property("operator", labels["operator"].astype(int), keep & named_operator),
    ]


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=Path("results/property_stitch.json"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    add_labels_argument(parser)
    parser.add_argument(
        "--width",
        default="150",
        help="whitened PCA width of the shared space, or 'full' for no reduction",
    )
    parser.add_argument(
        "--metric",
        default="balanced",
        choices=sorted(property_stitch.METRICS),
        help="scoring metric",
    )
    parser.add_argument(
        "--givers",
        nargs="*",
        default=None,
        help="restrict the giver encoders, to split the pairs across jobs",
    )
    return parser.parse_args()


def load_properties(cache, labels_argument):
    """Load the readouts narrowed to the restricted sample."""
    labels, provenance = load_fp_labels(cache, labels_argument)
    keep = FrameSource.restricted(labels)
    narrowed = [
        property_stitch.Property(p.name, p.labels[keep], p.valid[keep])
        for p in build_properties(labels, keep)
    ]
    return narrowed, labels["patient"][keep], keep, provenance


def reduce(features: np.ndarray, width: str) -> np.ndarray:
    """Standardise for 'full', otherwise reduce and whiten to the given width."""
    if str(width).lower() == "full":
        return StandardScaler().fit_transform(features.astype(np.float64))
    return prepare(features, int(width))


def describe(properties: list, keep) -> None:
    print("restricted sample: %d of %d frames" % (keep.sum(), len(keep)))
    for prop in properties:
        print(
            "  %-10s %5d rows  %d levels  balanced chance %.4f  majority %.4f"
            % (prop.name, prop.valid.sum(), prop.levels, prop.balanced_chance, prop.majority)
        )


def score_all(
    features: dict, givers: list, properties: list, groups, probe, metric: str = "balanced"
) -> list:
    """Score every ordered pair with each property's probe."""
    scores = []
    for giver in givers:
        for receiver in features:
            if giver == receiver:
                continue
            scores.extend(
                property_stitch.score_pair(
                    giver,
                    features[giver],
                    receiver,
                    features[receiver],
                    properties,
                    groups,
                    probe,
                    metric=metric,
                )
            )
        print("  %-14s done (%d scores so far)" % (giver, len(scores)), flush=True)
    return scores


def build_report(
    probe,
    features: dict,
    keep,
    properties: list,
    scores: list,
    setting: str = "150",
    metric: str = "balanced",
) -> dict:
    width = int(next(iter(features.values())).shape[1])
    return {
        "design": __doc__,
        "probe": probe.label,
        "pca_dim": width,
        "width_setting": setting,
        "metric": metric,
        "n_frames_restricted": int(keep.sum()),
        "encoders": list(features),
        "properties": {
            p.name: {
                "levels": p.levels,
                "n_rows": int(p.valid.sum()),
                "balanced_chance": p.balanced_chance,
                "majority": p.majority,
            }
            for p in properties
        },
        "rows": [score.as_dict() for score in scores],
        "summary": property_stitch.summarise(scores),
    }


def main() -> None:
    args = parse()
    properties, groups, keep, provenance = load_properties(args.cache, args.labels)
    describe(properties, keep)

    available = [name for name in args.encoders if (args.cache / ("E_%s.npy" % name)).exists()]
    missing = sorted(set(args.encoders) - set(available))
    if missing:
        print("not cached, skipped: %s" % ", ".join(missing))

    features = {
        name: reduce(np.load(args.cache / ("E_%s.npy" % name))[keep], args.width)
        for name in available
    }
    print(
        "prepared %d encoders at width %d" % (len(features), next(iter(features.values())).shape[1])
    )

    probe = ProbeSuite()
    scores = score_all(
        features, args.givers or available, properties, groups, probe, metric=args.metric
    )

    report = build_report(probe, features, keep, properties, scores, args.width, metric=args.metric)
    args.out.write_text(json.dumps(report, indent=1))
    print("\n" + json.dumps(report["summary"], indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
