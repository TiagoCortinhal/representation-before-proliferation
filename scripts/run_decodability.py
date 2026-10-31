#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Linear-probe decodability of plane, scanner and operator from frozen features.

Run::

    PYTHONPATH=src:scripts python scripts/run_decodability.py \\
        --cache fp_emb_notext --labels fp_emb --out results/decodability.json

One pooled out-of-fold balanced accuracy per model and target, over patient-grouped folds, with
the catch-all ``Other`` scanner dropped. Operators are nested in scanners (Op. 1 and Op. 2 only on
the Voluson E6, Op. 3 only on the Aloka), so an extra row decodes the operator within the busiest
scanner.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource

TARGETS = ("plane", "machine", "operator")
WITHIN = "operator_within_one_machine"


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def chance_levels(values: np.ndarray) -> dict:
    present, counts = np.unique(values, return_counts=True)
    return {
        "classes": int(len(present)),
        "majority_share": float(counts.max() / counts.sum()),
        "balanced": float(1.0 / len(present)),
        "counts": {str(name): int(count) for name, count in zip(present, counts)},
    }


def decode(
    probe: ProbeSuite, features: np.ndarray, target: np.ndarray, patient: np.ndarray
) -> dict:
    predicted = probe.out_of_fold(features, target, patient)
    return {
        "balanced": ProbeSuite.balanced_accuracy(target, predicted),
        "top_one": float(np.mean(predicted == target)),
    }


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored, False)
    patient = np.asarray(stored["patient"])[keep].astype(str)
    targets = {name: stored[name][keep].astype(int) for name in TARGETS}
    busiest = int(np.bincount(targets["machine"]).argmax())
    inside = targets["machine"] == busiest
    probe = ProbeSuite()

    encoders = FrameSource.available(args.cache, args.encoders)
    print("%d encoders | %d frames" % (len(encoders), keep.sum()), flush=True)
    per_encoder = {}
    for name in encoders:
        started = time.time()
        features = np.load(args.cache / ("E_%s.npy" % name))[keep].astype(np.float32)
        row = {
            target: decode(probe, features, values, patient) for target, values in targets.items()
        }
        row[WITHIN] = decode(probe, features[inside], targets["operator"][inside], patient[inside])
        per_encoder[name] = row
        del features
        print(
            "    %-14s plane %.4f  machine %.4f  operator %.4f  (%.0f s)"
            % (
                name,
                row["plane"]["balanced"],
                row["machine"]["balanced"],
                row["operator"]["balanced"],
                time.time() - started,
            ),
            flush=True,
        )

    def pooled(key: str, metric: str = "balanced") -> float:
        return float(np.mean([row[key][metric] for row in per_encoder.values()]))

    summary: dict = {
        key: {"balanced": pooled(key), "top_one": pooled(key, "top_one")}
        for key in [*TARGETS, WITHIN]
    }
    summary["machine_exceeds_plane"] = int(
        sum(row["machine"]["balanced"] > row["plane"]["balanced"] for row in per_encoder.values())
    )
    summary["n_encoders"] = len(per_encoder)

    result = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "probe": probe.label,
        "n_frames": int(keep.sum()),
        "chance": {name: chance_levels(values) for name, values in targets.items()},
        "summary": summary,
        "per_encoder": per_encoder,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
