# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Linear-probe decodability of plane, scanner and operator from frozen features."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ...registry import analyses, Analysis, Requirements
from ...config import Config, CATCH_ALL
from ...encoders import registry
from ...inputs import FrameSource
from ...measures import ProbeSuite

WITHIN = "operator_within_one_machine"
TARGETS = ("plane", "machine", "operator")


@analyses.register()
class Decodability(Analysis):
    """Linear-probe decodability of plane, scanner and operator from frozen features.

    One pooled out-of-fold balanced accuracy per model and target, over patient-grouped folds,
    with the catch-all 'Other' scanner dropped. Operators are nested in scanners (Op. 1 and Op. 2
    only on the Voluson E6, Op. 3 only on the Aloka), so an extra row decodes the operator within
    the busiest scanner.
    """

    name = "decodability"
    design = (
        "Linear-probe decodability of plane, scanner and operator from frozen features. "
        "One pooled out-of-fold balanced accuracy per model and target, over patient-grouped folds, "
        "with the catch-all Other scanner dropped. Operators are nested in scanners, "
        "so an extra row decodes the operator within the busiest scanner."
    )
    requires = Requirements(
        columns=("machine", "operator", "train"),
        min_encoders=1,
        description="reads machine, operator and train split; pairwise across targets needs 1 encoder"
    )

    def __init__(self, config: Config | None = None) -> None:
        super().__init__(config)
        self.probe = ProbeSuite(config)

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--cache", type=Path,
                            help="Cache directory (default: cohort's text-filled cache)")
        parser.add_argument("--labels", type=Path,
                            help="Labels file path (default: cohort's default)")
        parser.add_argument("--encoders", nargs="*",
                            help="Encoder names (default: paper audit set)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def _chance_levels(self, values: np.ndarray) -> dict:
        present, counts = np.unique(values, return_counts=True)
        return {
            "classes": int(len(present)),
            "majority_share": float(counts.max() / counts.sum()),
            "balanced": float(1.0 / len(present)),
            "counts": {str(name): int(count) for name, count in zip(present, counts)},
        }

    def _decode(self, features: np.ndarray, target: np.ndarray, patient: np.ndarray) -> dict:
        predicted = self.probe.out_of_fold(features, target, patient)
        return {
            "balanced": ProbeSuite.balanced_accuracy(target, predicted),
            "top_one": float(np.mean(predicted == target)),
        }

    def run(self, labels, features: dict, encoders: list) -> dict:
        patient = np.asarray(labels.patient).astype(str)
        targets = {name: np.asarray(getattr(labels, name)).astype(int) for name in TARGETS}

        # Find busiest machine for within-machine operator
        busiest = int(np.bincount(targets["machine"]).argmax())
        inside = targets["machine"] == busiest

        per_encoder = {}
        for name in encoders:
            started = time.time()
            feat = features[name]
            row = {
                target: self._decode(feat, values, patient) for target, values in targets.items()
            }
            row[WITHIN] = self._decode(feat[inside], targets["operator"][inside], patient[inside])
            per_encoder[name] = row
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

        chance = {name: self._chance_levels(values) for name, values in targets.items()}

        return {
            "n_frames": labels.n_frames,
            "chance": chance,
            "summary": summary,
            "per_encoder": per_encoder,
        }


def _run_legacy(
    cache: Path,
    labels_path: Path | None,
    encoders: list[str] | None,
    out: Path,
) -> None:
    """Legacy script shim - maintained for compatibility."""
    from ...cohorts.labels.fp_labels import load_fp_labels

    config = Config()
    _, provenance = load_fp_labels(cache, labels_path)

    labels_obj = FrameSource(config).cohort("FETAL_PLANES", labels_path=labels_path, include_catch_all=False)
    encoders = encoders or list(registry.PAPER_AUDIT)
    encoders = FrameSource.available(cache, encoders)

    features = {}
    for name in encoders:
        features[name] = np.load(cache / f"E_{name}.npy")[labels_obj.keep].astype(np.float32)

    analysis = Decodability(config)
    result = analysis.execute(labels_obj, features, encoders)
    result.payload["cache"] = str(cache)
    result.payload["labels"] = provenance
    result.payload["probe"] = ProbeSuite(config).label
    result.write(out)
    print("wrote %s" % out)