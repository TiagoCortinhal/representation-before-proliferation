#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Pairwise representation similarity and permutation calibration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from representation_analysis import Config, ReleaseSpace
from representation_analysis.paper import (
    COHORTS,
    MODEL_NAMES,
    RANDOM_INIT_MODELS,
    MetricRegistry,
    PermutationCalibrator,
    ResultsLoader,
    default_metric_registry,
)


def compute_pairwise_measures(
    spaces: dict[str, np.ndarray],
    k_nn: int,
    draws: int = 2000,
    seed: int = 0,
    registry: MetricRegistry | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute raw and permutation-calibrated pairwise similarities."""
    reg = registry or default_metric_registry()
    cal = PermutationCalibrator(draws=draws, seed=seed)
    models = sorted(spaces.keys())
    metric_names = list(reg.names)
    out: dict[str, dict[str, dict[str, float]]] = {m: {} for m in metric_names}
    for mname in metric_names:
        metric = reg.get(mname)
        kwargs = {"k": k_nn} if mname in ("mutual_knn", "cknna") else {}
        for i in range(len(models)):
            ei = models[i]
            for j in range(i + 1, len(models)):
                ej = models[j]
                out[mname][f"{ei}|{ej}"] = cal.calibrate(metric, spaces[ei], spaces[ej], **kwargs)
    return out


def summarize_reference(reference_dir: Path) -> dict[str, object]:
    """Load pairwise similarity and within-plane summaries from `results/reference/`."""
    loader = ResultsLoader(reference_dir)
    within = json.loads((reference_dir / "within_plane_all.json").read_text())
    return {
        "models": list(MODEL_NAMES),
        "random_init_models": list(RANDOM_INIT_MODELS),
        "cohorts": [c.__dict__ for c in COHORTS],
        "calibration_summary": loader.calibration_summary(),
        "pretraining_contrasts": loader.pretraining_contrasts(),
        "within_plane_keys": sorted(within.keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Summarize records under results/reference/.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = Path(os.environ.get("REPR_ROOT", Path(__file__).resolve().parents[1]))
    reference_dir = root / "results" / "reference"
    if args.summarize_only or not (root / "data" / "embeddings").exists():
        summary = summarize_reference(reference_dir)
        print(json.dumps(summary, indent=2))
        if args.out is not None:
            args.out.write_text(json.dumps(summary, indent=2) + "\n")
        return 0

    _ = Config()
    _ = ReleaseSpace
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
