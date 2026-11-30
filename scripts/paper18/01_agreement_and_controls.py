#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Pairwise representation similarity and permutation calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from panel18 import COHORTS_18, MODEL_NAMES_18, RANDOM_INIT_17, repo_root
from representation_analysis import Config, ReleaseSpace
from representation_analysis.paper import (
    MetricRegistry,
    PaperResultsLoader,
    PermutationCalibrator,
    default_metric_registry,
)


def compute_pairwise_4measures(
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
    metric_names = [m for m in reg.names if m in ("deconfounded_cka", "debiased_cka", "procrustes", "mutual_knn", "cknna")]
    out: dict[str, dict[str, dict[str, float]]] = {m: {} for m in metric_names}
    for mname in metric_names:
        metric = reg.get(mname)
        kwargs = {"k": k_nn} if mname in ("mutual_knn", "cknna") else {}
        for i in range(len(models)):
            ei = models[i]
            for j in range(i + 1, len(models)):
                ej = models[j]
                res = cal.calibrate(metric, spaces[ei], spaces[ej], **kwargs)
                out[mname][f"{ei}|{ej}"] = res
    return out


def summarize_from_paper18(paper_dir: Path) -> dict[str, object]:
    """Load pairwise similarity and within-plane summaries from `results/paper18/`."""
    loader = PaperResultsLoader(paper_dir)
    within = json.loads((paper_dir / "within_plane_all.json").read_text())
    return {
        "models_18": list(MODEL_NAMES_18),
        "random_init_17": list(RANDOM_INIT_17),
        "cohorts": [c.__dict__ for c in COHORTS_18],
        "calibration_summary": loader.calibration_summary(),
        "pretraining_contrasts": loader.pretraining_contrasts(),
        "within_plane_keys": sorted(within.keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Summarize existing results under results/paper18/.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    paper_dir = repo_root() / "results" / "paper18"
    if args.summarize_only or not (repo_root() / "data" / "embeddings").exists():
        summary = summarize_from_paper18(paper_dir)
        print(json.dumps(summary, indent=2))
        if args.out is not None:
            args.out.write_text(json.dumps(summary, indent=2) + "\n")
        return 0

    _ = Config()
    _ = ReleaseSpace
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
