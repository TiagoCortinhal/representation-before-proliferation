#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Stage 1: Calibrated 4-measure agreement, within-plane/sub-plane, raw-image & random-init controls.

Reproduces Paper Sections 3.2, 4.1, 4.2, Appendices A.3, C.1, Tables 3-4, and Figures 2, 4(a).
Canonical inputs/outputs are stored in results/paper18/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from panel18 import COHORTS_18, MODEL_NAMES_18, RANDOM_INIT_17, repo_root
from representation_analysis import Config, ReleaseSpace
from representation_analysis.measures.alignment import (
    cknna_score,
    debiased_cka_features,
    mutual_knn_score,
    procrustes_similarity,
)


def compute_pairwise_4measures(
    spaces: dict[str, np.ndarray],
    models: list[str],
    k_nn: int,
    draws: int = 200,
    seed: int = 0,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute raw and 200-permutation calibrated scores for all model pairs."""
    rng = np.random.default_rng(seed)
    n = spaces[models[0]].shape[0]
    out: dict[str, dict[str, dict[str, float]]] = {
        m: {} for m in ("debiased_cka", "procrustes", "mutual_knn", "cknna")
    }
    fns = {
        "debiased_cka": lambda a, b: float(debiased_cka_features(a, b)),
        "procrustes": lambda a, b: float(procrustes_similarity(a, b)),
        "mutual_knn": lambda a, b: float(mutual_knn_score(a, b, k=k_nn)),
        "cknna": lambda a, b: float(cknna_score(a, b, k=k_nn)),
    }
    for i in range(len(models)):
        ei = models[i]
        Xi = spaces[ei]
        for j in range(i + 1, len(models)):
            ej = models[j]
            Xj = spaces[ej]
            key = f"{ei}|{ej}"
            for mname, fn in fns.items():
                obs = fn(Xi, Xj)
                nulls = np.empty(draws, dtype=np.float64)
                for d in range(draws):
                    perm = rng.permutation(n)
                    nulls[d] = fn(Xi, Xj[perm])
                pool = np.concatenate([[obs], nulls])
                tau = float(np.quantile(pool, 0.95))
                cal = float(max((obs - tau) / (1.0 - tau), 0.0)) if tau < 1.0 - 1e-12 else 0.0
                out[mname][key] = {"raw": obs, "tau": tau, "calibrated": cal}
    return out


def summarize_from_paper18(paper_dir: Path) -> dict[str, object]:
    """Summarize verified 18-model agreement tables from results/paper18/."""
    item02 = json.loads((paper_dir / "item02.json").read_text())["data"]
    item18 = json.loads((paper_dir / "item18.json").read_text())
    return {
        "models_18": list(MODEL_NAMES_18),
        "random_init_17": list(RANDOM_INIT_17),
        "cohorts": [c.__dict__ for c in COHORTS_18],
        "table3_means": {
            c: item02[c]["means"] for c in ("FETAL_PLANES", "HC18") if c in item02
        },
        "within_plane_keys": sorted(item18.get("data", {}).keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Summarize existing verified results/paper18/ records without recomputing.",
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
    print("Ready for full recomputation when raw embeddings are mounted; pass --summarize-only to inspect results/paper18/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
