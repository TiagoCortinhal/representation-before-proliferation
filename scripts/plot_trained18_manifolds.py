#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Generate cross-cohort MDS, DISTATIS consensus, and Shepard manifold figures."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from representation_analysis.biometrics.geometry.manifold_plots import (
    CohortSpec,
    generate_manifold_suite,
)
from representation_analysis.paper import COHORTS_18

ROOT = Path(os.environ.get("REFACTOR_ROOT", Path(__file__).resolve().parents[1]))
PAPER18_DIR = ROOT / "results" / "paper18"
OUT_DIR = ROOT / "results" / "figures" / "cross_cohort_manifold"

_SLUGS = {"FETAL_PLANES": "fp", "HC18": "hc18", "UCL": "ucl", "AFRICAN": "afr"}


def main() -> int:
    t0 = time.time()
    pairwise_dir = OUT_DIR / "pairwise"
    pairwise_dir.mkdir(parents=True, exist_ok=True)
    cohorts: list[CohortSpec] = []
    models18: list[str] = []

    ordered_specs = [c for key in ("FETAL_PLANES", "UCL", "HC18", "AFRICAN") for c in COHORTS_18 if c.key == key]
    for cspec in ordered_specs:
        src_path = PAPER18_DIR / f"p18_pair_matrices_wholeview_{cspec.key}.json"
        rec = json.loads(src_path.read_text())
        if not models18:
            models18 = list(rec["models"])
        mat = np.asarray(rec["matrices"]["procrustes"]["raw"], dtype=float)
        pairs: dict[str, float] = {}
        for i in range(len(models18)):
            for j in range(i + 1, len(models18)):
                pairs[f"{models18[i]}__{models18[j]}"] = float(mat[i, j])
        slug = _SLUGS[cspec.key]
        p_json = pairwise_dir / f"trained18_{slug}.json"
        p_json.write_text(
            json.dumps(
                {
                    "cohort": cspec.key,
                    "title": cspec.title,
                    "n_rows": cspec.n_compared,
                    "n_patients": cspec.n_patients,
                    "value_kind": "raw_procrustes",
                    "source": str(src_path),
                    "models": models18,
                    "realised": {"cache": str(src_path), "rows_loaded": cspec.n_compared},
                    "pairs": {"procrustes": pairs},
                },
                indent=2,
            )
            + "\n"
        )
        cohorts.append(CohortSpec(slug=slug, title=cspec.title, path=p_json))

    summary = generate_manifold_suite(
        cohorts,
        OUT_DIR,
        measure="procrustes",
        encoders=models18,
        formats=("png", "pdf"),
        seed=0,
    )
    for row, cspec in zip(summary["cohorts"], ordered_specs):
        row["n_images"] = cspec.n_compared
        row["n_patients"] = cspec.n_patients
    summary["value_kind"] = "raw_procrustes"
    summary["source_matrices"] = str(PAPER18_DIR / "p18_pair_matrices_wholeview_*.json")
    (OUT_DIR / "manifold_suite_procrustes_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    for row in summary["cohorts"]:
        print(
            f"  {row['slug']:4s}: n={row['n_images']:4d}, stress_1={row['stress_1']:.4f}, "
            f"trust={row['trustworthiness_k5']:.3f}, cont={row['continuity_k5']:.3f}"
        )
    print("  Common clades:", summary["common_cohort_clades"])
    print(f"Done in {time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
