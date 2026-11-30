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

import numpy as np

from representation_analysis.biometrics.geometry.manifold_plots import (
    CohortSpec,
    ManifoldPlotter,
)
from representation_analysis.paper import COHORTS

_SLUGS = {"FETAL_PLANES": "fp", "HC18": "hc18", "UCL": "ucl", "AFRICAN": "afr"}


class ManifoldPipeline:
    """Prepare pairwise records and build cross-cohort manifold figures."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(os.environ.get("REPR_ROOT", Path(__file__).resolve().parents[1]))
        self.reference_dir = self.root / "results" / "reference"
        self.out_dir = self.root / "results" / "figures" / "cross_cohort_manifold"

    def _prepare_cohorts(self) -> tuple[list[CohortSpec], list[str], list]:
        pairwise_dir = self.out_dir / "pairwise"
        pairwise_dir.mkdir(parents=True, exist_ok=True)
        ordered_specs = [c for key in ("FETAL_PLANES", "UCL", "HC18", "AFRICAN") for c in COHORTS if c.key == key]
        cohorts: list[CohortSpec] = []
        models: list[str] = []

        for cspec in ordered_specs:
            src_path = self.reference_dir / f"pair_matrices_{cspec.key}.json"
            rec = json.loads(src_path.read_text())
            if not models:
                models = list(rec["models"])
            mat = np.asarray(rec["matrices"]["procrustes"]["raw"], dtype=float)
            pairs = {
                f"{models[i]}__{models[j]}": float(mat[i, j])
                for i in range(len(models))
                for j in range(i + 1, len(models))
            }
            slug = _SLUGS[cspec.key]
            p_json = pairwise_dir / f"{slug}.json"
            p_json.write_text(
                json.dumps(
                    {
                        "cohort": cspec.key,
                        "title": cspec.title,
                        "n_rows": cspec.n_compared,
                        "n_patients": cspec.n_patients,
                        "value_kind": "raw_procrustes",
                        "source": str(src_path),
                        "models": models,
                        "realised": {"cache": str(src_path), "rows_loaded": cspec.n_compared},
                        "pairs": {"procrustes": pairs},
                    },
                    indent=2,
                )
                + "\n"
            )
            cohorts.append(CohortSpec(slug=slug, title=cspec.title, path=p_json))
        return cohorts, models, ordered_specs

    def run(self) -> int:
        """Generate all manifold plots and print Stress-1 diagnostics."""
        t0 = time.time()
        cohorts, models, ordered_specs = self._prepare_cohorts()
        summary = ManifoldPlotter().generate_suite(
            cohorts, self.out_dir, measure="procrustes", encoders=models, formats=("png", "pdf"), seed=0
        )
        for row, cspec in zip(summary["cohorts"], ordered_specs):
            row["n_images"] = cspec.n_compared
            row["n_patients"] = cspec.n_patients
        summary["value_kind"] = "raw_procrustes"
        summary["source_matrices"] = str(self.reference_dir / "pair_matrices_*.json")
        (self.out_dir / "manifold_suite_procrustes_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        for row in summary["cohorts"]:
            print(
                f"  {row['slug']:4s}: n={row['n_images']:4d}, stress_1={row['stress_1']:.4f}, "
                f"trust={row['trustworthiness_k5']:.3f}, cont={row['continuity_k5']:.3f}"
            )
        print("  Common clades:", summary["common_cohort_clades"])
        print(f"Done in {time.time() - t0:.2f}s")
        return 0


def main() -> int:
    return ManifoldPipeline().run()


if __name__ == "__main__":
    raise SystemExit(main())
