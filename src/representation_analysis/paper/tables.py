#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Load paper18 records and compute summary tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .models import COHORTS_18, ModelRegistry, default_model_registry


class PaperResultsLoader:
    """Clean accessor for the canonical paper18 JSON records."""

    def __init__(
        self,
        paper_dir: Path,
        model_registry: ModelRegistry | None = None,
    ) -> None:
        self.paper_dir = Path(paper_dir)
        self.model_registry = model_registry or default_model_registry()

    def load_json(self, filename: str) -> dict[str, Any]:
        """Load a JSON record from `results/paper18/`."""
        return json.loads((self.paper_dir / filename).read_text())

    def pretraining_contrasts(
        self,
        *,
        measure: str = "procrustes",
        bootstrap_draws: int = 2000,
        seed: int = 0,
    ) -> dict[str, dict[str, Any]]:
        """Reproduce Tables 3 and 4 across all cohorts with model-level bootstrap CIs."""
        us_domains = {"ultrasound", "fetal-ultrasound"}
        nb_domains = {"natural", "biomedical"}
        rng = np.random.default_rng(seed)
        draws = [rng.integers(0, len(self.model_registry.names), len(self.model_registry.names)) for _ in range(bootstrap_draws)]

        out: dict[str, dict[str, Any]] = {}
        for c in COHORTS_18:
            rec = self.load_json(f"p18_pair_matrices_wholeview_{c.key}.json")
            models = rec["models"]
            mat = np.asarray(rec["matrices"][measure]["calibrated"], dtype=float)
            contrasts = {
                "same_objective": (
                    lambda a, b: self.model_registry.get(a).objective == self.model_registry.get(b).objective,
                    lambda a, b: self.model_registry.get(a).objective != self.model_registry.get(b).objective,
                ),
                "same_data": (
                    lambda a, b: self.model_registry.get(a).domain == self.model_registry.get(b).domain,
                    lambda a, b: self.model_registry.get(a).domain != self.model_registry.get(b).domain,
                ),
                "us_vs_nat_bio": (
                    lambda a, b: self.model_registry.get(a).domain in us_domains and self.model_registry.get(b).domain in us_domains,
                    lambda a, b: self.model_registry.get(a).domain in nb_domains and self.model_registry.get(b).domain in nb_domains,
                ),
            }
            out[c.key] = {}
            for cname, (ing, ref) in contrasts.items():
                fg = [mat[i, j] for i in range(len(models)) for j in range(i + 1, len(models)) if ing(models[i], models[j])]
                fr = [mat[i, j] for i in range(len(models)) for j in range(i + 1, len(models)) if ref(models[i], models[j])]
                obs = float(np.mean(fg) - np.mean(fr))
                bs = []
                for d in draws:
                    pairs = [(d[a], d[b]) for a in range(len(d)) for b in range(a + 1, len(d)) if d[a] != d[b]]
                    g = [mat[i, j] for i, j in pairs if ing(models[i], models[j])]
                    r = [mat[i, j] for i, j in pairs if ref(models[i], models[j])]
                    if g and r:
                        bs.append(float(np.mean(g) - np.mean(r)))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out[c.key][cname] = {
                    "same": float(np.mean(fg)),
                    "different": float(np.mean(fr)),
                    "difference": obs,
                    "ci95_models": [float(lo), float(hi)],
                }
        return out

    def calibration_summary(self) -> dict[str, dict[str, dict[str, float]]]:
        """Reproduce Table 5 (mean similarity before and after calibration)."""
        out: dict[str, dict[str, dict[str, float]]] = {}
        for cohort in ("FETAL_PLANES", "HC18"):
            rec = self.load_json(f"p18_pair_matrices_wholeview_{cohort}.json")
            dec = self.load_json(f"p18_deconf_wholeview_{cohort}.json")["matrices_18"]["values"]
            iu = np.triu_indices(18, 1)
            out[cohort] = {
                "deconfounded_cka": {
                    "before": float(np.mean(np.asarray(dec["dcka_debiased_raw"])[iu])),
                    "after": float(np.mean(np.asarray(dec["dcka_debiased_calibrated"])[iu])),
                }
            }
            for m in ("debiased_cka", "procrustes", "mutual_knn", "cknna"):
                out[cohort][m] = {
                    "before": float(np.mean(np.asarray(rec["matrices"][m]["raw"])[iu])),
                    "after": float(np.mean(np.asarray(rec["matrices"][m]["calibrated"])[iu])),
                }
        return out
