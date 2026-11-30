#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Load reference result records and compute summary tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .models import COHORTS, ModelRegistry, default_model_registry

_ContrastFn = Callable[[str, str], bool]


class ResultsLoader:
    """Accessor for reference result records under `results/reference/`."""

    def __init__(
        self,
        results_dir: Path,
        model_registry: ModelRegistry | None = None,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.model_registry = model_registry or default_model_registry()

    def load_json(self, filename: str) -> dict[str, Any]:
        """Load a JSON record from `results_dir`."""
        return json.loads((self.results_dir / filename).read_text())

    def _contrast_predicates(self) -> dict[str, tuple[_ContrastFn, _ContrastFn]]:
        us_domains = {"ultrasound", "fetal-ultrasound"}
        nb_domains = {"natural", "biomedical"}
        reg = self.model_registry
        return {
            "same_objective": (
                lambda a, b: reg.get(a).objective == reg.get(b).objective,
                lambda a, b: reg.get(a).objective != reg.get(b).objective,
            ),
            "same_data": (
                lambda a, b: reg.get(a).domain == reg.get(b).domain,
                lambda a, b: reg.get(a).domain != reg.get(b).domain,
            ),
            "us_vs_nat_bio": (
                lambda a, b: reg.get(a).domain in us_domains and reg.get(b).domain in us_domains,
                lambda a, b: reg.get(a).domain in nb_domains and reg.get(b).domain in nb_domains,
            ),
        }

    @staticmethod
    def _contrast_stats(
        mat: np.ndarray,
        models: list[str],
        ing: _ContrastFn,
        ref: _ContrastFn,
        draws: list[np.ndarray],
    ) -> dict[str, Any]:
        n = len(models)
        fg = [mat[i, j] for i in range(n) for j in range(i + 1, n) if ing(models[i], models[j])]
        fr = [mat[i, j] for i in range(n) for j in range(i + 1, n) if ref(models[i], models[j])]
        bs = []
        for d in draws:
            pairs = [(d[a], d[b]) for a in range(len(d)) for b in range(a + 1, len(d)) if d[a] != d[b]]
            g = [mat[i, j] for i, j in pairs if ing(models[i], models[j])]
            r = [mat[i, j] for i, j in pairs if ref(models[i], models[j])]
            if g and r:
                bs.append(float(np.mean(g) - np.mean(r)))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {
            "same": float(np.mean(fg)),
            "different": float(np.mean(fr)),
            "difference": float(np.mean(fg) - np.mean(fr)),
            "ci95_models": [float(lo), float(hi)],
        }

    def pretraining_contrasts(
        self,
        *,
        measure: str = "procrustes",
        bootstrap_draws: int = 2000,
        seed: int = 0,
    ) -> dict[str, dict[str, Any]]:
        """Reproduce group contrasts across cohorts with model-level bootstrap CIs."""
        rng = np.random.default_rng(seed)
        m = len(self.model_registry.names)
        draws = [rng.integers(0, m, m) for _ in range(bootstrap_draws)]
        predicates = self._contrast_predicates()

        out: dict[str, dict[str, Any]] = {}
        for c in COHORTS:
            rec = self.load_json(f"pair_matrices_{c.key}.json")
            mat = np.asarray(rec["matrices"][measure]["calibrated"], dtype=float)
            out[c.key] = {
                cname: self._contrast_stats(mat, rec["models"], ing, ref, draws)
                for cname, (ing, ref) in predicates.items()
            }
        return out

    def calibration_summary(self) -> dict[str, dict[str, dict[str, float]]]:
        """Reproduce mean similarity before and after permutation calibration."""
        out: dict[str, dict[str, dict[str, float]]] = {}
        for cohort in ("FETAL_PLANES", "HC18"):
            rec = self.load_json(f"pair_matrices_{cohort}.json")
            dec = self.load_json(f"deconfounded_cka_{cohort}.json")["matrices_18"]["values"]
            iu = np.triu_indices(len(rec["models"]), 1)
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
