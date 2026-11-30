#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Place any candidate model among the released reference models using its embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from representation_analysis.measures.alignment.calibration import centred_gram

from .metrics import (
    DeconfoundedCKAMetric,
    MetricRegistry,
    PermutationCalibrator,
    default_metric_registry,
)
from .models import ModelRegistry, default_model_registry


class ModelPlacer:
    """Project candidate embeddings and compute calibrated agreement against reference models."""

    def __init__(
        self,
        bundle_dir: Path,
        cohort: str,
        *,
        model_registry: ModelRegistry | None = None,
        metric_registry: MetricRegistry | None = None,
        calibrator: PermutationCalibrator | None = None,
        pc_width: int = 150,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.cohort = str(cohort)
        self.cohort_dir = self.bundle_dir / self.cohort
        self.model_registry = model_registry or default_model_registry()
        self.neighbourhood = json.loads((self.cohort_dir / "neighbourhood.json").read_text())
        self.selection = np.load(self.cohort_dir / "selection.npy")
        self.deconf_path = self.cohort_dir / "deconf_input150.npy"
        self.has_deconf = self.deconf_path.exists()
        self.metric_registry = metric_registry or default_metric_registry(
            include_deconfounded=self.has_deconf
        )
        self.calibrator = calibrator or PermutationCalibrator(
            draws=int(self.neighbourhood["calibration_draws_K"]),
            alpha=float(self.neighbourhood["alpha"]),
            seed=0,
        )
        self.pc_width = int(pc_width)

    def project_150(self, embeddings: np.ndarray) -> np.ndarray:
        """Select one-per-patient rows (if full-cohort), standardise, and take 150 PCs."""
        n_list = int(self.neighbourhood["n_list"])
        n_sel = int(self.neighbourhood["n_selected"])
        arr = np.asarray(embeddings, dtype=np.float64)
        if arr.shape[0] == n_list:
            arr = arr[self.selection]
        elif arr.shape[0] != n_sel:
            raise ValueError(
                f"Expected {n_list} (full) or {n_sel} (selected) rows for {self.cohort}, got {arr.shape[0]}"
            )
        mu = arr.mean(axis=0, keepdims=True)
        sd = arr.std(axis=0, ddof=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        z = (arr - mu) / sd
        n_comp = min(self.pc_width, z.shape[0], z.shape[1])
        return PCA(n_components=n_comp, whiten=False, svd_solver="full").fit_transform(z)

    def _build_context(self) -> dict[str, Any]:
        context: dict[str, Any] = {
            "k_mutual_knn": int(self.neighbourhood["k_mutual_knn"]),
            "k_cknna": int(self.neighbourhood["k_cknna"]),
        }
        if self.has_deconf:
            inp_150 = np.load(self.deconf_path).astype(np.float64)
            context["input_features"] = inp_150
            context["input_gram"] = centred_gram(inp_150)
        return context

    def _score_reference(
        self,
        cand_150: np.ndarray,
        ref_name: str,
        perms: list[np.ndarray],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        ref_150 = np.load(self.cohort_dir / "embeddings" / f"{ref_name}.view150.npy").astype(np.float64)
        entry: dict[str, Any] = {"reference_model": ref_name}
        for mname in self.metric_registry.names:
            metric = self.metric_registry.get(mname)
            if isinstance(metric, DeconfoundedCKAMetric) and not self.has_deconf:
                continue
            entry[mname] = self.calibrator.score_pair(
                metric, cand_150, ref_150, permutations=perms, **context
            )
        return entry

    def place(
        self,
        new_embeddings: np.ndarray,
        *,
        model_name: str = "CandidateModel",
        sort_by: str = "procrustes",
    ) -> dict[str, Any]:
        """Compute calibrated similarity between `new_embeddings` and all registered models."""
        cand_150 = self.project_150(new_embeddings)
        n_sel = int(self.neighbourhood["n_selected"])
        rng = np.random.default_rng(self.calibrator.seed)
        perms = [rng.permutation(n_sel) for _ in range(self.calibrator.draws)]
        context = self._build_context()

        rows = [
            self._score_reference(cand_150, ref_name, perms, context)
            for ref_name in self.model_registry.names
        ]
        if sort_by in self.metric_registry.names:
            rows.sort(key=lambda r: r[sort_by]["calibrated"], reverse=True)

        return {
            "new_model": model_name,
            "cohort": self.cohort,
            "n_selected": n_sel,
            "calibration_draws_K": self.calibrator.draws,
            "metrics": list(self.metric_registry.names),
            "ranked_models": rows,
        }
