# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Expanded 19x19 and 20x20 encoder agreement maps with ResNet depth series."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ...config import Config, frozen, stamp, write_json
from ...inputs.selection import frame_lists
from ...measures import ReleaseSpace
from ...measures.alignment import (
    centred_gram,
    cka_from_grams,
    cknna_sparse,
    hsic_unbiased_fast,
    mutual_knn_score,
    procrustes_similarity,
    top_k_indices,
)
from .resnet_series import MEASURES, PANEL_ENCODERS

DEFAULT_SERIES_20: tuple[str, ...] = (
    "resnet18a1",
    "resnet34a1",
    "resnet101a1",
    "resnet152a1",
)
DEFAULT_SERIES_19: tuple[str, ...] = ("resnet10t", "resnet14t", "resnet18")

ACCEPTANCE_TOLERANCES: dict[str, float] = {
    "debiased_cka": 1e-10,
    "procrustes": 1e-10,
    "mutual_knn": 1e-4,
    "cknna": 1e-4,
}


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Normalise rows of a 2D array to unit L2 norm."""
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)


def _sha256_of(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExpandedEncoderMapBuilder:
    """Builds 19x19 or 20x20 similarity and dissimilarity matrices across models.

    Combines the 16 primary panel encoders with additional ResNet depth-series
    checkpoints in their own 150-component standardised spaces and validates
    the 16x16 sub-block against the canonical pairwise agreement record.
    """

    def __init__(
        self,
        config: Config | None = None,
        panel_order: tuple[str, ...] = PANEL_ENCODERS,
        series_order: tuple[str, ...] = DEFAULT_SERIES_20,
    ) -> None:
        self.config = config or Config()
        self.panel_order = panel_order
        self.series_order = series_order

    @property
    def model_order(self) -> tuple[str, ...]:
        """Full ordered tuple of panel + series models."""
        return self.panel_order + self.series_order

    def build_map(
        self,
        frame_list_path: str | Path,
        panel_cache_dir: str | Path,
        series_cache_dir: str | Path,
        reference_record_path: str | Path,
        out_path: str | Path,
        max_rows: int = 0,
        encoders_limit: int = 0,
    ) -> dict[str, Any]:
        """Compute all pairwise similarities and verify the 16x16 panel block."""
        self.config.apply_threads()

        spec, _, row_indices, _, _ = frame_lists.read(str(frame_list_path))
        rows = np.asarray(row_indices, dtype=int)
        if max_rows and max_rows < len(rows):
            rows = rows[:max_rows]
        n_samples = int(len(rows))

        components = 150
        hood = frozen.neighbourhood(n_samples)
        k_val = int(hood["k"])
        chance_val = float(k_val / max(n_samples - 1, 1))
        space_builder = ReleaseSpace(
            self.config, width=components, prescale="standardise"
        )

        models = (
            list(self.model_order[:encoders_limit])
            if encoders_limit
            else list(self.model_order)
        )

        views: dict[str, np.ndarray] = {}
        grams: dict[str, np.ndarray] = {}
        self_hsic: dict[str, float] = {}
        l2_views: dict[str, np.ndarray] = {}

        for name in models:
            if name in self.panel_order:
                block = np.load(Path(panel_cache_dir) / f"E_{name}.npy")[rows]
            else:
                block = np.load(Path(series_cache_dir) / f"E_{name}.npy")
                if block.shape[0] != n_samples:
                    block = block[:n_samples]
            unwhitened = space_builder.build(
                name, block.astype(np.float64)
            ).unwhitened
            views[name] = unwhitened
            gram = centred_gram(unwhitened)
            grams[name] = gram
            self_hsic[name] = float(hsic_unbiased_fast(gram, gram))
            l2_views[name] = _l2_normalise(unwhitened)
            del block
            gc.collect()

        def _pair_value(measure: str, model_a: str, model_b: str) -> float:
            if measure == "debiased_cka":
                return float(
                    cka_from_grams(
                        grams[model_a],
                        grams[model_b],
                        self_hsic[model_a],
                        self_hsic[model_b],
                    )
                )
            if measure == "procrustes":
                return float(
                    procrustes_similarity(views[model_a], views[model_b])
                )
            if measure == "mutual_knn":
                return float(
                    mutual_knn_score(
                        l2_views[model_a],
                        l2_views[model_b],
                        k=k_val,
                        normalize=False,
                    )
                )
            idx_a, sim_a = top_k_indices(l2_views[model_a], k_val)
            idx_b, sim_b = top_k_indices(l2_views[model_b], k_val)
            return float(cknna_sparse(idx_a, sim_a, idx_b, sim_b))

        m_count = len(models)
        matrices: dict[str, dict[str, list[list[float]]]] = {}
        for measure in MEASURES:
            sim_mat = np.full((m_count, m_count), np.nan)
            for i in range(m_count):
                for j in range(i + 1, m_count):
                    val = _pair_value(measure, models[i], models[j])
                    sim_mat[i, j] = sim_mat[j, i] = val
            np.fill_diagonal(sim_mat, 1.0)
            dis_mat = np.sqrt(np.clip(2.0 * (1.0 - sim_mat), 0.0, None))
            matrices[measure] = {
                "similarity": sim_mat.tolist(),
                "dissimilarity": dis_mat.tolist(),
            }

        # Acceptance verification against the 16x16 panel block
        full_panel = (
            all(name in models for name in self.panel_order)
            and not max_rows
            and Path(reference_record_path).exists()
        )
        acceptance: dict[str, Any] = {}
        if full_panel:
            ref_data = json.loads(Path(reference_record_path).read_text())
            ref_order = ref_data["measures"]["debiased_cka"]["encoder_order"]
            if list(ref_order) != list(self.panel_order):
                raise ValueError(
                    f"Reference order {ref_order} != panel {self.panel_order}"
                )
            n_panel = len(self.panel_order)
            expected_cells = n_panel * n_panel
            for measure in MEASURES:
                ref_mat = np.asarray(
                    ref_data["measures"][measure]["matrix_16x16"], dtype=float
                )
                mine_mat = np.asarray(
                    matrices[measure]["similarity"], dtype=float
                )[:n_panel, :n_panel]
                diff = np.abs(mine_mat - ref_mat)
                largest = float(np.nanmax(diff))
                cells = int(np.isfinite(diff).sum())
                tol = ACCEPTANCE_TOLERANCES[measure]
                acceptance[measure] = {
                    "largest_abs_diff": largest,
                    "cells_compared": cells,
                    "cells_expected": expected_cells,
                    "tolerance": tol,
                    "passes": bool(largest <= tol and cells == expected_cells),
                }
            acceptance["all_pass"] = bool(
                all(acceptance[m]["passes"] for m in MEASURES)
            )
            acceptance["largest_abs_diff_overall"] = float(
                max(acceptance[m]["largest_abs_diff"] for m in MEASURES)
            )
            acceptance["total_cells_compared"] = int(
                sum(acceptance[m]["cells_compared"] for m in MEASURES)
            )
            acceptance["total_cells_expected"] = expected_cells * len(MEASURES)
        else:
            acceptance = {
                "status": "skipped",
                "reason": "smoke run: not all panel present or rows capped",
            }

        series_shas = {
            f"E_{name}_sha256": _sha256_of(
                Path(series_cache_dir) / f"E_{name}.npy"
            )
            for name in self.series_order
            if (Path(series_cache_dir) / f"E_{name}.npy").exists()
        }
        sddift_path = Path(panel_cache_dir) / "E_SD-DIFT.npy"

        record: dict[str, Any] = {
            "analysis": f"expanded_encoder_map_{m_count}",
            "scope": "exploratory_depth_scaling",
            "cohort": spec.get("cohort"),
            "n_rows": n_samples,
            "k": k_val,
            "chance_level": chance_val,
            "components": components,
            "model_order": list(models),
            "panel_order": list(self.panel_order),
            "series_order": list(self.series_order),
            "measures": {m: matrices[m] for m in MEASURES},
            "dissimilarity_method": (
                "sqrt(2*(1-s)); 1-s clipped at 0; diagonal similarity set to 1.0"
            ),
            "acceptance": acceptance,
            "panel_cache": str(panel_cache_dir),
            "series_cache": str(series_cache_dir),
            "reference_record_path": str(reference_record_path),
            "series_sha256": series_shas,
            "sddift_sha256": (
                _sha256_of(sddift_path) if sddift_path.exists() else None
            ),
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "rows_capped_for_smoke": bool(max_rows),
            "encoders_limited_for_smoke": int(encoders_limit),
            "frozen_stamp": stamp(),
            "realised": frozen.realised(
                cohort=str(spec.get("cohort") or "FETAL_PLANES"),
                n_frames=n_samples,
                d=components,
                k_knn=k_val,
            ),
            "provenance": self.config.provenance(),
        }
        write_json(str(out_path), record)
        return record
