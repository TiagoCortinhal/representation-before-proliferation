# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Sensitivity analysis across primary, full-rank, and PCA-50 feature spaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ...config import pair_sets
from ...measures import alignment, spaces


class FeatureSpaceSensitivityAnalyzer:
    """Compares pairwise agreement across primary, full-rank, and PCA-50."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_balanced/draw_01",
        *,
        space_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.space_dir = space_dir

    def analyze(self) -> dict[str, Any]:
        """Compute pairwise CKA and Procrustes across all three spaces."""
        _, f_primary, frame_rows = spaces.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        _, f_sens, _ = spaces.load(
            self.cohort_label, kind="sensitivity", space_dir=self.space_dir
        )

        space_variants = self._build_space_variants(f_primary, f_sens)
        agreements = {
            name: self._evaluate_space_agreements(feats)
            for name, feats in space_variants.items()
        }
        spearman = self._compute_space_correlations(agreements)

        return {
            "name": "feature_space_sensitivity",
            "cohort_label": self.cohort_label,
            "n_frames": int(frame_rows.size),
            "partitions": {
                s: {m: pair_sets.partition(d) for m, d in m_map.items()}
                for s, m_map in agreements.items()
            },
            "spearman_primary_vs_sensitivity": spearman,
        }

    def _build_space_variants(
        self,
        f_primary: dict[str, np.ndarray],
        f_sens: dict[str, np.ndarray],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Assemble primary d=128, sensitivity full-rank, and PCA-50 spaces."""
        f_pca50 = {
            enc: feats[:, : min(50, feats.shape[1])]
            for enc, feats in f_primary.items()
        }
        return {
            "primary_d128": f_primary,
            "sensitivity_full_rank": f_sens,
            "legacy_pca50": f_pca50,
        }

    def _compute_space_correlations(
        self,
        agreements: dict[str, dict[str, dict[str, float]]],
    ) -> dict[str, Any]:
        """Compute Spearman correlation between primary and sensitivity."""
        return {
            m: pair_sets.spearman_with_permutation(
                agreements["primary_d128"][m],
                agreements["sensitivity_full_rank"][m],
            )
            for m in ("debiased_cka", "procrustes")
        }

    def _evaluate_space_agreements(
        self,
        space_features: dict[str, np.ndarray],
    ) -> dict[str, dict[str, float]]:
        cka_dict: dict[str, float] = {}
        procrustes_dict: dict[str, float] = {}

        for encoder_a, encoder_b in pair_sets.ALL_PAIRS:
            pair_key = f"{encoder_a}__{encoder_b}"
            cka_dict[pair_key] = alignment.cka_from_grams(
                alignment.centred_gram(space_features[encoder_a]),
                alignment.centred_gram(space_features[encoder_b]),
            )
            procrustes_dict[pair_key] = alignment.procrustes_similarity(
                space_features[encoder_a], space_features[encoder_b]
            )

        return {"debiased_cka": cka_dict, "procrustes": procrustes_dict}
