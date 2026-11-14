# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Capability alignment and shared subspace leverage analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import svd as _scipy_svd
from scipy.stats import spearmanr

from representation_analysis.config import pair_sets
from representation_analysis.measures import calibration, space_store


def _whiten_block(features: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    """Return orthonormal basis from centered features."""
    centered = np.asarray(features, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    u_vectors, s_values, _ = _scipy_svd(
        centered, full_matrices=False, lapack_driver="gesdd"
    )
    return u_vectors[:, s_values > ridge]


def _compute_shared_subspace_basis(
    features_by_encoder: dict[str, np.ndarray],
    encoders: list[str],
    max_k: int = 5,
) -> np.ndarray:
    """Fit Maxwell-Kettenring sum-of-correlations mCCA shared basis."""
    whitened_blocks = [
        _whiten_block(features_by_encoder[enc]) for enc in encoders
    ]
    concatenated = np.concatenate(whitened_blocks, axis=1)
    u_shared, _, _ = _scipy_svd(
        concatenated, full_matrices=False, lapack_driver="gesdd"
    )
    return u_shared[:, :max_k]


class CapabilityAgreementAnalyzer:
    """Audits competence vs agreement and subspace proximity."""

    def __init__(
        self,
        pairwise_record: dict[str, Any],
        probe_record: dict[str, Any],
        *,
        cohort_label: str = "FP_BIOMETRIC_natural",
        space_dir: str | Path | None = None,
    ) -> None:
        self.pairwise_record = pairwise_record
        self.probe_record = probe_record
        self.cohort_label = cohort_label
        self.space_dir = space_dir

    def analyze(self) -> dict[str, Any]:
        """Compute rank correlations between capability and geometry."""
        _, features_by_encoder, _ = space_store.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        panel_encoders = list(pair_sets.PANEL)
        caps = {
            e: float(
                self.probe_record["per_encoder"][e][
                    "linear_balanced_accuracy"
                ]
            )
            for e in panel_encoders
        }
        partner_cka = self._compute_mean_partner_similarities(
            panel_encoders, self.pairwise_record["pairs"]["debiased_cka"]
        )
        subspace_cka = self._compute_leave_one_out_subspace_similarities(
            panel_encoders, features_by_encoder
        )

        corr_stats = self._compute_rank_correlations(
            panel_encoders, caps, partner_cka, subspace_cka
        )

        return {
            "name": "capability_agreement",
            "cohort_label": self.cohort_label,
            "encoder_capability": caps,
            "mean_partner_debiased_cka": partner_cka,
            "leave_one_out_subspace_cka_k5": subspace_cka,
            **corr_stats,
        }

    def _compute_rank_correlations(
        self,
        encoders: list[str],
        caps: dict[str, float],
        partner_cka: dict[str, float],
        subspace_cka: dict[str, float],
    ) -> dict[str, Any]:
        """Compute Spearman rank correlations of downstream capability."""
        cap_arr = np.array([caps[e] for e in encoders], dtype=np.float64)
        p_arr = np.array([partner_cka[e] for e in encoders], dtype=np.float64)
        s_arr = np.array([subspace_cka[e] for e in encoders], dtype=np.float64)

        rho_p, p_p = spearmanr(cap_arr, p_arr)
        rho_s, p_s = spearmanr(cap_arr, s_arr)

        return {
            "spearman_capability_vs_partner_cka": {
                "rho": float(rho_p),
                "p": float(p_p),
            },
            "spearman_capability_vs_subspace": {
                "rho": float(rho_s),
                "p": float(p_s),
            },
        }

    def _compute_mean_partner_similarities(
        self,
        panel_encoders: list[str],
        cka_pair_dict: dict[str, float],
    ) -> dict[str, float]:
        mean_similarities: dict[str, float] = {}
        for encoder in panel_encoders:
            other_encoders = [
                other for other in panel_encoders if other != encoder
            ]
            partner_values = [
                cka_pair_dict.get(
                    f"{encoder}__{other}",
                    cka_pair_dict.get(f"{other}__{encoder}", 0.0),
                )
                for other in other_encoders
            ]
            mean_similarities[encoder] = float(np.mean(partner_values))
        return mean_similarities

    def _compute_leave_one_out_subspace_similarities(
        self,
        panel_encoders: list[str],
        features_by_encoder: dict[str, np.ndarray],
    ) -> dict[str, float]:
        loo_similarities: dict[str, float] = {}
        for encoder in panel_encoders:
            other_encoders = [
                other for other in panel_encoders if other != encoder
            ]
            shared_basis_top5 = _compute_shared_subspace_basis(
                features_by_encoder, other_encoders, max_k=5
            )

            gram_encoder = calibration.centred_gram(
                features_by_encoder[encoder]
            )
            gram_basis = calibration.centred_gram(shared_basis_top5)
            loo_similarities[encoder] = calibration.cka_from_grams(
                gram_encoder, gram_basis
            )
        return loo_similarities

    @staticmethod
    def rankme(singular_values: np.ndarray) -> float:
        """Compute RankMe effective rank from positive singular values."""
        sv = np.asarray(singular_values, dtype=float)
        sv = sv[sv > 0.0]
        probs = sv / sv.sum()
        return float(np.exp(-(probs * np.log(probs)).sum()))

    @staticmethod
    def powerlaw_alpha(
        eigenvalues: np.ndarray, low_idx: int = 10, high_idx: int = 100
    ) -> float:
        """Estimate power-law decay exponent over components [low_idx, high_idx]."""
        eig = np.asarray(eigenvalues, dtype=float)
        hi = min(high_idx, len(eig))
        idx = np.arange(low_idx, hi + 1)
        y_log = np.log(np.clip(eig[low_idx - 1 : hi], 1e-30, None))
        x_log = np.log(idx)
        slope = np.polyfit(x_log, y_log, 1)[0]
        return float(-slope)

    @staticmethod
    def resolve_canonical_pin_cache_rows(
        pin_space_path: str | Path,
        dense_geometry_path: str | Path,
        cache_frames_path: str | Path,
    ) -> np.ndarray:
        """Resolve canonical 1,062 pin rows to cache row indices by image path."""
        pin_sp = np.load(pin_space_path, allow_pickle=True)
        pin_rows = np.asarray(pin_sp["rows"]).astype(int)
        geo = np.load(dense_geometry_path, allow_pickle=True)
        gpos = {
            int(r): i
            for i, r in enumerate(np.asarray(geo["rows"]).astype(int))
        }
        gpaths = [str(p) for p in geo["paths"]]
        pin_paths = [gpaths[gpos[int(r)]] for r in pin_rows]
        fr = np.load(cache_frames_path, allow_pickle=True)
        cpos = {str(p): i for i, p in enumerate(fr["path"])}
        missing = [p for p in pin_paths if p not in cpos]
        if missing:
            raise KeyError(
                f"{len(missing)} pin paths missing in cache frames.npz"
            )
        return np.array([cpos[p] for p in pin_paths], dtype=int)
