# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Error covariance and discordant prediction log-odds correlation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from representation_analysis.config import pair_sets
from representation_analysis.measures import probes


class ErrorCovarianceAnalyzer:
    """Evaluates error overlap excess and wrong-class correlation."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_natural",
        *,
        oof_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.oof_dir = oof_dir

    def analyze(self) -> dict[str, Any]:
        """Compute pairwise error overlap excess and discordant log-odds."""
        oof_records = probes.load_p3_oof(
            self.cohort_label, target="plane", oof_dir=self.oof_dir
        )
        true_labels = oof_records["y_true"]
        num_frames = int(true_labels.size)
        num_classes = len(oof_records["classes"])

        residual_wrong_log_probs = self._compute_residual_wrong_log_probs(
            oof_records, true_labels, num_frames, num_classes
        )

        excess_overlap, wrong_logp_corr = (
            self._evaluate_pairwise_error_correlations(
                oof_records, residual_wrong_log_probs
            )
        )

        return {
            "name": "error_covariance",
            "cohort_label": self.cohort_label,
            "n_frames": num_frames,
            "excess_error_overlap_partition": pair_sets.partition(
                excess_overlap
            ),
            "wrong_logp_corr_partition": pair_sets.partition(wrong_logp_corr),
            "excess_error_overlap": excess_overlap,
            "wrong_logp_corr": wrong_logp_corr,
        }

    def _evaluate_pairwise_error_correlations(
        self,
        oof_records: dict[str, Any],
        residual_wrong_log_probs: dict[str, np.ndarray],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Compute excess error overlap and wrong-class correlations."""
        excess_overlap: dict[str, float] = {}
        wrong_logp_corr: dict[str, float] = {}

        for enc_a, enc_b in pair_sets.ALL_PAIRS:
            pair_key = f"{enc_a}__{enc_b}"
            err_a = ~oof_records["linear"][enc_a]["correct"]
            err_b = ~oof_records["linear"][enc_b]["correct"]

            joint_p = float(np.mean(err_a & err_b))
            indep_p = float(np.mean(err_a) * np.mean(err_b))
            excess_overlap[pair_key] = joint_p - indep_p

            mean_a = residual_wrong_log_probs[enc_a].mean()
            mean_b = residual_wrong_log_probs[enc_b].mean()
            vec_a = residual_wrong_log_probs[enc_a] - mean_a
            vec_b = residual_wrong_log_probs[enc_b] - mean_b
            denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
            wrong_logp_corr[pair_key] = (
                float(vec_a @ vec_b / denom) if denom > 1e-12 else 0.0
            )

        return excess_overlap, wrong_logp_corr

    def _compute_residual_wrong_log_probs(
        self,
        out_of_fold_records: dict[str, Any],
        true_labels: np.ndarray,
        num_frames: int,
        num_classes: int,
    ) -> dict[str, np.ndarray]:
        residual_wrong: dict[str, np.ndarray] = {}
        for encoder in pair_sets.PANEL:
            linear_dict = out_of_fold_records["linear"][encoder]
            log_probabilities = linear_dict["log_prob"]
            wrong_class_mask = np.ones((num_frames, num_classes), dtype=bool)
            wrong_class_mask[np.arange(num_frames), true_labels] = False

            # Center wrong-class log probabilities per anatomy class
            wrong_log_probs = log_probabilities[wrong_class_mask].reshape(
                num_frames, num_classes - 1
            )
            for class_idx in range(num_classes):
                in_class_mask = true_labels == class_idx
                if in_class_mask.any():
                    mean_val = wrong_log_probs[in_class_mask].mean(
                        axis=0, keepdims=True
                    )
                    wrong_log_probs[in_class_mask] -= mean_val
            residual_wrong[encoder] = wrong_log_probs.ravel()
        return residual_wrong
