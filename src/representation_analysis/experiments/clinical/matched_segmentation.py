# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Matched cell-to-image segmentation agreement analyzer.

Evaluates whole-image segmentation correctness against image-level agreement
defined as the mean cell-level agreement over the image's covered 7x7 grid
cells (all covered cells as the primary test, and boundary cells, head-area
tertile strata, and size-fair relative head-circumference error as robustness
blocks).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ...config import Config
from ...config.frozen import check_neighbourhood_rule, measure_neighbourhood
from ...config.runtime import realised_threads, thread_pool_value
from ..capacity.resnet_series import PANEL_ENCODERS
from .graded_agreement import GradedAgreementAnalyzer


class MatchedCellSegmentationAnalyzer:
    """Evaluates whole-image segmentation correctness against cell-pooled agreement.

    For each image, pools the mutual k-NN agreement scores of its covered 7x7
    grid cells (computed with same-image neighbours excluded in the 150-d cell
    PCA space) into a single image-level agreement score, then tests its
    within-stratum Spearman correlation with:
    - Primary: number of encoders achieving common-region IoU >= 0.80, over all
      covered cells.
    - Robustness: boundary cells (true head fraction in (0.1, 0.9)), head-area
      tertile stratification (T1/T2/T3), and size-fair relative head-circumference
      error (``100 * |hc_pred - hc_true| / hc_true``).
    """

    def __init__(
        self,
        config: Config | None = None,
        graded_analyzer: GradedAgreementAnalyzer | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.encoders = tuple(encoders)
        self.graded = graded_analyzer or GradedAgreementAnalyzer(
            self.config, encoders=self.encoders
        )

    def pool_cells_to_images(
        self,
        cell_image_indices: np.ndarray,
        n_images: int,
        cell_features_by_encoder: dict[str, np.ndarray],
        cell_exclusion_ids: np.ndarray,
        where_label: str,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
        """Compute cell-level mutual k-NN agreement and average per image."""
        encs = list(self.encoders)
        n_cells = int(len(cell_image_indices))
        hood = measure_neighbourhood(n_cells, "mutual_knn")
        k_cell = int(hood["k"])
        guard = check_neighbourhood_rule(
            n_cells, "mutual_knn", k_cell, where=where_label
        )
        nbrs_by_enc: dict[str, np.ndarray] = {}
        same_share: dict[str, float] = {}
        for enc in encs:
            nbrs_by_enc[enc], same_share[enc] = (
                self.graded.knn_excluding_groups(
                    cell_features_by_encoder[enc], cell_exclusion_ids, k_cell
                )
            )
        cell_score, cell_per_enc = self.graded.unit_agreement_scores(
            nbrs_by_enc, encs, k_cell
        )
        cell_dist = self.graded.relative_stratum_distance(
            cell_features_by_encoder,
            encs,
            np.array(["all"] * n_cells),
        )

        img_score = np.full(n_images, np.nan, dtype=float)
        img_med = np.full(n_images, np.nan, dtype=float)
        img_dist = np.full(n_images, np.nan, dtype=float)
        img_per_enc = {
            enc: np.full(n_images, np.nan, dtype=float) for enc in encs
        }
        cell_counts = np.zeros(n_images, dtype=int)
        for img_idx in range(n_images):
            mask = cell_image_indices == img_idx
            cell_counts[img_idx] = int(mask.sum())
            if cell_counts[img_idx] > 0:
                img_score[img_idx] = float(cell_score[mask].mean())
                img_med[img_idx] = float(np.median(cell_score[mask]))
                img_dist[img_idx] = float(cell_dist[mask].mean())
                for enc in encs:
                    img_per_enc[enc][img_idx] = float(
                        cell_per_enc[enc][mask].mean()
                    )
        meta = {
            "n_cells": n_cells,
            "k_cell": k_cell,
            "k_guard": guard,
            "cell_score_mean": float(cell_score.mean()),
            "image_pooled_mean": float(np.nanmean(img_score)),
            "image_median_pooled_mean": float(np.nanmean(img_med)),
            "mean_vs_median_pooled_spearman": self.graded.spearman_corr(
                img_score[np.isfinite(img_score)],
                img_med[np.isfinite(img_med)],
            ),
            "cells_per_image_min_median_max": [
                int(cell_counts.min()),
                float(np.median(cell_counts)),
                int(cell_counts.max()),
            ],
            "n_images_with_at_least_one_cell": int((cell_counts > 0).sum()),
            "same_image_neighbour_share_unrestricted": same_share,
        }
        return img_score, img_per_enc, img_dist, meta

    def evaluate_block(
        self,
        label: str,
        img_score: np.ndarray,
        img_per_enc: dict[str, np.ndarray],
        img_dist: np.ndarray,
        correctness_vec: np.ndarray,
        correct_by_encoder: dict[str, np.ndarray] | None,
        strata: np.ndarray,
        groups: np.ndarray,
        stratum_names: dict[str, str],
        head_area: np.ndarray,
        *,
        with_verdict: bool = False,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate one matched agreement-versus-correctness block."""
        encs = list(self.encoders)
        valid = np.isfinite(img_score) & np.isfinite(correctness_vec)
        s_val = img_score[valid]
        c_val = correctness_vec[valid]
        st_val = strata[valid]
        gp_val = groups[valid]
        pe_val = {enc: img_per_enc[enc][valid] for enc in encs}
        d_val = img_dist[valid]
        area_val = head_area[valid]

        rng = np.random.default_rng(seed)
        rho, per_stratum = self.graded.stratified_spearman(
            s_val, c_val, st_val
        )
        ci = self.graded.patient_cluster_bootstrap(
            s_val,
            c_val,
            st_val,
            gp_val,
            rng,
            self.graded.bootstrap_draws,
            lambda x, y, z: self.graded.stratified_spearman(x, y, z)[0],
        )
        p_val, _ = self.graded.permutation_p_value(
            s_val, c_val, st_val, gp_val, rng, self.graded.permutations, rho
        )

        per_enc_summary: dict[str, dict[str, Any]] = {}
        for enc in encs:
            r_enc, p_enc = self.graded.stratified_spearman(
                pe_val[enc], c_val, st_val
            )
            ci_enc = self.graded.patient_cluster_bootstrap(
                pe_val[enc],
                c_val,
                st_val,
                gp_val,
                rng,
                min(self.graded.bootstrap_draws, 500),
                lambda x, y, z: self.graded.stratified_spearman(x, y, z)[0],
            )
            per_enc_summary[enc] = {
                "stratified_spearman": r_enc,
                "ci95_patient_cluster_bootstrap": ci_enc,
                "per_stratum": p_enc,
            }
        n_pos = sum(
            1
            for v in per_enc_summary.values()
            if v["stratified_spearman"] is not None
            and v["stratified_spearman"] > 0
        )

        h3b_block = (
            self.graded.evaluate_own_error_difference(
                pe_val,
                {e: correct_by_encoder[e][valid] for e in encs},
                encs,
                st_val,
                rng,
                self.graded.bootstrap_draws,
            )
            if correct_by_encoder is not None
            else {"estimable": False}
        )
        resid_d = self.graded.residualise_within_stratum(
            s_val, st_val, d_val[:, None]
        )
        dc_rho, dc_per = self.graded.stratified_spearman(
            resid_d, c_val, st_val
        )
        dc_ci = self.graded.patient_cluster_bootstrap(
            resid_d,
            c_val,
            st_val,
            gp_val,
            rng,
            self.graded.bootstrap_draws,
            lambda x, y, z: self.graded.stratified_spearman(x, y, z)[0],
        )
        dc_p, _ = self.graded.permutation_p_value(
            resid_d,
            c_val,
            st_val,
            gp_val,
            rng,
            self.graded.permutations,
            dc_rho,
        )

        block_out: dict[str, Any] = {
            "label": label,
            "n_units": int(valid.sum()),
            "n_dropped_no_value": int((~valid).sum()),
            "n_patients": int(len(np.unique(gp_val))),
            "stratified_spearman": rho,
            "ci95_patient_cluster_bootstrap": ci,
            "permutation_p": p_val,
            "per_stratum": {
                stratum_names.get(h, h): v for h, v in per_stratum.items()
            },
            "strata_positive": self.graded.count_positive_strata(per_stratum),
            "n_encoders_positive": int(n_pos),
            "per_encoder": per_enc_summary,
        }
        if with_verdict:
            block_out["verdict_H3"] = self.graded.verdict_from_ci(
                ci, n_pos >= 12
            )
            block_out["verdict_rule_method"] = (
                "supported if the 95% patient-cluster CI lies above 0 and >= 12 of "
                "16 encoders are positive; contradicted if the CI lies below 0; "
                "otherwise not supported"
            )
        block_out["H3b_own_errors"] = {
            "mean_difference": h3b_block.get("mean_difference"),
            "ci95_encoder_bootstrap": h3b_block.get("ci95_encoder_bootstrap"),
            "n_positive": h3b_block.get("n_positive"),
            "n_encoders": h3b_block.get("n_encoders"),
            "sign_test_p_one_sided": h3b_block.get("sign_test_p_one_sided"),
            "verdict": (
                h3b_block.get("verdict") if with_verdict else None
            ),
            "per_stratum": {
                stratum_names.get(h, h): v
                for h, v in (h3b_block.get("per_stratum") or {}).items()
            },
        }
        block_out["distance_controlled"] = {
            "stratified_spearman": dc_rho,
            "ci95_patient_cluster_bootstrap": dc_ci,
            "permutation_p": dc_p,
            "per_stratum": {
                stratum_names.get(h, h): v for h, v in dc_per.items()
            },
            "strata_positive": self.graded.count_positive_strata(dc_per),
        }
        block_out["head_area_correlation"] = {
            "spearman_agreement_vs_true_head_area": self.graded.spearman_corr(
                s_val, area_val
            ),
            "spearman_correctness_vs_true_head_area": self.graded.spearman_corr(
                c_val, area_val
            ),
            "within_stratum_agreement_vs_area": self.graded.stratified_spearman(
                s_val, area_val, st_val
            )[0],
            "within_stratum_correctness_vs_area": self.graded.stratified_spearman(
                c_val, area_val, st_val
            )[0],
        }
        return block_out
