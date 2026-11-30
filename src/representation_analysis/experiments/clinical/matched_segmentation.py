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
from scipy.stats import spearmanr

from ...config import Config
from ...config.frozen import (
    CANONICAL_K_FRACTION,
    check_neighbourhood_rule,
    measure_neighbourhood,
)
from ...config.runtime import realised_threads, thread_pool_value
from ..capacity.resnet_series import PANEL_ENCODERS
from .graded_agreement import GradedAgreementAnalyzer

SPECIFICATION_LABEL: str = (
    "specified 13 November after the image-level result, before its own data"
)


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
    ) -> dict[str, Any]:
        """Compute cell-level mutual k-NN agreement and average per image."""
        encs = list(self.encoders)
        n_cells = int(len(cell_exclusion_ids))
        frac = self.graded.k_fraction
        hood = measure_neighbourhood(n_cells, "mutual_knn", fraction=frac)
        k_cell = int(hood["k"]) if hood.get("estimable") else 0
        prov_ov = (
            None
            if frac == CANONICAL_K_FRACTION
            else f"provisional k = max(round({frac}*n), 1)"
        )
        guard = check_neighbourhood_rule(
            n_cells, "mutual_knn", k_cell, override=prov_ov, where=where_label
        )
        nbrs_by_enc = {
            enc: self.graded.knn_excluding_groups(
                cell_features_by_encoder[enc], cell_exclusion_ids, k_cell
            )[0]
            for enc in encs
        }
        cell_score, cell_per_enc = self.graded.unit_agreement_scores(
            nbrs_by_enc, encs, k_cell
        )

        def _to_image(vals: np.ndarray) -> np.ndarray:
            sums = np.bincount(
                cell_image_indices, weights=vals, minlength=n_images
            )
            counts = np.bincount(cell_image_indices, minlength=n_images)
            out = np.full(n_images, np.nan, dtype=float)
            out[counts > 0] = sums[counts > 0] / counts[counts > 0]
            return out

        return {
            "k": k_cell,
            "k_guard": guard,
            "n_cells": n_cells,
            "cell_score_mean": float(cell_score.mean()),
            "s_img": _to_image(cell_score),
            "pe_img": {enc: _to_image(cell_per_enc[enc]) for enc in encs},
            "cells_per_image": np.bincount(
                cell_image_indices, minlength=n_images
            ),
        }

    def evaluate_block(
        self,
        img_score: np.ndarray,
        img_per_enc: dict[str, np.ndarray],
        correctness_vec: np.ndarray,
        correct_by_encoder: dict[str, np.ndarray] | None,
        strata: np.ndarray,
        groups: np.ndarray,
        image_features_by_encoder: dict[str, np.ndarray],
        head_area: np.ndarray,
        *,
        with_verdict: bool = True,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate one matched agreement-versus-correctness block."""
        encs = list(self.encoders)
        rng = np.random.default_rng(seed)
        valid = np.isfinite(img_score) & np.isfinite(correctness_vec)
        idx = np.flatnonzero(valid)
        s_val = img_score[idx]
        c_val = correctness_vec[idx]
        st_val = strata[idx]
        gp_val = groups[idx]
        pe_val = {enc: img_per_enc[enc][idx] for enc in encs}

        primary = self.graded.analyse_correlation_block(
            s_val, c_val, st_val, gp_val, rng
        )
        per_enc_summary: dict[str, dict[str, Any]] = {}
        for enc in encs:
            r_enc, _ = self.graded.stratified_spearman(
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
            }
        n_pos = sum(
            1
            for v in per_enc_summary.values()
            if v["stratified_spearman"] is not None
            and v["stratified_spearman"] > 0
        )

        out: dict[str, Any] = {
            "label": (
                SPECIFICATION_LABEL
                if with_verdict
                else f"{SPECIFICATION_LABEL} [robustness, no verdict]"
            ),
            "n_units": int(len(idx)),
            "n_dropped_no_value": int((~valid).sum()),
            "n_patients": int(len(np.unique(gp_val))),
            "stratified_spearman": primary["stratified_spearman"],
            "ci95_patient_cluster_bootstrap": primary[
                "ci95_patient_cluster_bootstrap"
            ],
            "permutation_p": primary["permutation_p"],
            "per_stratum": primary["per_stratum"],
            "strata_positive": self.graded.count_positive_strata(
                primary["per_stratum"]
            ),
            "n_encoders_positive": int(n_pos),
            "per_encoder": per_enc_summary,
        }
        if with_verdict:
            out["verdict_H3"] = self.graded.verdict_from_ci(
                primary["ci95_patient_cluster_bootstrap"], n_pos >= 12
            )
            out["verdict_rule_method"] = (
                "supported if the 95% patient-cluster CI lies above 0 and >= 12 of "
                "16 encoders positive; contradicted if the CI lies below 0; "
                "otherwise not supported"
            )
        if correct_by_encoder is not None:
            hb = self.graded.evaluate_own_error_difference(
                pe_val,
                {e: correct_by_encoder[e][idx] for e in encs},
                encs,
                st_val,
                rng,
                self.graded.bootstrap_draws,
            )
            out["H3b_own_errors"] = (
                hb
                if with_verdict
                else {k: hb[k] for k in hb if k != "verdict"}
            )
        else:
            out["H3b_own_errors"] = {
                "estimable": False,
                "reason": "continuous correctness: no per-encoder right/wrong split",
            }

        dist = self.graded.relative_stratum_distance(
            {e: image_features_by_encoder[e][idx] for e in encs}, encs, st_val
        )
        resid_d = self.graded.residualise_within_stratum(
            s_val, st_val, dist[:, None]
        )
        dc = self.graded.analyse_correlation_block(
            resid_d, c_val, st_val, gp_val, rng
        )
        out["distance_controlled"] = {
            "stratified_spearman": dc["stratified_spearman"],
            "ci95_patient_cluster_bootstrap": dc[
                "ci95_patient_cluster_bootstrap"
            ],
            "permutation_p": dc["permutation_p"],
            "strata_positive": self.graded.count_positive_strata(
                dc["per_stratum"]
            ),
            "method": (
                "agreement residualised within stratum on the image's distance "
                "to its stratum centre in the image-level space; reported, no verdict"
            ),
        }

        def _sp(vec_a: np.ndarray, vec_b: np.ndarray) -> dict[str, float]:
            res = spearmanr(vec_a, vec_b)
            return {"spearman": float(res[0]), "p": float(res[1])}

        out["head_area_correlation"] = {
            "with_correctness": _sp(head_area[idx], c_val),
            "with_agreement": _sp(head_area[idx], s_val),
            "method": (
                "pooled Spearman over the block's images; head area = fraction "
                "of the frame covered by the true head mask"
            ),
        }
        return out

    def evaluate_cohort(
        self,
        task_name: str,
        cohort: str,
        image_features_by_encoder: dict[str, np.ndarray],
        image_correct_by_encoder: dict[str, np.ndarray],
        image_groups: np.ndarray,
        image_strata: np.ndarray,
        stratum_names: dict[str, str],
        cell_features_by_encoder: dict[str, np.ndarray],
        cell_exclusion_ids: np.ndarray,
        cell_image_indices: np.ndarray,
        cell_true_fractions: np.ndarray,
        hc_pred_by_encoder: dict[str, np.ndarray],
        hc_true_mm: np.ndarray,
        true_head_area: np.ndarray,
    ) -> dict[str, Any]:
        """Run all 12 primary and robustness blocks for a segmentation cohort."""
        t0 = time.time()
        encs = list(self.encoders)
        n_images = int(len(image_groups))
        correct = {
            e: np.asarray(image_correct_by_encoder[e], dtype=bool)
            for e in encs
        }
        c_count = np.stack([correct[e] for e in encs]).sum(axis=0).astype(float)

        rel_err = np.stack(
            [
                100.0 * np.abs(hc_pred_by_encoder[e] - hc_true_mm) / hc_true_mm
                for e in encs
            ]
        )
        med_err = float(np.median(rel_err))
        c_fair = (rel_err < med_err).sum(axis=0).astype(float)
        c_fair_cont = -rel_err.mean(axis=0)
        correct_fair = {e: rel_err[i] < med_err for i, e in enumerate(encs)}

        frac = self.graded.k_fraction
        hood_i = measure_neighbourhood(n_images, "mutual_knn", fraction=frac)
        k_img = int(hood_i["k"])
        prov_ov = (
            None
            if frac == CANONICAL_K_FRACTION
            else f"provisional k = max(round({frac}*n), 1)"
        )
        kg_img = check_neighbourhood_rule(
            n_images,
            "mutual_knn",
            k_img,
            override=prov_ov,
            where="matched_segmentation image-level",
        )
        nbrs_img = {
            e: self.graded.knn_excluding_groups(
                image_features_by_encoder[e], image_groups, k_img
            )[0]
            for e in encs
        }
        s_img, pe_img = self.graded.unit_agreement_scores(
            nbrs_img, encs, k_img
        )

        ca_all = self.pool_cells_to_images(
            cell_image_indices,
            n_images,
            cell_features_by_encoder,
            cell_exclusion_ids,
            f"matched_segmentation all cells {task_name}",
        )
        b_mask = (cell_true_fractions > 0.1) & (cell_true_fractions < 0.9)
        ca_bnd = self.pool_cells_to_images(
            cell_image_indices[b_mask],
            n_images,
            {e: cell_features_by_encoder[e][b_mask] for e in encs},
            cell_exclusion_ids[b_mask],
            f"matched_segmentation boundary cells {task_name}",
        )

        q1, q2 = np.quantile(true_head_area, [1.0 / 3.0, 2.0 / 3.0])
        tert = np.where(
            true_head_area <= q1,
            "T1",
            np.where(true_head_area <= q2, "T2", "T3"),
        )
        st_size = (
            np.array(
                [
                    f"{stratum_names.get(x, x)}|{t}"
                    for x, t in zip(image_strata, tert)
                ]
            )
            if cohort == "FETAL_PLANES"
            else tert
        )

        blocks: dict[str, Any] = {}
        blocks["H3m_all_cells"] = self.evaluate_block(
            ca_all["s_img"],
            ca_all["pe_img"],
            c_count,
            correct,
            image_strata,
            image_groups,
            image_features_by_encoder,
            true_head_area,
            with_verdict=True,
        )
        blocks["H3m_boundary_cells"] = self.evaluate_block(
            ca_bnd["s_img"],
            ca_bnd["pe_img"],
            c_count,
            correct,
            image_strata,
            image_groups,
            image_features_by_encoder,
            true_head_area,
            with_verdict=False,
        )
        blocks["H3_image_level_head_tertiles"] = self.evaluate_block(
            s_img,
            pe_img,
            c_count,
            correct,
            st_size,
            image_groups,
            image_features_by_encoder,
            true_head_area,
            with_verdict=False,
        )
        blocks["H3m_all_cells_head_tertiles"] = self.evaluate_block(
            ca_all["s_img"],
            ca_all["pe_img"],
            c_count,
            correct,
            st_size,
            image_groups,
            image_features_by_encoder,
            true_head_area,
            with_verdict=False,
        )
        blocks["H3m_boundary_cells_head_tertiles"] = self.evaluate_block(
            ca_bnd["s_img"],
            ca_bnd["pe_img"],
            c_count,
            correct,
            st_size,
            image_groups,
            image_features_by_encoder,
            true_head_area,
            with_verdict=False,
        )
        blocks["H3_image_level_plain_strata_recomputed"] = self.evaluate_block(
            s_img,
            pe_img,
            c_count,
            correct,
            image_strata,
            image_groups,
            image_features_by_encoder,
            true_head_area,
            with_verdict=False,
        )
        for fair_name, (cc_vec, cr_dict) in (
            ("size_fair_count", (c_fair, correct_fair)),
            ("size_fair_continuous", (c_fair_cont, None)),
        ):
            for ag_name, (ss_vec, pe_dict) in (
                ("H3_image_level", (s_img, pe_img)),
                ("H3m_all_cells", (ca_all["s_img"], ca_all["pe_img"])),
                ("H3m_boundary_cells", (ca_bnd["s_img"], ca_bnd["pe_img"])),
            ):
                blocks[f"{ag_name}__{fair_name}"] = self.evaluate_block(
                    ss_vec,
                    pe_dict,
                    cc_vec,
                    cr_dict,
                    image_strata,
                    image_groups,
                    image_features_by_encoder,
                    true_head_area,
                    with_verdict=False,
                )

        return {
            "label": SPECIFICATION_LABEL,
            "task": task_name,
            "n_images": n_images,
            "encoders": encs,
            "primary_test": {
                "block": "H3m_all_cells",
                "verdict_H3m": blocks["H3m_all_cells"]["verdict_H3"],
                "robustness_blocks_no_verdict": [
                    k for k in blocks if k != "H3m_all_cells"
                ],
            },
            "agreement_image_level": {
                "k": k_img,
                "k_guard": kg_img,
            },
            "agreement_cells_all": {
                k: v
                for k, v in ca_all.items()
                if k not in ("s_img", "pe_img", "cells_per_image")
            },
            "agreement_cells_boundary": {
                k: v
                for k, v in ca_bnd.items()
                if k not in ("s_img", "pe_img", "cells_per_image")
            },
            "images_without_boundary_cell": int(
                (ca_bnd["cells_per_image"] == 0).sum()
            ),
            "cells_per_image_all": {
                "min": int(ca_all["cells_per_image"].min()),
                "median": float(np.median(ca_all["cells_per_image"])),
                "max": int(ca_all["cells_per_image"].max()),
            },
            "correctness_count_distribution": {
                str(v): int((c_count == v).sum())
                for v in range(len(encs) + 1)
            },
            "head_area_tertile_cuts": [float(q1), float(q2)],
            "strata_head_tertiles": {
                h: int((st_size == h).sum())
                for h in sorted(set(st_size.tolist()))
            },
            "size_fair_median_relative_error_percent": med_err,
            "size_fair_count_distribution": {
                str(v): int((c_fair == v).sum()) for v in range(len(encs) + 1)
            },
            "stratum_names": stratum_names,
            "blocks": blocks,
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }
