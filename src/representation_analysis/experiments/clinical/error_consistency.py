# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Pairwise error consistency and representational agreement link analyzers.

Provides class-based implementations for:
- Classification error consistency (within-stratum Cohen's kappa) and partial
  Spearman correlation with representational agreement controlling for pair
  accuracies (:class:`ClassificationErrorConsistencyAnalyzer`).
- Segmentation boundary-band error overlap excess and partial Spearman
  correlation with image-level and patch-level representational agreement
  (:class:`SegmentationErrorConsistencyAnalyzer`).
"""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
from scipy.stats import pearsonr, rankdata

from ...config import Config
from ...config.frozen import (
    CANONICAL_K_FRACTION,
    check_neighbourhood_rule,
    measure_neighbourhood,
)
from ...config.runtime import realised_threads, thread_pool_value
from ..capacity.resnet_series import MEASURES, PANEL_ENCODERS
from ..segmentation.analyzer import SegmentationTransferAnalyzer
from .graded_agreement import GradedAgreementAnalyzer, MIN_STRATUM_UNITS


class ClassificationErrorConsistencyAnalyzer:
    """Evaluates classification error consistency and agreement-versus-behaviour links.

    Computes:
    - Within-stratum Cohen's kappa between encoder error vectors across the 120
      pairs, with 95% encoder-bootstrap confidence intervals.
    - Partial Spearman correlation across the 120 pairs between the four primary
      agreement measures and (a) within-stratum error kappa and (b) identical-
      prediction share, controlling for pair mean and absolute accuracy
      difference, with encoder-label permutation p-values and leave-one-encoder-
      out ranges.
    """

    def __init__(
        self,
        config: Config | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
        min_stratum_units: int = MIN_STRATUM_UNITS,
        bootstrap_draws: int = 2000,
        permutations: int = 2000,
        k_fraction: float = CANONICAL_K_FRACTION,
    ) -> None:
        self.config = config or Config()
        self.encoders = tuple(encoders)
        self.min_stratum_units = int(min_stratum_units)
        self.bootstrap_draws = int(bootstrap_draws)
        self.permutations = int(permutations)
        self.k_fraction = float(k_fraction)
        self.seg_analyzer = SegmentationTransferAnalyzer(
            self.config, encoders=self.encoders, boot_draws=self.bootstrap_draws
        )

    @staticmethod
    def cohen_kappa(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute Cohen's kappa between two boolean vectors."""
        arr_a = np.asarray(vec_a, dtype=bool)
        arr_b = np.asarray(vec_b, dtype=bool)
        p_obs = float((arr_a == arr_b).mean())
        pa, pb = float(arr_a.mean()), float(arr_b.mean())
        p_exp = pa * pb + (1.0 - pa) * (1.0 - pb)
        return float((p_obs - p_exp) / (1.0 - p_exp)) if p_exp < 1.0 else float("nan")

    def within_stratum_error_kappa(
        self,
        correct_a: np.ndarray,
        correct_b: np.ndarray,
        strata: np.ndarray,
    ) -> float:
        """Compute stratum-size-weighted Cohen's kappa between error masks."""
        weighted_sum = 0.0
        total_weight = 0
        for stratum in sorted(set(strata.tolist())):
            mask = strata == stratum
            count = int(mask.sum())
            if count < self.min_stratum_units:
                continue
            kap = self.cohen_kappa(~correct_a[mask], ~correct_b[mask])
            if np.isfinite(kap):
                weighted_sum += kap * count
                total_weight += count
        return (
            weighted_sum / float(total_weight)
            if total_weight
            else float("nan")
        )

    @staticmethod
    def leave_one_encoder_out_partial_range(
        target_by_pair: dict[tuple[str, str], float],
        agreement_by_pair: dict[tuple[str, str], float],
        covariates_by_pair: dict[tuple[str, str], tuple[float, float]],
        encoders: list[str] | tuple[str, ...],
    ) -> list[float]:
        """Compute [min, max] partial Spearman correlation when leaving out each encoder."""
        values: list[float] = []
        for omitted in encoders:
            pairs = [
                p
                for p in target_by_pair
                if omitted not in p
                and p in agreement_by_pair
                and np.isfinite(target_by_pair[p])
                and np.isfinite(agreement_by_pair[p])
            ]
            design = np.column_stack(
                [np.ones(len(pairs))]
                + [
                    rankdata([covariates_by_pair[p][j] for p in pairs])
                    for j in range(2)
                ]
            )

            def _resid(vec: np.ndarray, mat: np.ndarray = design) -> np.ndarray:
                return vec - mat @ np.linalg.lstsq(mat, vec, rcond=None)[0]

            rx = _resid(rankdata([target_by_pair[p] for p in pairs]))
            ry = _resid(rankdata([agreement_by_pair[p] for p in pairs]))
            values.append(float(pearsonr(rx, ry)[0]))
        return [min(values), max(values)]

    def evaluate(
        self,
        features_by_encoder: dict[str, np.ndarray],
        correct_by_encoder: dict[str, np.ndarray],
        predictions_by_encoder: dict[str, np.ndarray],
        strata: np.ndarray,
        *,
        k_mode: str = "rule",
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate H1 error kappa and H2 partial Spearman links on a classification task."""
        t0 = time.time()
        rng = np.random.default_rng(seed)
        encs = list(self.encoders)
        pairs = list(itertools.combinations(encs, 2))
        n_units = int(len(strata))

        kappa_by_pair = {
            p: self.within_stratum_error_kappa(
                correct_by_encoder[p[0]], correct_by_encoder[p[1]], strata
            )
            for p in pairs
        }
        ci_h1 = self.seg_analyzer.encoder_bootstrap_mean(
            kappa_by_pair, encs, rng, n_draws=self.bootstrap_draws
        )
        h1_block = {
            "mean_within_stratum_kappa": float(
                np.nanmean(list(kappa_by_pair.values()))
            ),
            "ci95_encoder_bootstrap": ci_h1,
            "per_pair": {f"{p[0]}|{p[1]}": v for p, v in kappa_by_pair.items()},
            "verdict": GradedAgreementAnalyzer.verdict_from_ci(ci_h1),
            "rule_method": (
                "supported if the 95% encoder-bootstrap interval of the mean "
                "within-stratum error kappa lies above 0"
            ),
        }

        hood = measure_neighbourhood(
            n_units, "mutual_knn", fraction=self.k_fraction
        )
        k_val = int(hood["k"]) if hood.get("estimable") else 0
        rule_small_k = k_mode == "rule" and k_val < 2
        hood_ck = measure_neighbourhood(
            n_units, "cknna", fraction=self.k_fraction
        )
        if k_mode == "rule":
            k_used = k_val
            rep_measures = self.seg_analyzer.four_measures_on_subsets(
                features_by_encoder, k_used
            )
            rep_ck_side = (
                self.seg_analyzer.four_measures_on_subsets(
                    features_by_encoder, int(hood_ck["k"])
                )["cknna"]
                if rule_small_k
                else {}
            )
            prov_ov = (
                None
                if self.k_fraction == CANONICAL_K_FRACTION
                else f"provisional k = max(round({self.k_fraction}*n), k_min)"
            )
            k_guards = [
                check_neighbourhood_rule(
                    n_units,
                    "mutual_knn",
                    k_used,
                    override=prov_ov,
                    where="ClassificationErrorConsistencyAnalyzer mutual_knn",
                ),
                check_neighbourhood_rule(
                    n_units,
                    "cknna",
                    int(hood_ck["k"]) if rule_small_k else k_used,
                    override=prov_ov,
                    where="ClassificationErrorConsistencyAnalyzer cknna",
                ),
            ]
        else:
            k_used = k_val if k_val >= 2 else 5
            rep_measures = self.seg_analyzer.four_measures_on_subsets(
                features_by_encoder, k_used
            )
            rep_ck_side = {}
            ov = (
                "legacy mode k = 5 fallback when rule k < 2"
                if k_val < 2
                else None
            )
            k_guards = [
                check_neighbourhood_rule(
                    n_units,
                    "mutual_knn",
                    k_used,
                    override=ov,
                    where="ClassificationErrorConsistencyAnalyzer legacy mutual_knn",
                ),
                check_neighbourhood_rule(
                    n_units,
                    "cknna",
                    k_used,
                    override=ov,
                    where="ClassificationErrorConsistencyAnalyzer legacy cknna",
                ),
            ]

        accuracies = {
            enc: float(correct_by_encoder[enc].mean()) for enc in encs
        }
        covariates = {
            p: (
                0.5 * (accuracies[p[0]] + accuracies[p[1]]),
                abs(accuracies[p[0]] - accuracies[p[1]]),
            )
            for p in pairs
        }
        same_pred = {
            p: float(
                np.mean(
                    predictions_by_encoder[p[0]] == predictions_by_encoder[p[1]]
                )
            )
            for p in pairs
        }

        h2_block: dict[str, Any] = {
            "k": k_used,
            "k_mode": k_mode,
            "a_error_kappa": {},
            "b_identical_predictions": {},
        }
        for target_name, target_pp in (
            ("a_error_kappa", kappa_by_pair),
            ("b_identical_predictions", same_pred),
        ):
            n_supported = 0
            for measure in MEASURES:
                is_side = rule_small_k and measure == "cknna"
                source = rep_ck_side if is_side else rep_measures[measure]
                sym_rep: dict[tuple[str, str], float] = {}
                for (ea, eb), val in source.items():
                    sym_rep[(ea, eb)] = val
                    sym_rep[(eb, ea)] = val
                partial = self.seg_analyzer.partial_spearman_link(
                    target_pp, sym_rep, covariates, encs, rng, perms=self.permutations
                )
                plain = self.seg_analyzer.spearman_link(
                    target_pp, sym_rep, encs, rng, perms=self.permutations
                )
                loeo = self.leave_one_encoder_out_partial_range(
                    target_pp, sym_rep, covariates, encs
                )
                crit_ok = bool(
                    partial.get("partial_spearman_rho", -1.0) > 0
                    and partial.get("permutation_p", 1.0) < 0.05
                    and loeo[0] > 0
                )
                if is_side:
                    h2_block[target_name][measure] = {
                        "estimable": False,
                        "category": "not_estimable_at_prespecified_k",
                        "k": k_used,
                        "criterion_met": False,
                        "partial": {},
                        "reason": "CKNNA is undefined below k = 2",
                        "reported_beside_not_counted": {
                            "k": int(hood_ck["k"]),
                            "category": hood_ck.get("category"),
                            "partial": partial,
                            "partial_loeo_range": loeo,
                            "plain": plain,
                            "would_meet_criterion": crit_ok,
                        },
                    }
                    continue
                n_supported += int(crit_ok)
                h2_block[target_name][measure] = {
                    "partial": partial,
                    "partial_loeo_range": loeo,
                    "plain": plain,
                    "criterion_met": crit_ok,
                }
            h2_block[target_name]["n_measures_meeting_criterion"] = n_supported
            all_neg = all(
                h2_block[target_name][m]["partial"].get(
                    "partial_spearman_rho", 0.0
                )
                < 0
                and h2_block[target_name][m]["partial"].get(
                    "permutation_p", 1.0
                )
                < 0.05
                for m in MEASURES
                if h2_block[target_name][m].get("partial")
            )
            h2_block[target_name]["verdict"] = (
                "supported"
                if n_supported >= 3
                else ("contradicted" if all_neg else "not supported")
            )

        return {
            "n_units": n_units,
            "encoders": encs,
            "accuracy_per_encoder": accuracies,
            "k_guard": k_guards,
            "H1": h1_block,
            "H2": h2_block,
            "verdicts": {
                "H1": h1_block["verdict"],
                "H2a": h2_block["a_error_kappa"]["verdict"],
                "H2b": h2_block["b_identical_predictions"]["verdict"],
            },
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }


class SegmentationErrorConsistencyAnalyzer:
    """Evaluates segmentation boundary-band error overlap and agreement links.

    Computes:
    - Median observed-over-expected error region overlap ratio inside the
      anatomical boundary band across the 120 encoder pairs, with 95%
      encoder-bootstrap confidence intervals.
    - Partial Spearman correlation between image-level and patch-level
      representational agreement and (a) within-stratum image error kappa and
      (b) predicted-mask Dice similarity, controlling for pair accuracies.
    """

    def __init__(
        self,
        config: Config | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
        bootstrap_draws: int = 2000,
        permutations: int = 2000,
    ) -> None:
        self.config = config or Config()
        self.encoders = tuple(encoders)
        self.bootstrap_draws = int(bootstrap_draws)
        self.permutations = int(permutations)
        self.cls_analyzer = ClassificationErrorConsistencyAnalyzer(
            self.config,
            encoders=self.encoders,
            bootstrap_draws=self.bootstrap_draws,
            permutations=self.permutations,
        )

    @staticmethod
    def encoder_bootstrap_median(
        values_by_pair: dict[tuple[str, str], float],
        encoders: list[str] | tuple[str, ...],
        rng: np.random.Generator,
        n_draws: int,
    ) -> list[float | None]:
        """Compute 95% encoder-bootstrap confidence interval for the pair median."""
        pairs = list(values_by_pair)
        pos = {enc: idx for idx, enc in enumerate(encoders)}
        medians: list[float] = []
        for _ in range(n_draws):
            sampled = set(
                rng.choice(
                    len(encoders), size=len(encoders), replace=True
                ).tolist()
            )
            kept = [
                values_by_pair[p]
                for p in pairs
                if pos[p[0]] in sampled
                and pos[p[1]] in sampled
                and np.isfinite(values_by_pair[p])
            ]
            if kept:
                medians.append(float(np.median(kept)))
        if not medians:
            return [None, None]
        return [
            float(np.percentile(medians, 2.5)),
            float(np.percentile(medians, 97.5)),
        ]

    def evaluate_h2_block(
        self,
        target_by_pair: dict[tuple[str, str], float],
        agreement_by_measure: dict[str, dict[tuple[str, str], float]],
        covariates_by_pair: dict[tuple[str, str], tuple[float, float]],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Evaluate H2 partial Spearman across the four agreement measures."""
        encs = list(self.encoders)
        block: dict[str, Any] = {}
        n_supported = 0
        for measure in MEASURES:
            rep = agreement_by_measure.get(measure)
            if not rep:
                block[measure] = {
                    "estimable": False,
                    "reason": "no per-pair agreement values",
                }
                continue
            partial = self.cls_analyzer.seg_analyzer.partial_spearman_link(
                target_by_pair,
                rep,
                covariates_by_pair,
                encs,
                rng,
                perms=self.permutations,
            )
            plain = self.cls_analyzer.seg_analyzer.spearman_link(
                target_by_pair, rep, encs, rng, perms=self.permutations
            )
            loeo = (
                self.cls_analyzer.leave_one_encoder_out_partial_range(
                    target_by_pair, rep, covariates_by_pair, encs
                )
                if partial.get("partial_spearman_rho") is not None
                else [None, None]
            )
            crit_ok = bool(
                partial.get("partial_spearman_rho", -1.0) > 0
                and partial.get("permutation_p", 1.0) < 0.05
                and loeo[0] is not None
                and loeo[0] > 0
            )
            n_supported += int(crit_ok)
            block[measure] = {
                "partial": partial,
                "partial_loeo_range": loeo,
                "plain": plain,
                "criterion_met": crit_ok,
            }
        block["n_measures_meeting_criterion"] = n_supported
        estimable = [m for m in MEASURES if block[m].get("partial")]
        if not estimable:
            block["verdict"] = "not estimable"
        elif n_supported >= 3:
            block["verdict"] = "supported"
        elif all(
            block[m]["partial"].get("partial_spearman_rho", 0.0) < 0
            and block[m]["partial"].get("permutation_p", 1.0) < 0.05
            for m in estimable
        ):
            block["verdict"] = "contradicted"
        else:
            block["verdict"] = "not supported"
        return block

    def evaluate(
        self,
        cohort: str,
        features_by_encoder: dict[str, np.ndarray],
        correct_by_encoder: dict[str, np.ndarray],
        strata: np.ndarray,
        part5_record: dict[str, Any],
        patch_agreement_by_measure: dict[str, dict[tuple[str, str], float]],
        *,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate segmentation H1 boundary-band overlap and H2 image/patch links."""
        t0 = time.time()
        rng = np.random.default_rng(seed)
        encs = list(self.encoders)
        pairs = list(itertools.combinations(encs, 2))
        n_images = int(len(strata))

        raw_dice: dict[tuple[str, str], float] = {}
        for k_str, val in (
            part5_record.get("predicted_mask_dice_pairs") or {}
        ).items():
            ea, eb = k_str.split("|")
            raw_dice[(ea, eb)] = float(val)
            raw_dice[(eb, ea)] = float(val)
        dice_by_pair = {p: raw_dice[p] for p in pairs if p in raw_dice}

        band = part5_record.get("boundary_band")
        ratio_by_pair: dict[tuple[str, str], float] = {}
        if int(part5_record.get("revision", 1)) >= 2 and band:
            for k_str, entry in band["overlap_in_band"].items():
                ea, eb = k_str.split("|")
                if ea in encs and eb in encs:
                    ratio_by_pair[(ea, eb)] = float(entry["ratio"])
        ci_h1 = self.encoder_bootstrap_median(
            ratio_by_pair, encs, rng, self.bootstrap_draws
        )
        h1_block = {
            "median_ratio_in_band": float(
                np.nanmedian(list(ratio_by_pair.values()))
            ),
            "ci95_encoder_bootstrap_of_median": ci_h1,
            "band_width_px": band["band_width_px"] if band else None,
            "band_fraction_of_common_region": (
                band["band_fraction_of_common_region"] if band else None
            ),
            "whole_region_median_ratio": (
                part5_record.get("error_region_summary") or {}
            ).get("ratio_median"),
            "verdict": (
                "supported"
                if ci_h1[0] is not None and ci_h1[0] > 1.0
                else (
                    "contradicted"
                    if ci_h1[1] is not None and ci_h1[1] < 1.0
                    else "not supported"
                )
            ),
        }

        kappa_by_pair = {
            p: self.cls_analyzer.within_stratum_error_kappa(
                correct_by_encoder[p[0]], correct_by_encoder[p[1]], strata
            )
            for p in pairs
        }
        accuracies = {
            enc: float(correct_by_encoder[enc].mean()) for enc in encs
        }
        covariates = {
            p: (
                0.5 * (accuracies[p[0]] + accuracies[p[1]]),
                abs(accuracies[p[0]] - accuracies[p[1]]),
            )
            for p in pairs
        }

        frac = self.cls_analyzer.k_fraction
        hood = measure_neighbourhood(n_images, "mutual_knn", fraction=frac)
        hood_ck = measure_neighbourhood(n_images, "cknna", fraction=frac)
        k_img = int(hood["k"])
        k_ck = int(hood_ck["k"])
        rep_img = self.cls_analyzer.seg_analyzer.four_measures_on_subsets(
            features_by_encoder, k_img
        )
        if k_ck != k_img:
            rep_img["cknna"] = (
                self.cls_analyzer.seg_analyzer.four_measures_on_subsets(
                    features_by_encoder, k_ck, spectral=False
                )["cknna"]
            )
        prov_ov = (
            None
            if frac == CANONICAL_K_FRACTION
            else f"provisional k = max(round({frac}*n), k_min)"
        )
        k_guards = [
            check_neighbourhood_rule(
                n_images,
                "mutual_knn",
                k_img,
                override=prov_ov,
                where="SegmentationErrorConsistencyAnalyzer image mutual_knn",
            ),
            check_neighbourhood_rule(
                n_images,
                "cknna",
                k_ck,
                override=prov_ov,
                where="SegmentationErrorConsistencyAnalyzer image cknna",
            ),
        ]
        reps_img_sym = {
            m: {
                **{(ea, eb): v for (ea, eb), v in d.items()},
                **{(eb, ea): v for (ea, eb), v in d.items()},
            }
            for m, d in rep_img.items()
        }

        h2_block = {
            "k_image": k_img,
            "k_image_cknna": k_ck,
            "image_level": {
                "a_error_kappa": self.evaluate_h2_block(
                    kappa_by_pair, reps_img_sym, covariates, rng
                ),
                "b_predicted_mask_dice": self.evaluate_h2_block(
                    dice_by_pair, reps_img_sym, covariates, rng
                ),
            },
            "patch_level": {
                "a_error_kappa": self.evaluate_h2_block(
                    kappa_by_pair, patch_agreement_by_measure, covariates, rng
                ),
                "b_predicted_mask_dice": self.evaluate_h2_block(
                    dice_by_pair, patch_agreement_by_measure, covariates, rng
                ),
            },
        }
        return {
            "cohort": cohort,
            "n_images": n_images,
            "encoders": encs,
            "accuracy_iou080_per_encoder": accuracies,
            "errors_per_encoder": {
                e: int((~correct_by_encoder[e]).sum()) for e in encs
            },
            "strata_counts": {
                h: int((strata == h).sum())
                for h in sorted(set(strata.tolist()))
            },
            "k_guard": k_guards,
            "H1": h1_block,
            "H2": h2_block,
            "verdicts": {
                "H1": h1_block["verdict"],
                "H2a": h2_block["image_level"]["a_error_kappa"]["verdict"],
                "H2b": h2_block["image_level"]["b_predicted_mask_dice"][
                    "verdict"
                ],
                "H2a_patch": h2_block["patch_level"][
                    "a_error_kappa"
                ]["verdict"],
                "H2b_patch": h2_block["patch_level"][
                    "b_predicted_mask_dice"
                ]["verdict"],
            },
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }
