# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Graded task correctness versus representational agreement analyzers.

Provides class-based implementations for:
- Within-stratum graded correctness-versus-agreement correlation across
  classification, few-shot, whole-image segmentation, and grid-cell
  segmentation tasks (:class:`GradedAgreementAnalyzer`).
- Whole-image segmentation IoU correctness threshold sweeps and continuous
  IoU grading (:class:`SegmentationThresholdSweepAnalyzer`).
- Neighbourhood multiplier sensitivity grids across fractional and fixed
  neighbourhood sizes (:class:`NeighbourhoodGridAnalyzer`).
"""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.stats import binomtest, spearmanr
from sklearn.neighbors import NearestNeighbors

from ...config import Config
from ...config.frozen import (
    CANONICAL_K_FRACTION,
    check_neighbourhood_rule,
    measure_neighbourhood,
)
from ...config.runtime import realised_threads, thread_pool_value
from ..capacity.resnet_series import PANEL_ENCODERS

MIN_STRATUM_UNITS: int = 30
DEFAULT_BOOTSTRAP_DRAWS: int = 2000
DEFAULT_PERMUTATIONS: int = 2000
DEFAULT_SHUFFLES: int = 10


class GradedAgreementAnalyzer:
    """Evaluates whether representational agreement increases with task correctness.

    Computes per-unit mutual nearest-neighbour overlap in the standardised
    150-component unwhitened cohort space (excluding same-patient neighbours at
    image level and same-image neighbours at grid-cell level), then evaluates:
    - Stratified Spearman correlation between agreement and number of correct
      probes, with patient-cluster bootstrap 95% confidence intervals and
      patient-donor permutation p-values.
    - Per-encoder own-error agreement difference (correct minus wrong units)
      with one-sided sign test and encoder-bootstrap confidence intervals.
    - Distance-to-stratum-centroid residualised correlation and descriptive
      centroid spread tables.
    """

    def __init__(
        self,
        config: Config | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
        min_stratum_units: int = MIN_STRATUM_UNITS,
        bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
        permutations: int = DEFAULT_PERMUTATIONS,
        shuffles: int = DEFAULT_SHUFFLES,
        k_fraction: float = CANONICAL_K_FRACTION,
    ) -> None:
        self.config = config or Config()
        self.encoders = tuple(encoders)
        self.min_stratum_units = int(min_stratum_units)
        self.bootstrap_draws = int(bootstrap_draws)
        self.permutations = int(permutations)
        self.shuffles = int(shuffles)
        self.k_fraction = float(k_fraction)

    _RAW_KNN_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, int]] = {}

    @classmethod
    def _raw_knn_indices(
        cls, features: np.ndarray, n_query: int
    ) -> np.ndarray:
        """Return cached brute-force L2-normalised nearest-neighbour indices."""
        key = (id(features), features.shape[0], features.shape[1])
        cached = cls._RAW_KNN_CACHE.get(key)
        if cached is not None and cached[1] >= n_query:
            return cached[0][:, :n_query]
        normed = features / (
            np.linalg.norm(features, axis=1, keepdims=True) + 1e-12
        )
        indices = (
            NearestNeighbors(n_neighbors=n_query, algorithm="brute", n_jobs=-1)
            .fit(normed)
            .kneighbors(normed, return_distance=False)
        )
        if len(cls._RAW_KNN_CACHE) >= 32:
            cls._RAW_KNN_CACHE.clear()
        cls._RAW_KNN_CACHE[key] = (indices, n_query)
        return indices

    @classmethod
    def knn_excluding_groups(
        cls,
        features: np.ndarray,
        groups: np.ndarray,
        k: int,
        *,
        perm: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Find top-k Euclidean neighbours on L2-normalised rows excluding same group."""
        n_rows = len(features)
        group_arr = np.asarray(groups)
        max_group = int(
            np.bincount(np.unique(group_arr, return_inverse=True)[1]).max()
        )
        n_query = min(n_rows, int(k) + max_group + 1)
        base_indices = cls._raw_knn_indices(features, n_query)
        if perm is not None:
            inv_perm = np.empty_like(perm)
            inv_perm[perm] = np.arange(n_rows)
            indices = inv_perm[base_indices[perm]]
        else:
            indices = base_indices
        out = np.full((n_rows, int(k)), -1, dtype=np.int64)
        same_group_share = 0.0
        for row_idx in range(n_rows):
            candidates = indices[row_idx][indices[row_idx] != row_idx]
            if k:
                same_group_share += float(
                    np.mean(group_arr[candidates[:k]] == group_arr[row_idx])
                )
            kept = candidates[group_arr[candidates] != group_arr[row_idx]][:k]
            out[row_idx, : len(kept)] = kept
        return out, same_group_share / float(n_rows)

    @staticmethod
    def neighbour_overlap(
        neighbours_a: np.ndarray, neighbours_b: np.ndarray, k: int
    ) -> np.ndarray:
        """Compute per-unit fraction of shared k-nearest neighbours."""
        if k <= 30:
            matches = (
                neighbours_a[:, :, None] == neighbours_b[:, None, :]
            ) & (neighbours_a[:, :, None] >= 0)
            return matches.any(axis=2).sum(axis=1) / float(k)
        n_units = neighbours_a.shape[0]

        def _adjacency(nbrs: np.ndarray) -> sparse.csr_matrix:
            rows = np.repeat(np.arange(n_units), nbrs.shape[1])
            cols = nbrs.ravel()
            valid = cols >= 0
            return sparse.csr_matrix(
                (
                    np.ones(valid.sum(), dtype=np.float32),
                    (rows[valid], cols[valid]),
                ),
                shape=(n_units, n_units),
            )

        return np.asarray(
            _adjacency(neighbours_a).multiply(_adjacency(neighbours_b)).sum(1)
        ).ravel() / float(k)

    @classmethod
    def unit_agreement_scores(
        cls,
        neighbours_by_encoder: dict[str, np.ndarray],
        encoders: list[str] | tuple[str, ...],
        k: int,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute panel-mean and per-encoder unit agreement vectors."""
        pairs = list(itertools.combinations(encoders, 2))
        overlaps = {
            pair: cls.neighbour_overlap(
                neighbours_by_encoder[pair[0]],
                neighbours_by_encoder[pair[1]],
                k,
            )
            for pair in pairs
        }
        panel_score = np.mean(np.stack(list(overlaps.values())), axis=0)
        per_encoder = {
            enc: np.mean(
                np.stack([overlaps[p] for p in pairs if enc in p]), axis=0
            )
            for enc in encoders
        }
        return panel_score, per_encoder

    @staticmethod
    def spearman_corr(vec_x: np.ndarray, vec_y: np.ndarray) -> float:
        """Compute Spearman rank correlation with constant-input guard."""
        if len(vec_x) < 3 or np.std(vec_x) == 0.0 or np.std(vec_y) == 0.0:
            return float("nan")
        return float(spearmanr(vec_x, vec_y)[0])

    def stratified_spearman(
        self,
        scores: np.ndarray,
        correctness: np.ndarray,
        strata: np.ndarray,
    ) -> tuple[float, dict[str, dict[str, Any]]]:
        """Compute size-weighted within-stratum Spearman correlation."""
        per_stratum: dict[str, dict[str, Any]] = {}
        weighted_sum = 0.0
        total_weight = 0
        for stratum in sorted(set(strata.tolist())):
            mask = strata == stratum
            count = int(mask.sum())
            if count < self.min_stratum_units:
                per_stratum[stratum] = {
                    "rho": None,
                    "n": count,
                    "estimable": False,
                    "reason": f"fewer than {self.min_stratum_units} units",
                }
                continue
            rho = self.spearman_corr(scores[mask], correctness[mask])
            per_stratum[stratum] = {"rho": rho, "n": count}
            if np.isfinite(rho):
                weighted_sum += rho * count
                total_weight += count
        pooled = (
            weighted_sum / float(total_weight)
            if total_weight
            else float("nan")
        )
        return pooled, per_stratum

    @staticmethod
    def patient_cluster_bootstrap(
        scores: np.ndarray,
        correctness: np.ndarray,
        strata: np.ndarray,
        groups: np.ndarray,
        rng: np.random.Generator,
        draws: int,
        statistic_fn,
    ) -> list[float | None]:
        """Resample patient clusters with replacement and return 95% percentile CI."""
        unique_groups = np.unique(groups)
        idx_by_group = {
            g: np.flatnonzero(groups == g) for g in unique_groups
        }
        replicates: list[float] = []
        for _ in range(draws):
            picked = np.concatenate(
                [
                    idx_by_group[g]
                    for g in rng.choice(
                        unique_groups, size=len(unique_groups), replace=True
                    )
                ]
            )
            replicates.append(
                statistic_fn(
                    scores[picked], correctness[picked], strata[picked]
                )
            )
        valid = np.asarray(replicates, dtype=float)
        valid = valid[np.isfinite(valid)]
        if len(valid) == 0:
            return [None, None]
        return [
            float(np.percentile(valid, 2.5)),
            float(np.percentile(valid, 97.5)),
        ]

    def permutation_p_value(
        self,
        scores: np.ndarray,
        correctness: np.ndarray,
        strata: np.ndarray,
        groups: np.ndarray,
        rng: np.random.Generator,
        permutations: int,
        observed_rho: float,
    ) -> tuple[float, int]:
        """Permute correctness across patient clusters within each stratum."""
        blocks: list[tuple[np.ndarray, int, list[Any], dict[Any, np.ndarray], dict[Any, np.ndarray]]] = []
        for stratum in sorted(set(strata.tolist())):
            mask_idx = np.flatnonzero(strata == stratum)
            stratum_groups = groups[mask_idx]
            by_group = {
                g: mask_idx[stratum_groups == g]
                for g in np.unique(stratum_groups)
            }
            donor_vals = {g: correctness[idx] for g, idx in by_group.items()}
            blocks.append(
                (mask_idx, len(mask_idx), list(by_group), by_group, donor_vals)
            )
        null_draws: list[float] = []
        for _ in range(permutations):
            perm_corr = correctness.copy()
            for _, _, patients, by_group, donor_vals in blocks:
                donors = rng.permutation(patients)
                for pat, donor in zip(patients, donors):
                    target_idx = by_group[pat]
                    perm_corr[target_idx] = rng.choice(
                        donor_vals[donor],
                        size=len(target_idx),
                        replace=True,
                    )
            weighted_sum = 0.0
            total_weight = 0
            for mask_idx, count, _, _, _ in blocks:
                if count < self.min_stratum_units:
                    continue
                rho = self.spearman_corr(scores[mask_idx], perm_corr[mask_idx])
                if np.isfinite(rho):
                    weighted_sum += rho * count
                    total_weight += count
            null_draws.append(
                weighted_sum / float(total_weight)
                if total_weight
                else float("nan")
            )
        valid = np.asarray(null_draws, dtype=float)
        valid = valid[np.isfinite(valid)]
        p_val = float(
            (np.sum(np.abs(valid) >= abs(observed_rho)) + 1)
            / (len(valid) + 1)
        )
        return p_val, int(len(valid))

    @staticmethod
    def agreement_curve_by_correctness(
        scores: np.ndarray,
        correctness: np.ndarray,
        groups: np.ndarray,
        rng: np.random.Generator,
        draws: int,
    ) -> dict[str, dict[str, Any]]:
        """Compute mean agreement and patient-bootstrap CI at each correctness level."""
        out: dict[str, dict[str, Any]] = {}
        for level in sorted(set(correctness.tolist())):
            mask = correctness == level
            if int(mask.sum()) < 1:
                continue
            level_groups = groups[mask]
            unique_groups = np.unique(level_groups)
            by_group = {
                g: np.flatnonzero(level_groups == g) for g in unique_groups
            }
            level_scores = scores[mask]
            replicates = []
            for _ in range(draws):
                picked = np.concatenate(
                    [
                        by_group[g]
                        for g in rng.choice(
                            unique_groups,
                            size=len(unique_groups),
                            replace=True,
                        )
                    ]
                )
                replicates.append(float(level_scores[picked].mean()))
            key = (
                str(int(level))
                if float(level).is_integer()
                else str(level)
            )
            out[key] = {
                "n": int(mask.sum()),
                "n_patients": int(len(unique_groups)),
                "mean_s": float(level_scores.mean()),
                "ci95_patient_bootstrap": [
                    float(np.percentile(replicates, 2.5)),
                    float(np.percentile(replicates, 97.5)),
                ],
            }
        return out

    @staticmethod
    def residualise_within_stratum(
        scores: np.ndarray, strata: np.ndarray, covariates: np.ndarray
    ) -> np.ndarray:
        """Regress covariates out of ``scores`` separately within each stratum."""
        residuals = scores.copy()
        for stratum in sorted(set(strata.tolist())):
            mask = strata == stratum
            design = np.column_stack([np.ones(int(mask.sum())), covariates[mask]])
            beta = np.linalg.lstsq(design, scores[mask], rcond=None)[0]
            residuals[mask] = scores[mask] - design @ beta
        return residuals

    @staticmethod
    def descriptive_spread_table(
        features_by_encoder: dict[str, np.ndarray],
        encoders: list[str] | tuple[str, ...],
        correctness: np.ndarray,
        strata: np.ndarray,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Compute mean Euclidean distance to the stratum centroid per correctness count."""
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for stratum in sorted(set(strata.tolist())):
            mask = strata == stratum
            levels = sorted(set(correctness[mask].tolist()))
            raw: dict[Any, list[float]] = {lvl: [] for lvl in levels}
            rel: dict[Any, list[float]] = {lvl: [] for lvl in levels}
            for enc in encoders:
                mat = features_by_encoder[enc][mask]
                dists = np.linalg.norm(mat - mat.mean(axis=0), axis=1)
                mean_dist = float(dists.mean()) if dists.mean() > 0 else 1.0
                for lvl in levels:
                    sel = correctness[mask] == lvl
                    raw[lvl].append(float(dists[sel].mean()))
                    rel[lvl].append(float(dists[sel].mean() / mean_dist))
            out[stratum] = {
                (str(int(lvl)) if float(lvl).is_integer() else str(lvl)): {
                    "n": int((correctness[mask] == lvl).sum()),
                    "mean_distance_to_stratum_centroid": float(
                        np.mean(raw[lvl])
                    ),
                    "relative_to_stratum_mean": float(np.mean(rel[lvl])),
                }
                for lvl in levels
            }
        return out

    @staticmethod
    def relative_stratum_distance(
        features_by_encoder: dict[str, np.ndarray],
        encoders: list[str] | tuple[str, ...],
        strata: np.ndarray,
    ) -> np.ndarray:
        """Compute each unit's relative distance to its stratum centroid averaged over encoders."""
        accum = np.zeros(len(strata), dtype=float)
        for enc in encoders:
            enc_dist = np.zeros(len(strata), dtype=float)
            for stratum in sorted(set(strata.tolist())):
                mask = strata == stratum
                mat = features_by_encoder[enc][mask]
                dists = np.linalg.norm(mat - mat.mean(axis=0), axis=1)
                denom = float(dists.mean()) if dists.mean() > 0 else 1.0
                enc_dist[mask] = dists / denom
            accum += enc_dist
        return accum / float(len(encoders))

    def extreme_correctness_contrast(
        self,
        scores: np.ndarray,
        correctness: np.ndarray,
        strata: np.ndarray,
        high_min: int = 16,
        low_max: int = 13,
    ) -> float:
        """Compute within-stratum mean agreement on all-correct minus <=low_max units."""
        weighted_sum = 0.0
        total_weight = 0
        for stratum in sorted(set(strata.tolist())):
            mask = strata == stratum
            count = int(mask.sum())
            if count < self.min_stratum_units:
                continue
            high_vals = scores[mask & (correctness >= high_min)]
            low_vals = scores[mask & (correctness <= low_max)]
            if len(high_vals) and len(low_vals):
                weighted_sum += float(high_vals.mean() - low_vals.mean()) * count
                total_weight += count
        return (
            weighted_sum / float(total_weight)
            if total_weight
            else float("nan")
        )

    def extreme_correctness_contrast_per_stratum(
        self,
        scores: np.ndarray,
        correctness: np.ndarray,
        strata: np.ndarray,
        high_min: int = 16,
        low_max: int = 13,
    ) -> dict[str, dict[str, Any]]:
        """Return per-stratum breakdown of all-correct minus <=low_max agreement."""
        out: dict[str, dict[str, Any]] = {}
        for stratum in sorted(set(strata.tolist())):
            mask = strata == stratum
            count = int(mask.sum())
            high_vals = scores[mask & (correctness >= high_min)]
            low_vals = scores[mask & (correctness <= low_max)]
            out[stratum] = {
                "n": count,
                "n_all16": int(len(high_vals)),
                "n_le13": int(len(low_vals)),
                "difference": (
                    float(high_vals.mean() - low_vals.mean())
                    if len(high_vals) and len(low_vals)
                    else None
                ),
                "estimable": bool(
                    count >= self.min_stratum_units
                    and len(high_vals)
                    and len(low_vals)
                ),
            }
        return out

    @staticmethod
    def count_positive_strata(
        per_stratum: dict[str, dict[str, Any]]
    ) -> dict[str, int]:
        """Count estimable strata with strictly positive correlation."""
        estimable = [
            entry
            for entry in per_stratum.values()
            if entry.get("rho") is not None and np.isfinite(entry["rho"])
        ]
        return {
            "n_positive": int(sum(1 for e in estimable if e["rho"] > 0)),
            "n_estimable": int(len(estimable)),
        }

    @staticmethod
    def verdict_from_ci(
        ci: list[float | None] | None, extra_criterion: bool = True
    ) -> str:
        """Apply the pre-specified hypothesis verdict rule to a 95% CI."""
        if ci is None or ci[0] is None or ci[1] is None:
            return "not estimable"
        if ci[0] > 0 and extra_criterion:
            return "supported"
        if ci[1] < 0:
            return "contradicted"
        return "not supported"

    def evaluate_own_error_difference(
        self,
        per_encoder_scores: dict[str, np.ndarray],
        correct_by_encoder: dict[str, np.ndarray],
        encoders: list[str] | tuple[str, ...],
        strata: np.ndarray,
        rng: np.random.Generator,
        bootstrap_draws: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate whether each encoder agrees less with others on units where it is wrong."""
        draws = (
            self.bootstrap_draws
            if bootstrap_draws is None
            else int(bootstrap_draws)
        )
        diffs_by_enc: dict[str, float] = {}
        diffs_by_enc_stratum: dict[str, dict[str, float]] = {}
        for enc in encoders:
            weighted_sum = 0.0
            total_weight = 0
            diffs_by_enc_stratum[enc] = {}
            for stratum in sorted(set(strata.tolist())):
                mask = strata == stratum
                count = int(mask.sum())
                if count < self.min_stratum_units:
                    continue
                right_vals = per_encoder_scores[enc][
                    mask & correct_by_encoder[enc]
                ]
                wrong_vals = per_encoder_scores[enc][
                    mask & ~correct_by_encoder[enc]
                ]
                if len(right_vals) and len(wrong_vals):
                    diff = float(right_vals.mean() - wrong_vals.mean())
                    weighted_sum += diff * count
                    total_weight += count
                    diffs_by_enc_stratum[enc][stratum] = diff
            diffs_by_enc[enc] = (
                weighted_sum / float(total_weight)
                if total_weight
                else float("nan")
            )
        valid_vals = np.array(
            [v for v in diffs_by_enc.values() if np.isfinite(v)], dtype=float
        )
        n_pos = int((valid_vals > 0).sum())
        p_sign = (
            float(
                binomtest(
                    n_pos, len(valid_vals), 0.5, alternative="greater"
                ).pvalue
            )
            if len(valid_vals)
            else float("nan")
        )
        boot_means = (
            [
                float(
                    np.mean(
                        rng.choice(
                            valid_vals, size=len(valid_vals), replace=True
                        )
                    )
                )
                for _ in range(draws)
            ]
            if len(valid_vals)
            else []
        )
        ci = (
            [
                float(np.percentile(boot_means, 2.5)),
                float(np.percentile(boot_means, 97.5)),
            ]
            if boot_means
            else [None, None]
        )
        criterion_ok = n_pos >= 12 and p_sign < 0.05
        per_stratum: dict[str, dict[str, Any]] = {}
        for stratum in sorted(set(strata.tolist())):
            s_vals = np.array(
                [
                    diffs_by_enc_stratum[e][stratum]
                    for e in encoders
                    if stratum in diffs_by_enc_stratum[e]
                ],
                dtype=float,
            )
            if len(s_vals):
                s_boot = [
                    float(
                        np.mean(
                            rng.choice(s_vals, size=len(s_vals), replace=True)
                        )
                    )
                    for _ in range(draws)
                ]
                per_stratum[stratum] = {
                    "mean_difference": float(s_vals.mean()),
                    "n_positive": int((s_vals > 0).sum()),
                    "n_encoders": int(len(s_vals)),
                    "ci95_encoder_bootstrap": [
                        float(np.percentile(s_boot, 2.5)),
                        float(np.percentile(s_boot, 97.5)),
                    ],
                }
            else:
                per_stratum[stratum] = {"estimable": False}
        return {
            "per_encoder_difference_right_minus_wrong": diffs_by_enc,
            "per_stratum": per_stratum,
            "mean_difference": (
                float(valid_vals.mean()) if len(valid_vals) else None
            ),
            "ci95_encoder_bootstrap": ci,
            "n_positive": n_pos,
            "n_encoders": int(len(valid_vals)),
            "sign_test_p_one_sided": p_sign,
            "verdict": self.verdict_from_ci(ci, criterion_ok),
            "rule_method": (
                "supported if positive for >= 12 of 16 encoders (sign test p < 0.05) "
                "and the 95% encoder-bootstrap CI of the mean difference lies above 0"
            ),
        }

    def analyse_correlation_block(
        self,
        scores: np.ndarray,
        correctness: np.ndarray,
        strata: np.ndarray,
        groups: np.ndarray,
        rng: np.random.Generator,
        bootstrap_draws: int | None = None,
        permutations: int | None = None,
    ) -> dict[str, Any]:
        """Compute stratified Spearman, patient-cluster CI, and permutation p-value."""
        draws = (
            self.bootstrap_draws
            if bootstrap_draws is None
            else int(bootstrap_draws)
        )
        perms = (
            self.permutations if permutations is None else int(permutations)
        )
        rho, per_stratum = self.stratified_spearman(
            scores, correctness, strata
        )
        ci = self.patient_cluster_bootstrap(
            scores,
            correctness,
            strata,
            groups,
            rng,
            draws,
            lambda x, y, z: self.stratified_spearman(x, y, z)[0],
        )
        p_val, n_perm = self.permutation_p_value(
            scores, correctness, strata, groups, rng, perms, rho
        )
        return {
            "stratified_spearman": rho,
            "ci95_patient_cluster_bootstrap": ci,
            "permutation_p": p_val,
            "n_permutations": n_perm,
            "per_stratum": per_stratum,
        }

    def evaluate_task(
        self,
        task_name: str,
        features_by_encoder: dict[str, np.ndarray],
        correct_by_encoder: dict[str, np.ndarray],
        correctness_count: np.ndarray,
        secondary_target: np.ndarray,
        groups: np.ndarray,
        exclusion_ids: np.ndarray,
        strata: np.ndarray,
        stratum_names: dict[str, str],
        *,
        secondary_name: str = "mean probability of the true class",
        content_audit_stats: np.ndarray | None = None,
        iou_threshold: float = 0.80,
        compute_k5_arm: bool = True,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run the full graded correctness-versus-agreement evaluation on a task."""
        t0 = time.time()
        rng = np.random.default_rng(seed)
        encs = list(self.encoders)
        n_units = int(len(groups))
        hood = measure_neighbourhood(
            n_units, "mutual_knn", fraction=self.k_fraction
        )
        k_rule = int(hood["k"]) if hood.get("estimable") else 0

        rec: dict[str, Any] = {
            "task": task_name,
            "n_units": n_units,
            "n_patients": int(len(np.unique(groups))),
            "encoders": encs,
            "k_rule": k_rule,
            "k_fraction": float(self.k_fraction),
            "k_rule_value": float(self.k_fraction * n_units),
            "stratum_names": stratum_names,
            "correctness_distribution": {
                str(int(v)) if float(v).is_integer() else str(v): int(
                    (correctness_count == v).sum()
                )
                for v in sorted(set(correctness_count.tolist()))
            },
            "strata_counts": {
                h: int((strata == h).sum())
                for h in sorted(set(strata.tolist()))
            },
            "descriptive_spread_by_stratum_and_correct_count": (
                self.descriptive_spread_table(
                    features_by_encoder, encs, correctness_count, strata
                )
            ),
            "k_guard": [],
            "arms": {},
        }

        arms_to_run: list[tuple[str, int]] = [("k_rule", k_rule)]
        if compute_k5_arm:
            arms_to_run.append(("k5", 5))

        for arm_name, kk in arms_to_run:
            if kk < 1:
                rec["arms"][arm_name] = {
                    "estimable": False,
                    "category": "not_estimable_at_prespecified_k",
                    "k": kk,
                }
                continue
            rec["k_guard"].append(
                check_neighbourhood_rule(
                    n_units,
                    "mutual_knn",
                    kk,
                    where=f"graded_agreement {arm_name} arm",
                    override=(
                        None
                        if (
                            arm_name == "k_rule"
                            and self.k_fraction == CANONICAL_K_FRACTION
                        )
                        else (
                            f"provisional k = max(round({self.k_fraction}*n), 1)"
                            if arm_name == "k_rule"
                            else "pre-specified secondary arm k = 5 (test plan 12 Nov), "
                            "reported beside the rule's k, no verdict"
                        )
                    ),
                )
            )
            nbrs_by_enc: dict[str, np.ndarray] = {}
            same_share: dict[str, float] = {}
            for enc in encs:
                nbrs_by_enc[enc], same_share[enc] = self.knn_excluding_groups(
                    features_by_encoder[enc], exclusion_ids, kk
                )
            panel_score, per_enc_scores = self.unit_agreement_scores(
                nbrs_by_enc, encs, kk
            )
            chance_draws: list[float] = []
            for _ in range(self.shuffles):
                nbrs_shuf: dict[str, np.ndarray] = {}
                for enc in encs:
                    perm = rng.permutation(n_units)
                    nbrs_shuf[enc], _ = self.knn_excluding_groups(
                        features_by_encoder[enc],
                        exclusion_ids,
                        kk,
                        perm=perm,
                    )
                chance_draws.append(
                    float(
                        self.unit_agreement_scores(nbrs_shuf, encs, kk)[0].mean()
                    )
                )

            primary_block = self.analyse_correlation_block(
                panel_score, correctness_count, strata, groups, rng
            )
            secondary_block = (
                self.analyse_correlation_block(
                    panel_score, secondary_target, strata, groups, rng
                )
                if np.isfinite(secondary_target).all()
                else {"estimable": False, "reason": secondary_name}
            )
            curve_block = self.agreement_curve_by_correctness(
                panel_score,
                correctness_count,
                groups,
                rng,
                self.bootstrap_draws,
            )
            per_enc_block: dict[str, dict[str, Any]] = {}
            for enc in encs:
                r_enc, p_enc = self.stratified_spearman(
                    per_enc_scores[enc], correctness_count, strata
                )
                ci_enc = self.patient_cluster_bootstrap(
                    per_enc_scores[enc],
                    correctness_count,
                    strata,
                    groups,
                    rng,
                    min(self.bootstrap_draws, 500),
                    lambda x, y, z: self.stratified_spearman(x, y, z)[0],
                )
                per_enc_block[enc] = {
                    "stratified_spearman": r_enc,
                    "per_stratum": p_enc,
                    "ci95_patient_cluster_bootstrap": ci_enc,
                    "bootstrap_draws": min(self.bootstrap_draws, 500),
                }
            n_pos_enc = sum(
                1
                for x in per_enc_block.values()
                if x["stratified_spearman"] is not None
                and x["stratified_spearman"] > 0
            )
            primary_block["n_encoders_positive"] = n_pos_enc
            primary_block["verdict_H3"] = self.verdict_from_ci(
                primary_block["ci95_patient_cluster_bootstrap"],
                n_pos_enc >= 12,
            )
            primary_block["strata_positive"] = self.count_positive_strata(
                primary_block["per_stratum"]
            )

            contrast_val = self.extreme_correctness_contrast(
                panel_score, correctness_count, strata
            )
            contrast_ci = self.patient_cluster_bootstrap(
                panel_score,
                correctness_count,
                strata,
                groups,
                rng,
                self.bootstrap_draws,
                self.extreme_correctness_contrast,
            )
            h3b_block = self.evaluate_own_error_difference(
                per_enc_scores,
                correct_by_encoder,
                encs,
                strata,
                rng,
                self.bootstrap_draws,
            )
            dist = self.relative_stratum_distance(
                features_by_encoder, encs, strata
            )
            resid_d = self.residualise_within_stratum(
                panel_score, strata, dist[:, None]
            )
            dc_block = self.analyse_correlation_block(
                resid_d, correctness_count, strata, groups, rng
            )
            dc_block["strata_positive"] = self.count_positive_strata(
                dc_block["per_stratum"]
            )

            arm_rec: dict[str, Any] = {
                "k": kk,
                "score_mean": float(panel_score.mean()),
                "chance_per_pair_k_over_n_minus_1": float(kk)
                / float(n_units - 1),
                "chance_all_encoders_shuffled_mean": float(
                    np.mean(chance_draws)
                ),
                "chance_shuffles": chance_draws,
                "same_patient_neighbour_share_unrestricted": {
                    e: float(v) for e, v in same_share.items()
                },
                "primary_correct_count": primary_block,
                "secondary_mean_true_class_probability": secondary_block,
                "secondary_name": secondary_name,
                "curve_mean_s_by_correct_count": curve_block,
                "per_encoder": per_enc_block,
                "contrast_all16_minus_le13": {
                    "difference": contrast_val,
                    "ci95_patient_cluster_bootstrap": contrast_ci,
                    "per_stratum": self.extreme_correctness_contrast_per_stratum(
                        panel_score, correctness_count, strata
                    ),
                },
                "H3b_own_errors": h3b_block,
                "H3c_distance_controlled": dc_block,
            }

            if content_audit_stats is not None:
                valid_ca = np.isfinite(content_audit_stats).all(axis=1)
                z_std = (
                    content_audit_stats[valid_ca]
                    - content_audit_stats[valid_ca].mean(axis=0)
                ) / (content_audit_stats[valid_ca].std(axis=0) + 1e-12)
                resid_ca = self.residualise_within_stratum(
                    panel_score[valid_ca], strata[valid_ca], z_std
                )
                ca_block = self.analyse_correlation_block(
                    resid_ca,
                    correctness_count[valid_ca],
                    strata[valid_ca],
                    groups[valid_ca],
                    rng,
                )
                ca_block["n_units_finite_stats"] = int(valid_ca.sum())
                ca_block["strata_positive"] = self.count_positive_strata(
                    ca_block["per_stratum"]
                )
                arm_rec["secondary_content_audit_residualised"] = ca_block

            rec["arms"][arm_name] = arm_rec

        prim = rec["arms"].get("k_rule", {})
        use = (
            prim
            if prim.get("estimable", True) and "primary_correct_count" in prim
            else rec["arms"].get("k5", {})
        )
        rec["verdicts"] = {
            "H3": (use.get("primary_correct_count") or {}).get(
                "verdict_H3", "not estimable"
            ),
            "H3_strata_positive": (
                use.get("primary_correct_count") or {}
            ).get("strata_positive"),
            "H3b": (use.get("H3b_own_errors") or {}).get(
                "verdict", "not estimable"
            ),
            "arm_used": "k_rule" if use is prim else "k5",
        }
        if task_name in ("seg_fp_image", "seg_hc18_image"):
            rec["correctness_iou_threshold"] = float(iou_threshold)
        rec["omp_num_threads"] = thread_pool_value("OMP_NUM_THREADS")
        rec["openblas_num_threads"] = thread_pool_value("OPENBLAS_NUM_THREADS")
        rec["threads_realised_at_write"] = realised_threads()
        rec["seconds"] = round(time.time() - t0, 1)
        return rec


class NeighbourhoodGridAnalyzer:
    """Evaluates graded agreement sensitivity across a grid of neighbourhood sizes.

    Computes the graded correctness-versus-agreement correlation across
    multipliers ``{0.25, 0.5, 1.0, 2.0, 4.0}`` of the canonical rule ``k`` plus
    fixed ``k in {5, 10}``, verifying reproduction at ``1.0x``.
    """

    MULTIPLIERS: tuple[tuple[str, float], ...] = (
        ("0.25x", 0.25),
        ("0.5x", 0.5),
        ("1x", 1.0),
        ("2x", 2.0),
        ("4x", 4.0),
    )
    FIXED_KS: tuple[tuple[str, int], ...] = (("k=5", 5), ("k=10", 10))

    def __init__(
        self, graded_analyzer: GradedAgreementAnalyzer | None = None
    ) -> None:
        self.graded = graded_analyzer or GradedAgreementAnalyzer()

    def evaluate_single_k(
        self,
        kk: int,
        features_by_encoder: dict[str, np.ndarray],
        correct_by_encoder: dict[str, np.ndarray] | None,
        correctness_count: np.ndarray,
        secondary_target: np.ndarray,
        strata: np.ndarray,
        groups: np.ndarray,
        exclusion_ids: np.ndarray,
        *,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate one neighbourhood size ``kk`` using the canonical k_rule RNG order."""
        encs = list(self.graded.encoders)
        n_units = int(len(groups))
        rng = np.random.default_rng(seed)
        nbrs_by_enc: dict[str, np.ndarray] = {}
        for enc in encs:
            nbrs_by_enc[enc], _ = self.graded.knn_excluding_groups(
                features_by_encoder[enc], exclusion_ids, kk
            )
        panel_score, per_enc_scores = self.graded.unit_agreement_scores(
            nbrs_by_enc, encs, kk
        )
        for _ in range(self.graded.shuffles):
            for _ in encs:
                rng.permutation(n_units)
        prim = self.graded.analyse_correlation_block(
            panel_score, correctness_count, strata, groups, rng
        )
        if np.isfinite(secondary_target).all():
            _ = self.graded.analyse_correlation_block(
                panel_score, secondary_target, strata, groups, rng
            )
        unique_groups = np.unique(groups)
        for val in sorted(set(np.round(correctness_count, 6).tolist())):
            if int((np.round(correctness_count, 6) == val).sum()) >= 5:
                for _ in range(min(self.graded.bootstrap_draws, 500)):
                    rng.choice(
                        unique_groups, size=len(unique_groups), replace=True
                    )
        per_enc_rho: dict[str, float] = {}
        for enc in encs:
            r_enc, _ = self.graded.stratified_spearman(
                per_enc_scores[enc], correctness_count, strata
            )
            for _ in range(min(self.graded.bootstrap_draws, 500)):
                rng.choice(
                    unique_groups, size=len(unique_groups), replace=True
                )
            per_enc_rho[enc] = r_enc
        n_pos = sum(
            1
            for v in per_enc_rho.values()
            if v is not None and np.isfinite(v) and v > 0
        )
        for _ in range(self.graded.bootstrap_draws):
            rng.choice(unique_groups, size=len(unique_groups), replace=True)
        if correct_by_encoder is not None:
            hb = self.graded.evaluate_own_error_difference(
                per_enc_scores,
                correct_by_encoder,
                encs,
                strata,
                rng,
                self.graded.bootstrap_draws,
            )
            h3b_diff: dict[str, Any] = {
                "mean_difference": hb["mean_difference"],
                "ci95_encoder_bootstrap": hb["ci95_encoder_bootstrap"],
                "n_positive": hb["n_positive"],
                "n_encoders": hb["n_encoders"],
                "sign_test_p_one_sided": hb["sign_test_p_one_sided"],
            }
        else:
            h3b_diff = {
                "estimable": False,
                "reason": "continuous correctness: no per-encoder right/wrong split",
            }
        dist = self.graded.relative_stratum_distance(
            features_by_encoder, encs, strata
        )
        resid_d = self.graded.residualise_within_stratum(
            panel_score, strata, dist[:, None]
        )
        dc = self.graded.analyse_correlation_block(
            resid_d, correctness_count, strata, groups, rng
        )
        ci = prim["ci95_patient_cluster_bootstrap"]
        return {
            "k": int(kk),
            "chance_k_over_n_minus_1": float(kk) / float(n_units - 1),
            "score_mean": float(panel_score.mean()),
            "stratified_spearman": prim["stratified_spearman"],
            "ci95_patient_cluster_bootstrap": ci,
            "permutation_p": prim["permutation_p"],
            "per_stratum": prim["per_stratum"],
            "strata_positive": self.graded.count_positive_strata(
                prim["per_stratum"]
            ),
            "interval_above_zero": bool(ci[0] is not None and ci[0] > 0),
            "n_encoders_positive": int(n_pos),
            "per_encoder_stratified_spearman": per_enc_rho,
            "H3b_difference": h3b_diff,
            "distance_controlled": {
                "stratified_spearman": dc["stratified_spearman"],
                "ci95_patient_cluster_bootstrap": dc[
                    "ci95_patient_cluster_bootstrap"
                ],
                "permutation_p": dc["permutation_p"],
                "strata_positive": self.graded.count_positive_strata(
                    dc["per_stratum"]
                ),
            },
            "label": "[robustness, no verdict]",
        }

    def evaluate_grid(
        self,
        features_by_encoder: dict[str, np.ndarray],
        correct_by_encoder: dict[str, np.ndarray],
        correctness_count: np.ndarray,
        secondary_target: np.ndarray,
        groups: np.ndarray,
        exclusion_ids: np.ndarray,
        strata: np.ndarray,
        *,
        rule_only: bool = False,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run the neighbourhood-size grid on a cohort/task feature and correctness set."""
        t0 = time.time()
        encs = list(self.graded.encoders)
        n_units = int(len(groups))
        hood = measure_neighbourhood(n_units, "mutual_knn")
        k_rule = int(hood["k"]) if hood.get("estimable") else 0

        grid_labels: dict[str, int] = {}
        for label, mult in self.MULTIPLIERS:
            grid_labels[label] = max(1, int(round(mult * k_rule)))
        for label, kk in self.FIXED_KS:
            grid_labels[label] = int(kk)
        ks = sorted(set(grid_labels.values()))
        ks = [k for k in ks if k + 1 < n_units]
        if rule_only:
            ks = [k_rule]

        rows: dict[str, dict[str, Any]] = {}
        for kk in ks:
            t1 = time.time()
            row = self.evaluate_single_k(
                kk,
                features_by_encoder,
                correct_by_encoder,
                correctness_count,
                secondary_target,
                strata,
                groups,
                exclusion_ids,
                seed=seed,
            )
            row["seconds"] = round(time.time() - t1, 1)
            rows[str(kk)] = row

        above = [k for k in ks if rows[str(k)]["interval_above_zero"]]
        return {
            "n_units": n_units,
            "n_patients": int(len(np.unique(groups))),
            "encoders": encs,
            "k_rule": k_rule,
            "grid_labels": grid_labels,
            "k_values": ks,
            "rows": rows,
            "k_interval_above_zero": {
                "smallest": min(above) if above else None,
                "largest": max(above) if above else None,
                "all": above,
            },
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }


class SegmentationThresholdSweepAnalyzer:
    """Sweeps whole-image segmentation IoU correctness thresholds and continuous IoU.

    Evaluates graded correctness-versus-agreement across binary IoU thresholds
    ``{0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95}`` plus continuous mean and
    median common-region IoU across the 16 encoders, asserting exact
    reproduction of the primary ``0.80`` record.
    """

    DEFAULT_THRESHOLDS: tuple[float, ...] = (
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.95,
    )

    def __init__(
        self,
        graded_analyzer: GradedAgreementAnalyzer | None = None,
        thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    ) -> None:
        self.graded = graded_analyzer or GradedAgreementAnalyzer()
        self.kgrid = NeighbourhoodGridAnalyzer(self.graded)
        self.thresholds = tuple(float(t) for t in thresholds)

    def _subplane_stats(
        self,
        idx: np.ndarray,
        panel_score: np.ndarray,
        per_enc_scores: dict[str, np.ndarray],
        correctness_vec: np.ndarray,
        strata: np.ndarray,
        groups: np.ndarray,
        features_by_encoder: dict[str, np.ndarray],
        correct_by_encoder: dict[str, np.ndarray] | None,
        seed: int = 0,
    ) -> dict[str, Any]:
        encs = list(self.graded.encoders)
        rng = np.random.default_rng(seed)
        prim = self.graded.analyse_correlation_block(
            panel_score[idx],
            correctness_vec[idx],
            strata[idx],
            groups[idx],
            rng,
        )
        per_e = {
            e: self.graded.stratified_spearman(
                per_enc_scores[e][idx], correctness_vec[idx], strata[idx]
            )[0]
            for e in encs
        }
        out: dict[str, Any] = {
            "n_units": int(len(idx)),
            "n_patients": int(len(np.unique(groups[idx]))),
            "stratified_spearman": prim["stratified_spearman"],
            "ci95_patient_cluster_bootstrap": prim[
                "ci95_patient_cluster_bootstrap"
            ],
            "permutation_p": prim["permutation_p"],
            "n_encoders_positive": int(
                sum(1 for v in per_e.values() if v is not None and v > 0)
            ),
            "per_encoder_stratified_spearman": per_e,
        }
        if correct_by_encoder is not None:
            hb = self.graded.evaluate_own_error_difference(
                {e: per_enc_scores[e][idx] for e in encs},
                {e: correct_by_encoder[e][idx] for e in encs},
                encs,
                strata[idx],
                rng,
                self.graded.bootstrap_draws,
            )
            out["H3b_difference"] = {
                k: hb[k]
                for k in (
                    "mean_difference",
                    "ci95_encoder_bootstrap",
                    "n_positive",
                    "n_encoders",
                    "sign_test_p_one_sided",
                )
            }
        else:
            out["H3b_difference"] = {
                "estimable": False,
                "reason": "continuous correctness: no per-encoder right/wrong split",
            }
        dist = self.graded.relative_stratum_distance(
            {e: features_by_encoder[e][idx] for e in encs}, encs, strata[idx]
        )
        resid_d = self.graded.residualise_within_stratum(
            panel_score[idx], strata[idx], dist[:, None]
        )
        dc = self.graded.analyse_correlation_block(
            resid_d, correctness_vec[idx], strata[idx], groups[idx], rng
        )
        out["distance_controlled"] = {
            "stratified_spearman": dc["stratified_spearman"],
            "ci95_patient_cluster_bootstrap": dc[
                "ci95_patient_cluster_bootstrap"
            ],
            "permutation_p": dc["permutation_p"],
        }
        return out

    def evaluate_sweep(
        self,
        features_by_encoder: dict[str, np.ndarray],
        iou_by_encoder: dict[str, np.ndarray],
        secondary_target: np.ndarray,
        groups: np.ndarray,
        exclusion_ids: np.ndarray,
        strata: np.ndarray,
        stratum_names: dict[str, str],
        *,
        cohort: str = "FETAL_PLANES",
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run the threshold and continuous IoU sweep on preloaded segmentation arrays."""
        t0 = time.time()
        encs = list(self.graded.encoders)
        n_units = int(len(groups))
        hood = measure_neighbourhood(n_units, "mutual_knn")
        k_rule = int(hood["k"])
        k_guard_entry = check_neighbourhood_rule(
            n_units,
            "mutual_knn",
            k_rule,
            where="SegmentationThresholdSweepAnalyzer.evaluate_sweep",
        )

        iou_mat = np.stack([iou_by_encoder[e] for e in encs], axis=0)
        defs: dict[str, tuple[dict[str, np.ndarray] | None, np.ndarray]] = {}
        for thr in self.thresholds:
            defs[f"iou>={thr:.2f}"] = (
                {e: iou_by_encoder[e] >= thr for e in encs},
                (iou_mat >= thr).sum(axis=0).astype(float),
            )
        defs["mean_iou"] = (None, iou_mat.mean(axis=0))
        defs["median_iou"] = (None, np.median(iou_mat, axis=0))

        nbrs_all = {
            e: self.graded.knn_excluding_groups(
                features_by_encoder[e], exclusion_ids, k_rule
            )[0]
            for e in encs
        }
        panel_score, per_enc_scores = self.graded.unit_agreement_scores(
            nbrs_all, encs, k_rule
        )
        default_corr = defs["iou>=0.80"][0]

        rows: dict[str, dict[str, Any]] = {}
        for def_name, (corr_dict, c_vec) in defs.items():
            t1 = time.time()
            row = self.kgrid.evaluate_single_k(
                k_rule,
                features_by_encoder,
                corr_dict if corr_dict is not None else default_corr,
                c_vec,
                secondary_target,
                strata,
                groups,
                exclusion_ids,
                seed=seed,
            )
            if corr_dict is None:
                row["H3b_difference"] = {
                    "estimable": False,
                    "reason": "continuous correctness: no per-encoder right/wrong split",
                }
            row["definition"] = def_name
            if corr_dict is not None:
                cnt = c_vec.astype(int)
                row["correctness_count_distribution"] = {
                    str(v): int((cnt == v).sum())
                    for v in range(len(encs) + 1)
                }
                if cohort == "FETAL_PLANES":
                    row["correctness_count_distribution_per_subplane"] = {
                        stratum_names.get(h, h): {
                            str(v): int(((cnt == v) & (strata == h)).sum())
                            for v in range(len(encs) + 1)
                        }
                        for h in sorted(set(strata.tolist()))
                    }
            else:
                row["correctness_summary"] = {
                    "mean": float(c_vec.mean()),
                    "quartiles": [
                        float(x)
                        for x in np.quantile(c_vec, [0.25, 0.5, 0.75])
                    ],
                    "min": float(c_vec.min()),
                    "max": float(c_vec.max()),
                }
            if cohort == "FETAL_PLANES":
                row["per_subplane"] = {
                    stratum_names.get(h, h): self._subplane_stats(
                        np.flatnonzero(strata == h),
                        panel_score,
                        per_enc_scores,
                        c_vec,
                        strata,
                        groups,
                        features_by_encoder,
                        corr_dict,
                        seed=seed,
                    )
                    for h in sorted(set(strata.tolist()))
                }
            row["seconds"] = round(time.time() - t1, 1)
            rows[def_name] = row

        return {
            "n_units": n_units,
            "n_patients": int(len(np.unique(groups))),
            "encoders": encs,
            "k_rule": k_rule,
            "k_guard": k_guard_entry,
            "stratum_names": stratum_names,
            "rows": rows,
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }
