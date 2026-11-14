# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Downstream segmentation quality, error consistency, kNN, and agreement link."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from ...config import Config
from ...config.frozen import check_neighbourhood_rule, measure_neighbourhood
from ...measures.alignment import (
    cknna_score,
    debiased_cka_features,
    mutual_knn_score,
    procrustes_similarity,
)
from ..capacity.resnet_series import MEASURES, PANEL_ENCODERS
from ..patches.agreement import _l2_normalise
from .common import SegmentationCohortLoader

DEFAULT_BOOT_DRAWS: int = 2000


class SegmentationTransferAnalyzer:
    """Evaluates segmentation quality, error consistency, and agreement links.

    Covers:
    - Dice, IoU, and head-circumference error with group bootstrap CIs.
    - Patch and image correctness conditioning splits.
    - Representational agreement on all-correct vs some-wrong subsets.
    - Error consistency (Cohen's kappa and error-map IoU vs independence).
    - Parameter-free 7x7 grid k-NN segmentation vs CNN and linear heads.
    - Spearman correlation linking segmentation similarity to representation agreement.
    """

    def __init__(
        self,
        config: Config | None = None,
        loader: SegmentationCohortLoader | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
        boot_draws: int = DEFAULT_BOOT_DRAWS,
    ) -> None:
        self.config = config or Config()
        self.loader = loader or SegmentationCohortLoader(
            self.config, encoders=encoders
        )
        self.encoders = encoders
        self.boot_draws = boot_draws

    def group_bootstrap_ci(
        self,
        values: np.ndarray,
        groups: np.ndarray,
        rng: np.random.Generator,
    ) -> list[float | None]:
        """Compute 95% confidence interval by resampling patient/fetus groups."""
        v_arr = np.asarray(values, dtype=float)
        g_arr = np.asarray(groups)
        valid = np.isfinite(v_arr)
        v_arr, g_arr = v_arr[valid], g_arr[valid]
        unique_groups = np.unique(g_arr)
        if len(unique_groups) < 2:
            return [None, None]
        idx_by_group = {k: np.flatnonzero(g_arr == k) for k in unique_groups}
        means: list[float] = []
        for _ in range(self.boot_draws):
            picked = rng.choice(
                unique_groups, size=len(unique_groups), replace=True
            )
            sample_idx = np.concatenate([idx_by_group[k] for k in picked])
            means.append(float(v_arr[sample_idx].mean()))
        return [
            float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)),
        ]

    @staticmethod
    def cohen_kappa(binary_a: np.ndarray, binary_b: np.ndarray) -> float:
        """Compute Cohen's kappa between two boolean correctness vectors."""
        arr_a = np.asarray(binary_a, dtype=bool)
        arr_b = np.asarray(binary_b, dtype=bool)
        p_obs = float((arr_a == arr_b).mean())
        pa, pb = float(arr_a.mean()), float(arr_b.mean())
        p_exp = pa * pb + (1.0 - pa) * (1.0 - pb)
        if p_exp >= 1.0:
            return float("nan")
        return float((p_obs - p_exp) / (1.0 - p_exp))

    @staticmethod
    def fit_space_150(
        features: np.ndarray, rows_fit: np.ndarray | None = None
    ) -> np.ndarray:
        """Standardise and project to 150-component unwhitened PCA space."""
        x_fit = features if rows_fit is None else features[rows_fit]
        mu = x_fit.mean(0)
        sd = x_fit.std(0)
        sd[sd == 0.0] = 1.0
        width = min(150, x_fit.shape[1], x_fit.shape[0])
        pca = PCA(
            n_components=width, svd_solver="full", whiten=False, random_state=0
        ).fit((x_fit - mu) / sd)
        return pca.transform((features - mu) / sd)

    @staticmethod
    def four_measures_on_subsets(
        feature_dict: dict[str, np.ndarray],
        k: int | None = None,
        exclude_same_ids: np.ndarray | None = None,
        k_guards: list[dict[str, Any]] | None = None,
    ) -> dict[str, dict[tuple[str, str], float]]:
        """Compute the four primary agreement measures across encoder pairs."""
        encs = list(feature_dict.keys())
        pairs = list(itertools.combinations(encs, 2))
        n_rows = len(feature_dict[encs[0]]) if encs else 0
        if k is None:
            k_knn = int(measure_neighbourhood(n_rows, "mutual_knn")["k"])
            k_cknna = int(measure_neighbourhood(n_rows, "cknna")["k"])
            if k_guards is not None:
                k_guards.append(
                    check_neighbourhood_rule(
                        n_rows, "mutual_knn", k_knn, where="segmentation_subset"
                    )
                )
                k_guards.append(
                    check_neighbourhood_rule(
                        n_rows, "cknna", k_cknna, where="segmentation_subset"
                    )
                )
        else:
            k_knn = int(k)
            k_cknna = int(k)
        out: dict[str, dict[tuple[str, str], float]] = {
            m: {} for m in MEASURES
        }

        knn_excl: dict[str, np.ndarray] = {}
        if exclude_same_ids is not None:
            out["mutual_knn_same_image_excluded"] = {}
            ids = np.asarray(exclude_same_ids)
            extra = int(
                np.bincount(np.unique(ids, return_inverse=True)[1]).max()
            )
            for enc in encs:
                xl = _l2_normalise(feature_dict[enc].astype(np.float64))
                n_nbrs = min(len(xl), k_knn + 1 + extra)
                big = (
                    NearestNeighbors(n_neighbors=n_nbrs, algorithm="brute")
                    .fit(xl)
                    .kneighbors(xl, return_distance=False)[:, 1:]
                )
                keep = ids[big] != ids[:, None]
                order = np.argsort(~keep, axis=1, kind="stable")
                sel = np.take_along_axis(big, order, axis=1)[:, :k_knn]
                ok = np.take_along_axis(keep, order, axis=1)[:, :k_knn]
                knn_excl[enc] = np.where(ok, sel, -1)

        for enc_a, enc_b in pairs:
            xa, xb = feature_dict[enc_a], feature_dict[enc_b]
            out["debiased_cka"][(enc_a, enc_b)] = float(
                debiased_cka_features(xa, xb)
            )
            out["procrustes"][(enc_a, enc_b)] = float(
                procrustes_similarity(xa, xb)
            )
            la = _l2_normalise(xa)
            lb = _l2_normalise(xb)
            out["mutual_knn"][(enc_a, enc_b)] = float(
                mutual_knn_score(la, lb, k=k_knn, normalize=False)
            )
            if k_cknna < 2:
                out["cknna"][(enc_a, enc_b)] = float("nan")
            else:
                out["cknna"][(enc_a, enc_b)] = float(
                    cknna_score(la, lb, k=k_cknna, normalize=False)
                )
            if exclude_same_ids is not None:
                s_cat = np.sort(
                    np.concatenate(
                        [knn_excl[enc_a], knn_excl[enc_b]], axis=1
                    ),
                    axis=1,
                )
                dup = (s_cat[:, 1:] == s_cat[:, :-1]) & (s_cat[:, 1:] >= 0)
                out["mutual_knn_same_image_excluded"][(enc_a, enc_b)] = float(
                    (dup.sum(1) / float(k_knn)).mean()
                )
        return out

    def evaluate_knn_grid_segmentation(
        self,
        cohort: str,
        image_paths: list[str],
        sizes: list[tuple[int, int]],
        common_mask: np.ndarray,
        fold_of_image: np.ndarray,
        true_cell_fractions: np.ndarray,
        oof_archives: dict[str, Any],
        dense_root: str | Path,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Evaluate kNN (k=10, 49) vs CNN and linear heads on 7x7 common cells."""
        cells = np.argwhere(common_mask)
        rows_img, ci, cj = cells[:, 0], cells[:, 1], cells[:, 2]
        true_majority = true_cell_fractions[rows_img, ci, cj] >= 0.5

        def _ba_and_dice(pred_bool: np.ndarray) -> dict[str, float]:
            tp = int((pred_bool & true_majority).sum())
            tn = int((~pred_bool & ~true_majority).sum())
            fp = int((pred_bool & ~true_majority).sum())
            fn = int((~pred_bool & true_majority).sum())
            ba = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
            dice = 2.0 * tp / max(2 * tp + fp + fn, 1)
            return {"balanced_accuracy": float(ba), "cell_dice": float(dice)}

        knn_results: dict[str, Any] = {}
        pooled_features: dict[str, np.ndarray] = {}

        for enc in self.encoders:
            pc, _ = self.loader.pooled_cells(
                enc, cohort, image_paths, sizes, dense_root
            )
            x_mat = pc[rows_img, ci, cj].astype(np.float64)
            pooled_features[enc] = x_mat
            preds = {
                10: np.zeros(len(cells), dtype=bool),
                49: np.zeros(len(cells), dtype=bool),
            }
            for fold_id in np.unique(fold_of_image):
                tr_mask = fold_of_image[rows_img] != fold_id
                te_mask = ~tr_mask
                z_space = self.fit_space_150(
                    x_mat, rows_fit=np.flatnonzero(tr_mask)
                )
                for k_val in (10, 49):
                    clf = KNeighborsClassifier(n_neighbors=k_val).fit(
                        z_space[tr_mask], true_majority[tr_mask]
                    )
                    preds[k_val][te_mask] = clf.predict(
                        z_space[te_mask]
                    ).astype(bool)

            enc_row: dict[str, Any] = {
                f"knn_k{k_val}": _ba_and_dice(preds[k_val])
                for k_val in (10, 49)
            }
            archive = oof_archives[enc]
            for hi, head_name in enumerate([str(x) for x in archive["heads"]]):
                head_pred = (
                    archive["frac_pred"][hi, 0][rows_img, ci, cj] >= 0.5
                )
                enc_row[f"{head_name}_head"] = _ba_and_dice(head_pred)
            knn_results[enc] = enc_row

        return knn_results, pooled_features

    def spearman_agreement_link(
        self,
        seg_pairs: dict[tuple[str, str], float],
        rep_pairs: dict[tuple[str, str], float],
        rng: np.random.Generator,
        permutations: int = 2000,
    ) -> dict[str, Any]:
        """Correlate pairwise segmentation similarity with representation agreement."""
        pairs = [
            p
            for p in seg_pairs
            if p in rep_pairs
            and np.isfinite(seg_pairs[p])
            and np.isfinite(rep_pairs[p])
        ]
        if len(pairs) < 10:
            return {"estimable": False, "n_pairs": len(pairs)}

        x_vec = np.array([seg_pairs[p] for p in pairs])
        y_vec = np.array([rep_pairs[p] for p in pairs])
        rho = float(spearmanr(x_vec, y_vec)[0])

        encs = list(self.encoders)
        null_rhos: list[float] = []
        for _ in range(permutations):
            perm_map = dict(zip(encs, rng.permutation(encs)))
            y_perm = []
            for a_enc, b_enc in pairs:
                q1 = (perm_map[a_enc], perm_map[b_enc])
                q2 = (q1[1], q1[0])
                y_perm.append(rep_pairs.get(q1, rep_pairs.get(q2, np.nan)))
            y_perm_arr = np.array(y_perm)
            valid = np.isfinite(y_perm_arr)
            null_rhos.append(
                float(spearmanr(x_vec[valid], y_perm_arr[valid])[0])
            )

        p_val = float(
            (np.sum(np.abs(null_rhos) >= abs(rho)) + 1)
            / (len(null_rhos) + 1)
        )
        loeo = [
            float(
                spearmanr(
                    [seg_pairs[q] for q in pairs if enc not in q],
                    [rep_pairs[q] for q in pairs if enc not in q],
                )[0]
            )
            for enc in encs
        ]
        return {
            "spearman_rho": rho,
            "permutation_p": p_val,
            "n_pairs": len(pairs),
            "loeo_range": [min(loeo), max(loeo)],
            "permutation_method": (
                f"encoder labels permuted in the representational matrix, "
                f"{permutations} times, two-sided"
            ),
        }

    @staticmethod
    def encoder_bootstrap_mean(
        values_by_pair: dict[tuple[str, str], float],
        encoders: list[str] | tuple[str, ...],
        rng: np.random.Generator,
        n_draws: int = DEFAULT_BOOT_DRAWS,
    ) -> list[float | None]:
        """Compute 95% encoder-bootstrap confidence interval for the pair mean."""
        pairs = list(values_by_pair)
        pos = {enc: idx for idx, enc in enumerate(encoders)}
        vals = np.array([values_by_pair[p] for p in pairs], dtype=float)
        means: list[float] = []
        for _ in range(n_draws):
            sampled = set(
                rng.choice(
                    len(encoders), size=len(encoders), replace=True
                ).tolist()
            )
            kept = [
                v
                for (a_enc, b_enc), v in zip(pairs, vals)
                if pos[a_enc] in sampled
                and pos[b_enc] in sampled
                and np.isfinite(v)
            ]
            if kept:
                means.append(float(np.mean(kept)))
        if not means:
            return [None, None]
        return [
            float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)),
        ]

    @staticmethod
    def spearman_link(
        x_by_pair: dict[tuple[str, str], float],
        y_by_pair: dict[tuple[str, str], float],
        encoders: list[str] | tuple[str, ...],
        rng: np.random.Generator,
        perms: int = 2000,
    ) -> dict[str, Any]:
        """Correlate pairwise values with encoder-label permutation p-value."""
        pairs = [
            p
            for p in x_by_pair
            if p in y_by_pair
            and np.isfinite(x_by_pair[p])
            and np.isfinite(y_by_pair[p])
        ]
        if len(pairs) < 10:
            return {"estimable": False, "n_pairs": len(pairs)}
        x_vec = np.array([x_by_pair[p] for p in pairs], dtype=float)
        y_vec = np.array([y_by_pair[p] for p in pairs], dtype=float)
        rho = float(spearmanr(x_vec, y_vec)[0])
        null_rhos: list[float] = []
        encs = list(encoders)
        for _ in range(perms):
            perm_map = dict(zip(encs, rng.permutation(encs)))
            yp_list = [
                y_by_pair.get(
                    (perm_map[a_enc], perm_map[b_enc]),
                    y_by_pair.get(
                        (perm_map[b_enc], perm_map[a_enc]), float("nan")
                    ),
                )
                for a_enc, b_enc in pairs
            ]
            yp_arr = np.array(yp_list, dtype=float)
            ok = np.isfinite(yp_arr)
            null_rhos.append(float(spearmanr(x_vec[ok], yp_arr[ok])[0]))
        p_val = float(
            (np.sum(np.abs(null_rhos) >= abs(rho)) + 1)
            / (len(null_rhos) + 1)
        )
        loeo = [
            float(
                spearmanr(
                    [x_by_pair[q] for q in pairs if enc not in q],
                    [y_by_pair[q] for q in pairs if enc not in q],
                )[0]
            )
            for enc in encs
        ]
        return {
            "spearman_rho": rho,
            "permutation_p": p_val,
            "n_pairs": len(pairs),
            "loeo_range": [min(loeo), max(loeo)],
            "permutation_method": (
                f"encoder labels permuted in the representational matrix, "
                f"{perms} times, two-sided"
            ),
        }

    @staticmethod
    def partial_spearman_link(
        x_by_pair: dict[tuple[str, str], float],
        y_by_pair: dict[tuple[str, str], float],
        covariates_by_pair: dict[tuple[str, str], tuple[float, float]],
        encoders: list[str] | tuple[str, ...],
        rng: np.random.Generator,
        perms: int = 2000,
    ) -> dict[str, Any]:
        """Partial Spearman correlation controlling for pair covariates."""
        pairs = [
            p
            for p in x_by_pair
            if p in y_by_pair
            and p in covariates_by_pair
            and np.isfinite(x_by_pair[p])
            and np.isfinite(y_by_pair[p])
        ]
        if len(pairs) < 10:
            return {"estimable": False, "n_pairs": len(pairs)}
        design = np.column_stack(
            [np.ones(len(pairs))]
            + [
                rankdata([covariates_by_pair[p][j] for p in pairs])
                for j in range(2)
            ]
        )

        def _proj(vec: np.ndarray) -> np.ndarray:
            return vec - design @ np.linalg.lstsq(design, vec, rcond=None)[0]

        rx = _proj(rankdata([x_by_pair[p] for p in pairs]))

        def _stat(y_vals: list[float] | np.ndarray) -> float:
            return float(pearsonr(rx, _proj(rankdata(y_vals)))[0])

        rho = _stat([y_by_pair[p] for p in pairs])
        null_rhos: list[float] = []
        encs = list(encoders)
        for _ in range(perms):
            perm_map = dict(zip(encs, rng.permutation(encs)))
            yp_list = [
                y_by_pair.get(
                    (perm_map[a_enc], perm_map[b_enc]),
                    y_by_pair.get(
                        (perm_map[b_enc], perm_map[a_enc]), float("nan")
                    ),
                )
                for a_enc, b_enc in pairs
            ]
            if np.all(np.isfinite(yp_list)):
                null_rhos.append(_stat(yp_list))
        p_val = float(
            (np.sum(np.abs(null_rhos) >= abs(rho)) + 1)
            / (len(null_rhos) + 1)
        )
        return {
            "partial_spearman_rho": rho,
            "permutation_p": p_val,
            "n_pairs": len(pairs),
            "n_permutations": len(null_rhos),
            "covariates": [
                "mean_dice_with_truth",
                "abs_difference_dice_with_truth",
            ],
            "partial_method": (
                "ranks of x, y and both covariates; x and y residualised on "
                "[1, covariate ranks] by OLS; Pearson of residuals; encoder "
                "labels permuted in the representational matrix, two-sided"
            ),
        }
