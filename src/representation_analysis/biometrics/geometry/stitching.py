# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Local versus global linear stitching comparison on partitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

from ...config import pair_sets
from ...inputs import frame_lists
from ...measures import probes, spaces
from ..subspaces import MultisetCanonicalCorrelationAnalysis


class LocalLinearStitchingAnalyzer:
    """Evaluates global vs local ridge stitching MSE ratio on folds."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_balanced/draw_01",
        *,
        n_clusters: int = 8,
        space_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.n_clusters = int(n_clusters)
        self.space_dir = space_dir

    def analyze(self) -> dict[str, Any]:
        """Fit global and local ridge regression stitching models."""
        _, features_by_encoder, frame_rows = spaces.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        patient_metadata = frame_lists.read("fetal_planes")[1]
        patient_ids = patient_metadata["patient_id"].loc[frame_rows].to_numpy()
        patient_folds, _ = probes.stratified_patient_folds(
            patient_ids, n_splits=5, seed=0
        )

        cluster_labels = self._compute_clusters(features_by_encoder)
        stitching_results = self._evaluate_all_pairs(
            features_by_encoder, cluster_labels, patient_folds
        )

        ratios = [
            record["local_over_global_mse_ratio"]
            for record in stitching_results.values()
        ]
        return {
            "name": "local_linear_stitching",
            "cohort_label": self.cohort_label,
            "n_clusters": self.n_clusters,
            "mean_local_over_global_mse_ratio": float(np.mean(ratios)),
            "per_pair": stitching_results,
            "partitions": pair_sets.partition(
                {
                    k: v["local_over_global_mse_ratio"]
                    for k, v in stitching_results.items()
                }
            ),
        }

    def _compute_clusters(
        self, features_by_encoder: dict[str, np.ndarray]
    ) -> np.ndarray:
        mcca = MultisetCanonicalCorrelationAnalysis(
            features_by_encoder, max_k=5
        ).fit()
        return (
            KMeans(n_clusters=self.n_clusters, random_state=0, n_init=10)
            .fit_predict(mcca["shared_basis"])
            .astype(np.int64)
        )

    def _evaluate_all_pairs(
        self,
        features_by_encoder: dict[str, np.ndarray],
        cluster_labels: np.ndarray,
        patient_folds: list[np.ndarray],
    ) -> dict[str, dict[str, float]]:
        stitching_results: dict[str, dict[str, float]] = {}
        for encoder_a, encoder_b in pair_sets.ALL_PAIRS:
            pair_key = f"{encoder_a}__{encoder_b}"
            feats_a = features_by_encoder[encoder_a]
            feats_b = features_by_encoder[encoder_b]

            global_mse = self._evaluate_global_stitching(
                feats_a, feats_b, patient_folds
            )
            local_mse = self._evaluate_local_stitching(
                feats_a, feats_b, cluster_labels, patient_folds
            )
            ratio = (
                float(local_mse / max(global_mse, 1e-12))
                if np.isfinite(local_mse)
                else 1.0
            )

            stitching_results[pair_key] = {
                "global_mse": global_mse,
                "local_mse": local_mse,
                "local_over_global_mse_ratio": ratio,
            }
        return stitching_results

    def _evaluate_global_stitching(
        self,
        x_feats: np.ndarray,
        y_feats: np.ndarray,
        patient_folds: list[np.ndarray],
    ) -> float:
        """K-fold cross-validated MSE under a single global Ridge map."""
        fold_mses: list[float] = []
        for fold_idx in range(len(patient_folds)):
            test_mask = patient_folds[fold_idx]
            train_mask = ~test_mask
            if not np.any(test_mask) or not np.any(train_mask):
                continue
            model = Ridge(alpha=100.0).fit(
                x_feats[train_mask], y_feats[train_mask]
            )
            preds = model.predict(x_feats[test_mask])
            fold_mses.append(
                float(np.mean((y_feats[test_mask] - preds) ** 2))
            )
        return float(np.mean(fold_mses)) if fold_mses else float("nan")

    def _evaluate_local_stitching(
        self,
        x_feats: np.ndarray,
        y_feats: np.ndarray,
        cluster_labels: np.ndarray,
        patient_folds: list[np.ndarray],
    ) -> float:
        """K-fold cross-validated MSE under cluster-local Ridge maps."""
        fold_mses: list[float] = []
        for fold_idx in range(len(patient_folds)):
            test_mask = patient_folds[fold_idx]
            train_mask = ~test_mask
            if not np.any(test_mask) or not np.any(train_mask):
                continue

            preds = np.zeros_like(y_feats[test_mask])
            assigned_count = 0

            for cluster_id in range(self.n_clusters):
                cluster_train = train_mask & (cluster_labels == cluster_id)
                cluster_test = test_mask & (cluster_labels == cluster_id)

                if (
                    np.sum(cluster_train) < 10
                    or np.sum(cluster_test) == 0
                ):
                    fallback = Ridge(alpha=100.0).fit(
                        x_feats[train_mask], y_feats[train_mask]
                    )
                    sub_test_mask = cluster_labels[test_mask] == cluster_id
                    if np.any(sub_test_mask):
                        preds[sub_test_mask] = fallback.predict(
                            x_feats[test_mask][sub_test_mask]
                        )
                        assigned_count += int(np.sum(sub_test_mask))
                    continue

                local_model = Ridge(alpha=100.0).fit(
                    x_feats[cluster_train], y_feats[cluster_train]
                )
                sub_test_mask = cluster_labels[test_mask] == cluster_id
                preds[sub_test_mask] = local_model.predict(
                    x_feats[test_mask][sub_test_mask]
                )
                assigned_count += int(np.sum(sub_test_mask))

            fold_mses.append(
                float(np.mean((y_feats[test_mask] - preds) ** 2))
            )
        return float(np.mean(fold_mses)) if fold_mses else float("nan")

    @staticmethod
    def geodesic_minus_euclidean_summary(
        per_encoder_block: dict[str, dict[str, Any]],
        seed: int = 0,
        draws: int = 2000,
    ) -> dict[str, Any]:
        """Compute median geodesic-minus-Euclidean kNN delta across encoders."""
        summary: dict[str, Any] = {}
        encoders = sorted(per_encoder_block.keys())
        for tag in ("k10", "k49"):
            deltas = []
            for enc in encoders:
                entry = per_encoder_block[enc]
                geo = entry.get("geodesic_knn", {}).get(tag)
                euc = entry.get("euclidean_knn", {}).get(tag)
                if geo is not None and euc is not None:
                    deltas.append(float(geo) - float(euc))
            arr = np.asarray(deltas, dtype=float)
            rng = np.random.default_rng(seed)
            boot = [
                float(
                    np.median(rng.choice(arr, size=len(arr), replace=True))
                )
                for _ in range(draws)
            ]
            summary[tag] = {
                "median": float(np.median(arr)) if len(arr) else None,
                "median_interval": (
                    [
                        float(np.percentile(boot, 2.5)),
                        float(np.percentile(boot, 97.5)),
                    ]
                    if boot
                    else [None, None]
                ),
                "n_positive": int((arr > 0.0).sum()),
                "n_negative": int((arr < 0.0).sum()),
                "n_zero": int((arr == 0.0).sum()),
                "n_encoders": int(len(arr)),
            }
        return summary

    @staticmethod
    def verify_blas_tie_sensitivity(
        space_coords: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        k: int = 10,
        scales: tuple[float, ...] = (1e-12, 1e-11, 1e-10, 1e-9, 1e-8),
        seeds: int = 8,
    ) -> dict[str, Any]:
        """Evaluate near-tie boundary sensitivity under BLAS-scale perturbations."""
        from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

        from ...measures.probes import balanced_accuracy

        n_samples = len(plane_labels)
        n_folds = int(len(np.unique(fold_of_row)))

        def _knn_pred(x_mat: np.ndarray) -> np.ndarray:
            oof = np.empty(n_samples, dtype=object)
            oof[:] = ""
            for fold in range(n_folds):
                held = fold_of_row == fold
                clf = KNeighborsClassifier(n_neighbors=k).fit(
                    x_mat[~held], plane_labels[~held]
                )
                oof[held] = clf.predict(x_mat[held])
            return oof.astype(str)

        base_pred = _knn_pred(space_coords)
        base_ba = round(
            float(balanced_accuracy(plane_labels.astype(str), base_pred)), 6
        )

        nbrs = NearestNeighbors(n_neighbors=k + 2).fit(space_coords)
        dist, _ = nbrs.kneighbors(space_coords)
        gap = dist[:, k] - dist[:, k - 1]
        near_tie = {
            "lt_1e9": int((gap < 1e-9).sum()),
            "lt_1e6": int((gap < 1e-6).sum()),
            "lt_1e3": int((gap < 1e-3).sum()),
        }

        colscale = space_coords.std(0, keepdims=True)
        per_scale: dict[str, Any] = {}
        flip_blas = np.zeros(n_samples, dtype=bool)
        band_blas = [base_ba]

        for sc in scales:
            bas: list[float] = []
            sc_flip = np.zeros(n_samples, dtype=bool)
            exp = int(round(-np.log10(sc)))
            for sd in range(seeds):
                rng = np.random.default_rng(10_000 * exp + sd)
                pert = (
                    space_coords
                    + rng.normal(0.0, sc, space_coords.shape) * colscale
                )
                pr = _knn_pred(pert)
                bas.append(
                    round(
                        float(balanced_accuracy(plane_labels.astype(str), pr)),
                        6,
                    )
                )
                sc_flip |= pr != base_pred
            per_scale[f"rel_{sc:.0e}"] = {
                "ba_min": min(bas),
                "ba_max": max(bas),
                "n_flip": int(sc_flip.sum()),
            }
            if sc <= 1e-9:
                band_blas.extend(bas)
                flip_blas |= sc_flip

        flip_idx = np.flatnonzero(flip_blas)
        all_near_tie = bool(
            len(flip_idx) > 0 and bool((gap[flip_idx] < 1e-3).all())
        )
        return {
            "base_balanced_accuracy": base_ba,
            "near_tie_census_kboundary": near_tie,
            "perturbation_sweep": per_scale,
            "blas_scale_band": {
                "min": min(band_blas),
                "max": max(band_blas),
            },
            "n_images_flip_under_blas_perturb": int(len(flip_idx)),
            "all_flips_are_near_ties_lt_1e3": all_near_tie,
        }
