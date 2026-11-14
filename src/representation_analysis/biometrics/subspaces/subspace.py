# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Shared subspace decomposition, content probing, and transfer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import svd as _scipy_svd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import frozen, pair_sets
from representation_analysis.inputs import frame_lists
from representation_analysis.measures import calibration, probes, space_store


class MultisetCanonicalCorrelationAnalysis:
    """Fits Maxwell-Kettenring sum-of-correlations mCCA."""

    def __init__(
        self,
        features_by_encoder: dict[str, np.ndarray],
        *,
        encoders: list[str] | None = None,
        max_k: int = 50,
    ) -> None:
        self.features_by_encoder = features_by_encoder
        self.encoders = list(pair_sets.PANEL if encoders is None else encoders)
        self.max_k = int(max_k)
        self.num_encoders = len(self.encoders)

    def fit(self) -> dict[str, Any]:
        """Fit the shared canonical basis across all models."""
        whitened_blocks = [
            self._whiten_view(self.features_by_encoder[encoder])[0]
            for encoder in self.encoders
        ]
        concatenated_bases = np.concatenate(whitened_blocks, axis=1)
        shared_left_vectors, singular_values, _ = _scipy_svd(
            concatenated_bases, full_matrices=False, lapack_driver="gesdd"
        )

        effective_k = min(self.max_k, singular_values.size)
        lambda_eigenvalues = singular_values[:effective_k] ** 2
        mean_pairwise_correlation = np.clip(
            (lambda_eigenvalues - 1.0) / max(self.num_encoders - 1.0, 1.0),
            -1.0,
            1.0,
        )
        shared_subspace_basis = shared_left_vectors[:, :effective_k]
        variance_inside = self._compute_variance_inside(
            shared_subspace_basis, effective_k
        )

        return {
            "n_encoders": self.num_encoders,
            "k_max": effective_k,
            "lambda": lambda_eigenvalues.tolist(),
            "rho_bar": mean_pairwise_correlation.tolist(),
            "G_k": shared_subspace_basis,
            "variance_inside_subspace": variance_inside,
        }

    @staticmethod
    def _whiten_view(
        features: np.ndarray, ridge: float = 1e-8
    ) -> tuple[np.ndarray, np.ndarray]:
        centered = np.asarray(features, dtype=np.float64)
        centered = centered - centered.mean(axis=0, keepdims=True)
        left_vectors, singular_vals, right_vectors = _scipy_svd(
            centered, full_matrices=False, lapack_driver="gesdd"
        )
        retained = singular_vals > ridge
        orthonormal_basis = left_vectors[:, retained]
        projection_weights = (
            right_vectors[retained].T / singular_vals[retained]
        )
        return orthonormal_basis, projection_weights

    def _compute_variance_inside(
        self,
        shared_subspace_basis: np.ndarray,
        effective_k: int,
    ) -> dict[str, dict[str, float]]:
        variance_inside_by_encoder: dict[str, dict[str, float]] = {}
        _, reported_k_axes = frozen.axis()

        for encoder in self.encoders:
            features = np.asarray(
                self.features_by_encoder[encoder], dtype=np.float64
            )
            centered = features - features.mean(axis=0, keepdims=True)
            total_variance = float(np.sum(centered * centered))

            projected_coefficients = shared_subspace_basis.T @ centered
            energy_per_axis = np.sum(
                projected_coefficients * projected_coefficients, axis=1
            )
            cumulative_energy = np.cumsum(energy_per_axis)

            variance_inside_by_encoder[encoder] = {
                f"k={k}": float(
                    cumulative_energy[min(k, effective_k) - 1] / total_variance
                )
                if total_variance > 0 else 0.0
                for k in reported_k_axes
                if k <= effective_k
            }

        return variance_inside_by_encoder


class SubspaceVarianceAnalyzer:
    """Decomposes representations inside vs outside shared subspace."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_natural",
        *,
        k_axes: int = 5,
        space_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.k_axes = int(k_axes)
        self.space_dir = space_dir

    def analyze(self) -> dict[str, Any]:
        """Compute variance fraction and agreement inside vs outside."""
        _, features_by_encoder, frame_rows = space_store.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        mcca = MultisetCanonicalCorrelationAnalysis(
            features_by_encoder,
            encoders=pair_sets.PANEL,
            max_k=max(self.k_axes, 20),
        )
        mcca_fit = mcca.fit()
        shared_basis_k = mcca_fit["G_k"][:, : self.k_axes]

        projected_in, residual_out, var_shares = (
            self._project_subspace_features(features_by_encoder, shared_basis_k)
        )
        cka_full, cka_in, cka_out = self._compute_partition_ckas(
            features_by_encoder, projected_in, residual_out
        )

        return {
            "name": "subspace_variance_decomposition",
            "cohort_label": self.cohort_label,
            "n_frames": int(frame_rows.size),
            "k_axes": self.k_axes,
            "encoder_variance_share_inside": var_shares,
            "debiased_cka_full": pair_sets.partition(cka_full),
            "debiased_cka_inside": pair_sets.partition(cka_in),
            "debiased_cka_outside": pair_sets.partition(cka_out),
        }

    def _project_subspace_features(
        self,
        features_by_encoder: dict[str, np.ndarray],
        shared_basis_k: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
        """Project centered features onto canonical basis for energy fractions."""
        inside: dict[str, np.ndarray] = {}
        outside: dict[str, np.ndarray] = {}
        shares: dict[str, float] = {}

        for encoder in pair_sets.PANEL:
            features = np.asarray(
                features_by_encoder[encoder], dtype=np.float64
            )
            centered = features - features.mean(axis=0, keepdims=True)
            projection = shared_basis_k @ (shared_basis_k.T @ centered)
            inside[encoder] = projection
            outside[encoder] = centered - projection
            energy = float(np.sum(centered * centered))
            proj_sq = np.sum(projection * projection)
            shares[encoder] = (
                float(proj_sq / energy) if energy > 0 else 0.0
            )

        return inside, outside, shares

    def _compute_partition_ckas(
        self,
        features_by_encoder: dict[str, np.ndarray],
        inside: dict[str, np.ndarray],
        outside: dict[str, np.ndarray],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Compute debiased CKA on full, inside, and outside subspace."""
        cka_full: dict[str, float] = {}
        cka_in: dict[str, float] = {}
        cka_out: dict[str, float] = {}

        for encoder_a, encoder_b in pair_sets.ALL_PAIRS:
            pair_key = f"{encoder_a}__{encoder_b}"
            cka_full[pair_key] = calibration.cka_from_grams(
                calibration.centred_gram(features_by_encoder[encoder_a]),
                calibration.centred_gram(features_by_encoder[encoder_b]),
            )
            cka_in[pair_key] = calibration.cka_from_grams(
                calibration.centred_gram(inside[encoder_a]),
                calibration.centred_gram(inside[encoder_b]),
            )
            cka_out[pair_key] = calibration.cka_from_grams(
                calibration.centred_gram(outside[encoder_a]),
                calibration.centred_gram(outside[encoder_b]),
            )

        return cka_full, cka_in, cka_out


class SubspaceContentProbeAnalyzer:
    """Evaluates anatomical content decoding on shared mCCA axes."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_natural",
        *,
        k_budgets: tuple[int, ...] = (1, 3, 5, 10, 20),
        seed: int = 0,
        space_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.k_budgets = tuple(k_budgets)
        self.seed = seed
        self.space_dir = space_dir

    def analyze(self) -> dict[str, Any]:
        """Evaluate out-of-fold decoding across cumulative axis budgets."""
        _, features_by_encoder, frame_rows = space_store.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        frame_metadata = frame_lists.read(self.cohort_label)
        mcca = MultisetCanonicalCorrelationAnalysis(
            features_by_encoder,
            encoders=pair_sets.PANEL,
            max_k=max(self.k_budgets),
        )
        shared_basis_max = mcca.fit()["G_k"]

        plane_labels = np.asarray(frame_metadata["plane"]).astype(str)
        patient_folds, _ = probes.stratified_patient_folds(
            plane_labels,
            frame_metadata["patient_id"],
            n_splits=5,
            seed=self.seed,
            row_index=frame_metadata["row_index"],
        )

        curves = self._evaluate_budget_accuracies(
            shared_basis_max, frame_metadata, plane_labels, patient_folds
        )

        return {
            "name": "subspace_content_probing",
            "cohort_label": self.cohort_label,
            "n_frames": int(frame_rows.size),
            "curves": curves,
        }

    def _evaluate_budget_accuracies(
        self,
        shared_basis_max: np.ndarray,
        frame_metadata: dict[str, Any],
        plane_labels: np.ndarray,
        patient_folds: np.ndarray,
    ) -> dict[str, dict[str, float]]:
        """Compute cross-validated accuracy across budget levels."""
        curves: dict[str, dict[str, float]] = {}
        for budget_k in self.k_budgets:
            basis_k = shared_basis_max[:, : int(budget_k)]
            acc_plane = self._cv_classify(basis_k, plane_labels, patient_folds)
            row: dict[str, float] = {"plane_balanced_acc": acc_plane}
            self._evaluate_subplane_and_scanner(
                basis_k, frame_metadata, plane_labels, patient_folds, row
            )
            curves[f"k={budget_k}"] = row
        return curves

    def _evaluate_subplane_and_scanner(
        self,
        basis_k: np.ndarray,
        frame_metadata: dict[str, Any],
        plane_labels: np.ndarray,
        patient_folds: np.ndarray,
        row: dict[str, float],
    ) -> None:
        """Evaluate subplane and scanner decoding if present in metadata."""
        if "sub_plane" in frame_metadata:
            sub_labels = np.asarray(frame_metadata["sub_plane"]).astype(str)
            mask = (plane_labels == "Fetal brain") & ~np.isin(
                sub_labels, ["Unknown", "Other", "Not a Brain", ""]
            )
            if int(mask.sum()) >= 30:
                row["sub_plane_brain_balanced_acc"] = self._cv_classify(
                    basis_k, sub_labels, patient_folds, sample_mask=mask
                )

        if "scanner" in frame_metadata:
            scanner_labels = np.asarray(frame_metadata["scanner"]).astype(str)
            valid = [
                s for s in np.unique(scanner_labels)
                if int(np.sum(scanner_labels == s)) >= 30 and s != "Other"
            ]
            s_mask = np.isin(scanner_labels, valid)
            if int(s_mask.sum()) >= 60:
                row["scanner_balanced_acc"] = self._cv_classify(
                    basis_k, scanner_labels, patient_folds, sample_mask=s_mask
                )

    def _cv_classify(
        self,
        features: np.ndarray,
        target_labels: np.ndarray,
        patient_folds: np.ndarray,
        sample_mask: np.ndarray | None = None,
    ) -> float:
        if sample_mask is not None:
            features = features[sample_mask]
            target_labels = target_labels[sample_mask]
            patient_folds = patient_folds[sample_mask]

        unique_classes = sorted(np.unique(target_labels).tolist())
        if len(unique_classes) < 2:
            return 0.0

        label_to_index = {
            label: idx for idx, label in enumerate(unique_classes)
        }
        integer_targets = np.array(
            [label_to_index[val] for val in target_labels], dtype=np.int64
        )
        out_of_fold_predictions = np.zeros_like(integer_targets)

        # 5-fold patient-stratified cross validation
        for fold_idx in range(5):
            test_mask = patient_folds == fold_idx
            train_mask = ~test_mask
            if not test_mask.any() or not train_mask.any():
                continue

            scaler = StandardScaler().fit(features[train_mask])
            classifier = LogisticRegression(
                C=1.0, max_iter=1000, random_state=self.seed
            )
            classifier.fit(
                scaler.transform(features[train_mask]),
                integer_targets[train_mask],
            )
            out_of_fold_predictions[test_mask] = classifier.predict(
                scaler.transform(features[test_mask])
            )

        return float(
            balanced_accuracy_score(integer_targets, out_of_fold_predictions)
        )


class CrossCohortPooledSubspaceAnalyzer:
    """Evaluates cross-cohort pooled mCCA subspace and leave-one-out transfer."""

    def __init__(
        self,
        cohort_labels: tuple[str, ...] = (
            "FP_BIOMETRIC_balanced/draw_01",
            "UCL_BIOMETRIC",
            "HC18_BIOMETRIC",
            "AFRICAN_BIOMETRIC_unique",
        ),
        *,
        k_axes: int = 5,
        space_dir: str | Path | None = None,
    ) -> None:
        self.cohort_labels = tuple(cohort_labels)
        self.k_axes = int(k_axes)
        self.space_dir = space_dir

    def analyze(self) -> dict[str, Any]:
        """Fit pooled multi-cohort subspace and test out-of-cohort transfer."""
        concatenated_features, slices, total = self._load_and_pool_features()
        mcca = MultisetCanonicalCorrelationAnalysis(
            concatenated_features,
            encoders=pair_sets.PANEL,
            max_k=max(self.k_axes, 20),
        )
        mcca_pooled_fit = mcca.fit()

        leave_one_cohort_out_transfer = self._evaluate_leave_one_cohort_out(
            concatenated_features, slices, total
        )

        return {
            "name": "cross_cohort_pooled_subspace",
            "cohorts": list(self.cohort_labels),
            "n_total_frames": total,
            "pooled_lambda": mcca_pooled_fit["lambda"],
            "pooled_rho_bar": mcca_pooled_fit["rho_bar"],
            "leave_one_cohort_out": leave_one_cohort_out_transfer,
        }

    def _load_and_pool_features(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, tuple[int, int]], int]:
        features_pooled: dict[str, list[np.ndarray]] = {
            e: [] for e in pair_sets.PANEL
        }
        cohort_slices: dict[str, tuple[int, int]] = {}
        frame_cursor = 0

        for cohort_name in self.cohort_labels:
            _, features_by_encoder, frame_rows = space_store.load(
                cohort_name, kind="primary", space_dir=self.space_dir
            )
            cohort_size = int(frame_rows.size)
            cohort_slices[cohort_name] = (
                frame_cursor, frame_cursor + cohort_size
            )
            frame_cursor += cohort_size

            for encoder in pair_sets.PANEL:
                features = features_by_encoder[encoder]
                centered = features - features.mean(axis=0, keepdims=True)
                features_pooled[encoder].append(centered)

        concatenated_features = {
            encoder: np.concatenate(features_pooled[encoder], axis=0)
            for encoder in pair_sets.PANEL
        }
        return concatenated_features, cohort_slices, frame_cursor

    def _fit_mcca_train_weights(
        self,
        features_train: dict[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Whitening SVD per view followed by joint MCCA SVD on train frames."""
        train_blocks: list[np.ndarray] = []
        projection_maps: dict[str, np.ndarray] = {}

        for encoder in pair_sets.PANEL:
            mean_vec = features_train[encoder].mean(axis=0, keepdims=True)
            centered = features_train[encoder] - mean_vec
            u_svd, s_svd, vt_svd = _scipy_svd(
                centered, full_matrices=False, lapack_driver="gesdd"
            )
            valid_rank = s_svd > 1e-8
            train_blocks.append(u_svd[:, valid_rank])
            projection_maps[encoder] = vt_svd[valid_rank].T / s_svd[valid_rank]

        _, _, vt_mcca = _scipy_svd(
            np.concatenate(train_blocks, axis=1),
            full_matrices=False,
            lapack_driver="gesdd",
        )
        return projection_maps, vt_mcca[: self.k_axes].T

    def _evaluate_leave_one_cohort_out(
        self,
        concatenated_features: dict[str, np.ndarray],
        cohort_slices: dict[str, tuple[int, int]],
        total_frames: int,
    ) -> dict[str, Any]:
        """Leave each cohort out, fit MCCA on remainder, measure alignment."""
        results: dict[str, Any] = {}

        for held_out in self.cohort_labels:
            start_idx, end_idx = cohort_slices[held_out]
            train_mask = np.ones(total_frames, dtype=bool)
            train_mask[start_idx:end_idx] = False

            f_train = {
                e: concatenated_features[e][train_mask]
                for e in pair_sets.PANEL
            }
            f_test = {
                e: concatenated_features[e][start_idx:end_idx]
                for e in pair_sets.PANEL
            }

            maps, shared_weights_k = self._fit_mcca_train_weights(f_train)
            test_views = self._project_test_views(
                f_test, maps, shared_weights_k
            )
            rho_axis = self._compute_test_concordance_by_axis(test_views)

            results[held_out] = {
                "n_test_frames": int(end_idx - start_idx),
                "held_out_rho_bar_top_k": rho_axis,
            }

        return results

    def _project_test_views(
        self,
        features_test: dict[str, np.ndarray],
        projection_maps: dict[str, np.ndarray],
        shared_weights_k: np.ndarray,
    ) -> list[np.ndarray]:
        test_views: list[np.ndarray] = []
        weight_offset = 0

        for encoder in pair_sets.PANEL:
            whitening_map = projection_maps[encoder]
            dimension_e = whitening_map.shape[1]
            weights_block = shared_weights_k[
                weight_offset : weight_offset + dimension_e
            ]
            weight_offset += dimension_e

            mean_vec = features_test[encoder].mean(axis=0, keepdims=True)
            centered_test = features_test[encoder] - mean_vec
            projection_test = centered_test @ (whitening_map @ weights_block)

            col_norms = np.linalg.norm(projection_test, axis=0, keepdims=True)
            safe_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
            test_views.append(projection_test / safe_norms)

        return test_views

    def _compute_test_concordance_by_axis(
        self,
        projected_test_views: list[np.ndarray],
    ) -> list[float]:
        rho_by_axis: list[float] = []
        num_encoders = len(pair_sets.PANEL)

        for axis_idx in range(self.k_axes):
            axis_columns = np.column_stack([
                view[:, axis_idx] for view in projected_test_views
            ])
            correlation_matrix = axis_columns.T @ axis_columns
            rho_bar = float(
                (np.sum(correlation_matrix) - num_encoders)
                / (num_encoders * (num_encoders - 1))
            )
            rho_by_axis.append(rho_bar)

        return rho_by_axis
