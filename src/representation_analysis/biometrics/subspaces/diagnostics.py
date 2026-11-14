# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Subspace reverse-predictivity, complement Fisher/kNN, and spectrum controls."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from ...config import Config
from ...experiments.capacity.resnet_series import PANEL_ENCODERS
from ...measures import ReleaseSpace
from ...measures.alignment import (
    centred_gram,
    cka_from_grams,
    hsic_unbiased_fast,
)
from ...measures.probes import balanced_accuracy

FULL_SPECTRAL_M: tuple[int, ...] = (1, 2, 5, 10, 20, 34, 50, 150)
SHARED_SPECTRAL_M: tuple[int, ...] = (1, 2, 5, 10, 20, 34)
SC_M: int = 2
KNN_K: tuple[int, ...] = (10, 49)


def _round_or_none(val: float | None, dp: int = 6) -> float | None:
    """Round finite floats to `dp` decimal places."""
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), dp)


class ComplementSubspaceChecker:
    """Evaluates Fisher ratio and kNN accuracy in shared vs complement subspaces.

    Tests whether anatomical plane separability resides in the 34 GCCA shared
    canonical directions, the 116 orthonormal complement, or 116 random
    directions.
    """

    def __init__(
        self,
        config: Config | None = None,
        panel_encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.panel_encoders = panel_encoders

    @staticmethod
    def consensus_basis(
        views: dict[str, np.ndarray], order: tuple[str, ...], d: int
    ) -> np.ndarray:
        """Compute top-d left singular vectors of concatenated centred panel."""
        cat = np.concatenate([views[name] for name in order], axis=1)
        centred = cat - cat.mean(0, keepdims=True)
        left, _, _ = np.linalg.svd(centred, full_matrices=False)
        return np.ascontiguousarray(left[:, :d])

    @staticmethod
    def canonical_directions(
        features: np.ndarray, consensus_u: np.ndarray
    ) -> np.ndarray:
        """Compute orthonormal feature-space directions aligned with U."""
        w_mat, _ = np.linalg.qr(features.T @ consensus_u)
        return w_mat[:, : consensus_u.shape[1]]

    @staticmethod
    def orthonormal_complement(
        w_mat: np.ndarray, width: int, seed: int = 0
    ) -> np.ndarray:
        """Compute the (width - d) orthonormal complement of W in R^width."""
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((width, width - w_mat.shape[1]))
        full_q, _ = np.linalg.qr(np.concatenate([w_mat, noise], axis=1))
        return full_q[:, w_mat.shape[1] :]

    @staticmethod
    def fisher_ratio(
        features: np.ndarray, plane_labels: np.ndarray
    ) -> float | None:
        """Compute trace(between-class scatter) / trace(within-class scatter)."""
        classes = np.unique(plane_labels)
        mean_all = features.mean(0)
        s_between = 0.0
        s_within = 0.0
        for cls in classes:
            sub = features[plane_labels == cls]
            mean_c = sub.mean(0)
            s_between += len(sub) * float(np.sum((mean_c - mean_all) ** 2))
            s_within += float(np.sum((sub - mean_c) ** 2))
        return (s_between / s_within) if s_within > 0.0 else None

    @staticmethod
    def knn_oof_accuracy(
        features: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        k: int,
        scaled: bool = False,
    ) -> float:
        """Patient-grouped out-of-fold kNN balanced accuracy."""
        oof = np.empty(len(plane_labels), dtype=object)
        oof[:] = ""
        for fold in range(n_folds):
            held = fold_of_row == fold
            if scaled:
                scaler = StandardScaler().fit(features[~held])
                tr = scaler.transform(features[~held])
                te = scaler.transform(features[held])
            else:
                tr, te = features[~held], features[held]
            clf = KNeighborsClassifier(n_neighbors=k).fit(
                tr, plane_labels[~held]
            )
            oof[held] = clf.predict(te)
        return float(
            balanced_accuracy(plane_labels.astype(str), oof.astype(str))
        )

    def evaluate_encoder_subspaces(
        self,
        features: np.ndarray,
        consensus_u: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        random_draws: int = 20,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Compute Fisher ratios and kNN accuracies across all subspaces."""
        width = features.shape[1]
        w_shared = self.canonical_directions(features, consensus_u)
        w_comp = self.orthonormal_complement(w_shared, width, seed=0)
        comp_coords = features @ w_comp
        shared_coords = features @ w_shared
        rand_dim = width - consensus_u.shape[1]

        fold_fisher: dict[str, list[float | None]] = {
            "complement_116": [],
            "shared_34": [],
            "full_150": [],
        }
        for fold in range(n_folds):
            tr = fold_of_row != fold
            fold_fisher["complement_116"].append(
                self.fisher_ratio(comp_coords[tr], plane_labels[tr])
            )
            fold_fisher["shared_34"].append(
                self.fisher_ratio(shared_coords[tr], plane_labels[tr])
            )
            fold_fisher["full_150"].append(
                self.fisher_ratio(features[tr], plane_labels[tr])
            )

        fisher_means = {
            k: _round_or_none(
                float(np.mean([x for x in v if x is not None]))
                if any(x is not None for x in v)
                else None
            )
            for k, v in fold_fisher.items()
        }

        knn: dict[str, Any] = {
            "complement_116": {},
            "shared_34": {},
            "full_150": {},
            "random_116": {},
        }
        for k_val in KNN_K:
            knn["complement_116"][f"k{k_val}"] = _round_or_none(
                self.knn_oof_accuracy(
                    comp_coords,
                    plane_labels,
                    fold_of_row,
                    n_folds,
                    k_val,
                    False,
                )
            )
            knn["shared_34"][f"k{k_val}"] = _round_or_none(
                self.knn_oof_accuracy(
                    shared_coords,
                    plane_labels,
                    fold_of_row,
                    n_folds,
                    k_val,
                    False,
                )
            )
            knn["full_150"][f"k{k_val}"] = _round_or_none(
                self.knn_oof_accuracy(
                    features, plane_labels, fold_of_row, n_folds, k_val, False
                )
            )

        if random_draws > 0:
            rand_vals: dict[int, list[float]] = {k_val: [] for k_val in KNN_K}
            for draw in range(random_draws):
                rng = np.random.default_rng(seed + draw)
                q_rand, _ = np.linalg.qr(
                    rng.standard_normal((width, rand_dim))
                )
                coords_r = features @ q_rand[:, :rand_dim]
                for k_val in KNN_K:
                    rand_vals[k_val].append(
                        self.knn_oof_accuracy(
                            coords_r,
                            plane_labels,
                            fold_of_row,
                            n_folds,
                            k_val,
                            False,
                        )
                    )
            for k_val in KNN_K:
                arr = np.asarray(rand_vals[k_val], dtype=float)
                knn["random_116"][f"k{k_val}"] = {
                    "mean": _round_or_none(float(np.mean(arr))),
                    "p95": _round_or_none(float(np.percentile(arr, 95))),
                    "draws": int(random_draws),
                }

        return {
            "fisher_ratio": fisher_means,
            "fisher_ratio_per_training_fold": {
                k: [_round_or_none(x) for x in v]
                for k, v in fold_fisher.items()
            },
            "knn_balanced_accuracy": knn,
        }


class LinearProbeSubspaceDiagnostics:
    """Evaluates subspace reverse predictivity and spectral curves.

    Implements Kutluozen, Interno & Klindt (2026) reverse predictivity R2_rev,
    spectral ceiling C2, ratio R2_rev / C2, and participation ratio PR across
    full 150-d space, 34 shared canonical directions, 116 complement, and 20
    random 34-d subspaces.
    """

    def __init__(
        self,
        config: Config | None = None,
        checker: ComplementSubspaceChecker | None = None,
        panel_encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.checker = checker or ComplementSubspaceChecker(
            self.config, panel_encoders=panel_encoders
        )
        self.panel_encoders = panel_encoders

    @staticmethod
    def _class_mean_predictions(
        x_train: np.ndarray,
        plane_train: np.ndarray,
        x_eval: np.ndarray,
        plane_eval: np.ndarray,
        classes: np.ndarray,
        fallback: np.ndarray,
    ) -> np.ndarray:
        """Predict per-class training mean for each evaluation row."""
        pred = np.empty_like(x_eval)
        for cls in classes:
            sel_tr = plane_train == cls
            mean_c = x_train[sel_tr].mean(0) if sel_tr.any() else fallback
            pred[plane_eval == cls] = mean_c
        return pred

    @classmethod
    def reverse_r2_pooled(
        cls,
        features: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        classes: np.ndarray,
    ) -> tuple[float | None, float, float]:
        """Compute out-of-fold pooled reverse R2 of features on plane one-hot."""
        ss_res = 0.0
        ss_tot = 0.0
        for fold in range(n_folds):
            held = fold_of_row == fold
            tr = ~held
            mu_tr = features[tr].mean(0, keepdims=True)
            pred = cls._class_mean_predictions(
                features[tr],
                plane_labels[tr],
                features[held],
                plane_labels[held],
                classes,
                mu_tr[0],
            )
            ss_res += float(np.sum((features[held] - pred) ** 2))
            ss_tot += float(np.sum((features[held] - mu_tr) ** 2))
        r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None
        return r2, ss_res, ss_tot

    @classmethod
    def reverse_r2_in_sample(
        cls,
        features: np.ndarray,
        plane_labels: np.ndarray,
        classes: np.ndarray,
    ) -> float | None:
        """Compute in-sample reverse R2 of features on plane one-hot."""
        mu = features.mean(0, keepdims=True)
        pred = cls._class_mean_predictions(
            features, plane_labels, features, plane_labels, classes, mu[0]
        )
        ssr = float(np.sum((features - pred) ** 2))
        sst = float(np.sum((features - mu) ** 2))
        return (1.0 - ssr / sst) if sst > 0.0 else None

    @staticmethod
    def ceiling_and_participation_ratio(
        features: np.ndarray,
    ) -> tuple[float | None, float | None, float]:
        """Compute spectral ceiling C2, participation ratio PR, and trace."""
        centred = features - features.mean(0, keepdims=True)
        cov = (centred.T @ centred) / max(len(features) - 1, 1)
        eigvals = np.clip(np.linalg.eigvalsh(cov), 0.0, None)[::-1]
        tot = float(eigvals.sum())
        sq = float(np.sum(eigvals**2))
        c2 = (
            float((eigvals[0] + eigvals[1]) / tot)
            if (tot > 0.0 and len(eigvals) >= 2)
            else None
        )
        pr = float((tot**2) / sq) if sq > 0.0 else None
        return c2, pr, tot

    def compute_reverse_predictivity_block(
        self,
        features: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        classes: np.ndarray,
    ) -> dict[str, Any]:
        """Compute reverse predictivity metrics for one feature subspace."""
        r2, ss_res, ss_tot = self.reverse_r2_pooled(
            features, plane_labels, fold_of_row, n_folds, classes
        )
        c2, pr, tot = self.ceiling_and_participation_ratio(features)
        ratio = (
            (r2 / c2) if (r2 is not None and c2 not in (None, 0.0)) else None
        )
        return {
            "r2_rev": _round_or_none(r2),
            "r2_rev_in_sample": _round_or_none(
                self.reverse_r2_in_sample(features, plane_labels, classes)
            ),
            "ceiling_c2": _round_or_none(c2),
            "ratio_r2_over_c2": _round_or_none(ratio),
            "participation_ratio": _round_or_none(pr),
            "total_variance": _round_or_none(tot),
            "ss_res_pooled_test": ss_res,
            "ss_tot_pooled_test": ss_tot,
        }

    def compute_pca_whitened_curve(
        self,
        features: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        classes: np.ndarray,
        m_list: tuple[int, ...] = FULL_SPECTRAL_M,
    ) -> dict[str, float | None]:
        """Compute reverse R2 on top-m PCA-whitened components fit per fold."""
        curve: dict[str, float | None] = {}
        for m_val in m_list:
            ss_res = 0.0
            ss_tot = 0.0
            for fold in range(n_folds):
                held = fold_of_row == fold
                tr = ~held
                mu = features[tr].mean(0, keepdims=True)
                x_tr = features[tr] - mu
                _, sv, vt = np.linalg.svd(x_tr, full_matrices=False)
                k = min(m_val, vt.shape[0])
                v_mat = vt[:k].T
                s_vec = sv[:k].copy()
                scale = np.sqrt(len(x_tr) - 1) / np.where(
                    s_vec > 1e-12, s_vec, 1.0
                )
                y_tr = (x_tr @ v_mat) * scale
                y_te = ((features[held] - mu) @ v_mat) * scale
                mu_y = y_tr.mean(0, keepdims=True)
                pred = self._class_mean_predictions(
                    y_tr,
                    plane_labels[tr],
                    y_te,
                    plane_labels[held],
                    classes,
                    mu_y[0],
                )
                ss_res += float(np.sum((y_te - pred) ** 2))
                ss_tot += float(np.sum((y_te - mu_y) ** 2))
            curve[f"m{m_val}"] = _round_or_none(
                (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None
            )
        return curve

    def compute_shared_order_curve(
        self,
        shared_coords: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        classes: np.ndarray,
        m_list: tuple[int, ...] = SHARED_SPECTRAL_M,
    ) -> dict[str, float | None]:
        """Compute reverse R2 on first-m shared coordinates (whitened per fold)."""
        curve: dict[str, float | None] = {}
        for m_val in m_list:
            scm = shared_coords[:, :m_val]
            ss_res = 0.0
            ss_tot = 0.0
            for fold in range(n_folds):
                held = fold_of_row == fold
                tr = ~held
                mu = scm[tr].mean(0, keepdims=True)
                sd = scm[tr].std(0, keepdims=True)
                sd[sd < 1e-12] = 1.0
                y_tr = (scm[tr] - mu) / sd
                y_te = (scm[held] - mu) / sd
                mu_y = y_tr.mean(0, keepdims=True)
                pred = self._class_mean_predictions(
                    y_tr,
                    plane_labels[tr],
                    y_te,
                    plane_labels[held],
                    classes,
                    mu_y[0],
                )
                ss_res += float(np.sum((y_te - pred) ** 2))
                ss_tot += float(np.sum((y_te - mu_y) ** 2))
            curve[f"m{m_val}"] = _round_or_none(
                (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None
            )
        return curve


class SpectrumControlAnalyzer:
    """Computes spectrum-equalised debiased CKA across the 16-encoder panel.

    Replaces each encoder's 150-space singular values with a common unit-sum-of-
    squares reference spectrum while preserving its left singular vectors U.
    """

    def __init__(
        self,
        config: Config | None = None,
        components: int = 150,
    ) -> None:
        self.config = config or Config()
        self.components = components

    def compute_spectrum_equalised_cka(
        self,
        cache_dir: str | Path,
        rows: np.ndarray,
        encoder_order: list[str] | tuple[str, ...] = PANEL_ENCODERS,
    ) -> dict[str, Any]:
        """Build U diag(S_ref) representations and compute 16x16 debiased CKA."""
        self.config.apply_threads()
        builder = ReleaseSpace(
            self.config, width=self.components, prescale="standardise"
        )
        u_dict: dict[str, np.ndarray] = {}
        sv_dict: dict[str, np.ndarray] = {}
        min_rank = self.components

        for enc in encoder_order:
            block = np.load(Path(cache_dir) / f"E_{enc}.npy")[rows].astype(
                np.float64
            )
            scores = builder.build(enc, block).unwhitened
            uu, ss, _ = np.linalg.svd(scores, full_matrices=False)
            min_rank = min(min_rank, int(ss.shape[0]))
            u_dict[enc] = uu
            sv_dict[enc] = ss

        snorm = {
            enc: (
                sv_dict[enc][:min_rank]
                / (np.sqrt((sv_dict[enc][:min_rank] ** 2).sum()) + 1e-12)
            )
            for enc in encoder_order
        }
        s_ref = np.mean([snorm[enc] for enc in encoder_order], axis=0)
        s_ref = s_ref / (np.sqrt((s_ref**2).sum()) + 1e-12)

        grams: dict[str, np.ndarray] = {}
        self_hsic: dict[str, float] = {}
        for enc in encoder_order:
            x_prime = u_dict[enc][:, :min_rank] * s_ref[None, :min_rank]
            gram = centred_gram(x_prime)
            grams[enc] = gram
            self_hsic[enc] = float(hsic_unbiased_fast(gram, gram))

        n_enc = len(encoder_order)
        mat = np.full((n_enc, n_enc), np.nan)
        for i, j in itertools.combinations(range(n_enc), 2):
            enc_i, enc_j = encoder_order[i], encoder_order[j]
            val = float(
                cka_from_grams(
                    grams[enc_i],
                    grams[enc_j],
                    self_hsic[enc_i],
                    self_hsic[enc_j],
                )
            )
            mat[i, j] = mat[j, i] = val
        np.fill_diagonal(mat, 1.0)
        offdiag = mat[~np.eye(n_enc, dtype=bool)]

        return {
            "analysis": "spectrum_equalised_cka_control",
            "n_rows": int(len(rows)),
            "components_used": int(min_rank),
            "encoder_order": list(encoder_order),
            "spectrum_equalised_cka_matrix_16x16": mat.tolist(),
            "mean_offdiag_spectrum_equalised_cka": float(np.nanmean(offdiag)),
            "reference_spectrum": [float(x) for x in s_ref[:min_rank]],
            "per_encoder_singular_values_150": {
                enc: [float(x) for x in sv_dict[enc][:min_rank]]
                for enc in encoder_order
            },
        }
