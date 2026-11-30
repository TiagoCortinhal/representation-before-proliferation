#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Gram-cached debiased CKA, Procrustes, sparse k-NN, and two-step calibration."""

from __future__ import annotations

import numpy as np
from scipy.linalg import svd as _scipy_svd


class AlignmentMetrics:
    """Stateless kernel, Procrustes, and neighbourhood alignment measures."""

    @staticmethod
    def centred_gram(X: np.ndarray) -> np.ndarray:
        """Mean-centred Gram matrix `X_c @ X_c.T` in float64."""
        xc = np.asarray(X, dtype=np.float64)
        xc = xc - xc.mean(axis=0, keepdims=True)
        return xc @ xc.T

    @staticmethod
    def hsic_unbiased(K: np.ndarray, L: np.ndarray) -> float:
        """Unbiased HSIC estimator from symmetric Gram matrices `K` and `L`."""
        k64 = np.asarray(K, dtype=np.float64)
        l64 = np.asarray(L, dtype=np.float64)
        n = int(k64.shape[0])
        if n < 4:
            return 0.0
        kt, lt = k64.copy(), l64.copy()
        np.fill_diagonal(kt, 0.0)
        np.fill_diagonal(lt, 0.0)
        term1 = float(np.sum(kt * lt))
        sum_k, sum_l = kt.sum(axis=1), lt.sum(axis=1)
        term2 = (float(sum_k.sum()) * float(sum_l.sum())) / ((n - 1.0) * (n - 2.0))
        term3 = 2.0 * float(sum_k @ sum_l) / (n - 2.0)
        return (term1 + term2 - term3) / (n * (n - 3.0))

    @staticmethod
    def _hsic_asymmetric(mat_k: np.ndarray, mat_l: np.ndarray) -> float:
        n = int(mat_k.shape[0])
        if n < 4:
            return 0.0
        kt, lt = mat_k.copy(), mat_l.copy()
        np.fill_diagonal(kt, 0.0)
        np.fill_diagonal(lt, 0.0)
        term1 = float(np.sum(kt * lt.T))
        sum_k, sum_l = kt.sum(axis=1), lt.sum(axis=0)
        term2 = (float(sum_k.sum()) * float(sum_l.sum())) / ((n - 1.0) * (n - 2.0))
        term3 = 2.0 * float(sum_k @ sum_l) / (n - 2.0)
        return (term1 + term2 - term3) / (n * (n - 3.0))

    @classmethod
    def cka_from_grams(
        cls,
        K: np.ndarray,
        L: np.ndarray,
        self_k: float | None = None,
        self_l: float | None = None,
    ) -> float:
        """Debiased linear CKA from precomputed Gram matrices `K` and `L`."""
        hk = cls.hsic_unbiased(K, K) if self_k is None else float(self_k)
        hl = cls.hsic_unbiased(L, L) if self_l is None else float(self_l)
        if hk <= 0.0 or hl <= 0.0:
            return 0.0
        return float(cls.hsic_unbiased(K, L) / np.sqrt(hk * hl))

    @staticmethod
    def biased_cka(X: np.ndarray, Y: np.ndarray) -> float:
        """Biased linear CKA in feature space."""
        xc = np.asarray(X, dtype=np.float64)
        yc = np.asarray(Y, dtype=np.float64)
        xc = xc - xc.mean(axis=0, keepdims=True)
        yc = yc - yc.mean(axis=0, keepdims=True)
        denom = float(np.linalg.norm(xc.T @ xc, "fro") * np.linalg.norm(yc.T @ yc, "fro"))
        if denom <= 0.0:
            return 0.0
        xty = xc.T @ yc
        return float(np.sum(xty * xty)) / denom

    @staticmethod
    def deconfound_kernel(K: np.ndarray, C: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
        """Project out covariates `C` from Gram matrix `K`."""
        k64 = np.asarray(K, dtype=np.float64)
        c64 = np.asarray(C, dtype=np.float64)
        if c64.ndim == 1:
            c64 = c64[:, None]
        n = k64.shape[0]
        c1 = np.column_stack([np.ones(n, dtype=np.float64), c64])
        gram_c = c1.T @ c1 + ridge * np.eye(c1.shape[1], dtype=np.float64)
        proj = c1 @ np.linalg.solve(gram_c, c1.T)
        resid = np.eye(n, dtype=np.float64) - proj
        return resid @ k64 @ resid

    @staticmethod
    def _normalise_centred(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        xc = np.asarray(X, dtype=np.float64)
        yc = np.asarray(Y, dtype=np.float64)
        xc = xc - xc.mean(axis=0, keepdims=True)
        yc = yc - yc.mean(axis=0, keepdims=True)
        return xc, yc, float(np.linalg.norm(xc, "fro")), float(np.linalg.norm(yc, "fro"))

    @classmethod
    def procrustes_similarity(cls, X: np.ndarray, Y: np.ndarray) -> float:
        """Orthogonal Procrustes similarity on Frobenius-normalised centred spaces."""
        xc, yc, nx, ny = cls._normalise_centred(X, Y)
        if nx <= 0.0 or ny <= 0.0:
            return 0.0
        _, s, _ = _scipy_svd((xc / nx).T @ (yc / ny), full_matrices=False, lapack_driver="gesdd")
        return float(np.clip(np.sum(s), 0.0, 1.0))

    @classmethod
    def procrustes_residuals(cls, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float]:
        """Per-frame squared Procrustes residuals and total similarity."""
        xc, yc, nx, ny = cls._normalise_centred(X, Y)
        if nx <= 0.0 or ny <= 0.0:
            return np.zeros(xc.shape[0], dtype=np.float64), 0.0
        xn, yn = xc / nx, yc / ny
        d_max = max(xn.shape[1], yn.shape[1])
        if xn.shape[1] < d_max:
            xn = np.pad(xn, ((0, 0), (0, d_max - xn.shape[1])))
        if yn.shape[1] < d_max:
            yn = np.pad(yn, ((0, 0), (0, d_max - yn.shape[1])))
        u, s, vt = _scipy_svd(xn.T @ yn, full_matrices=False, lapack_driver="gesdd")
        diff = xn @ (u @ vt) - yn
        return np.sum(diff * diff, axis=1), float(np.clip(np.sum(s), 0.0, 1.0))

    @staticmethod
    def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
        """Compute off-diagonal pairwise cosine similarity matrix on standardised rows."""
        z = np.asarray(X, dtype=np.float64)
        z = z - z.mean(axis=0, keepdims=True)
        sd = z.std(axis=0, ddof=1, keepdims=True)
        z = z / np.where(sd > 1e-12, sd, 1.0)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        zn = z / np.where(norms > 1e-12, norms, 1.0)
        sim = zn @ zn.T
        np.fill_diagonal(sim, -np.inf)
        return sim

    @classmethod
    def top_k_indices(cls, X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-`k` cosine neighbour indices and similarities per frame."""
        sim = cls.cosine_similarity_matrix(X)
        n = sim.shape[0]
        k_eff = min(int(k), n - 1)
        part = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(n)[:, None]
        vals = sim[rows, part]
        order = np.argsort(-vals, axis=1)
        return part[rows, order], vals[rows, order]

    @staticmethod
    def mutual_knn_sparse(idx_x: np.ndarray, idx_y: np.ndarray) -> tuple[float, np.ndarray]:
        """Mean and per-frame mutual k-NN overlap from top-`k` index arrays."""
        n, k = idx_x.shape
        per_frame = np.empty(n, dtype=np.float64)
        for i in range(n):
            per_frame[i] = len(set(idx_x[i].tolist()).intersection(idx_y[i].tolist())) / float(k)
        return float(per_frame.mean()), per_frame

    @staticmethod
    def cknna_sparse(idx_x: np.ndarray, sim_x: np.ndarray, idx_y: np.ndarray, sim_y: np.ndarray) -> float:
        """Local CKNNA from top-`k` indices and cosine similarities."""
        n, k = idx_x.shape
        scores = np.empty(n, dtype=np.float64)
        for i in range(n):
            mx = {int(j): float(s) for j, s in zip(idx_x[i], sim_x[i])}
            my = {int(j): float(s) for j, s in zip(idx_y[i], sim_y[i])}
            common = sorted(set(mx).intersection(my))
            if len(common) < 2:
                scores[i] = len(common) / float(k)
                continue
            vx = np.array([mx[j] for j in common], dtype=np.float64)
            vy = np.array([my[j] for j in common], dtype=np.float64)
            vx -= vx.mean()
            vy -= vy.mean()
            denom = float(np.linalg.norm(vx) * np.linalg.norm(vy))
            corr = float(np.clip(vx @ vy / denom, 0.0, 1.0)) if denom > 1e-12 else 1.0
            scores[i] = (len(common) / float(k)) * corr
        return float(scores.mean())

    @staticmethod
    def _topk_mask(gram: np.ndarray, k: int) -> np.ndarray:
        n = len(gram)
        gh = gram.copy()
        np.fill_diagonal(gh, -np.inf)
        idx = np.argsort(-(np.round(gh * 1e12) / 1e12), axis=1, kind="stable")[:, :k]
        mask = np.zeros((n, n), dtype=np.float64)
        mask[np.arange(n)[:, None], idx] = 1.0
        return mask

    @classmethod
    def cknna_score(cls, features_a: np.ndarray, features_b: np.ndarray, k: int, normalize: bool = True) -> float:
        """Unbiased CKNNA similarity between `features_a` and `features_b`."""
        k_val = int(k)
        if k_val < 2:
            raise ValueError("CKNNA requires k >= 2")
        fa = np.asarray(features_a, dtype=np.float64)
        fb = np.asarray(features_b, dtype=np.float64)
        if normalize:
            fa = fa / (np.linalg.norm(fa, axis=1, keepdims=True) + 1e-12)
            fb = fb / (np.linalg.norm(fb, axis=1, keepdims=True) + 1e-12)
        with np.errstate(all="ignore"):
            gram_a, gram_b = fa @ fa.T, fb @ fb.T
        mask_a = cls._topk_mask(gram_a, k_val)
        mask_b = cls._topk_mask(gram_b, k_val)
        mask_ab = mask_a * mask_b
        sim_kl = cls._hsic_asymmetric(mask_ab * gram_a, mask_ab * gram_b)
        sim_kk = cls._hsic_asymmetric(mask_a * gram_a, mask_a * gram_a)
        sim_ll = cls._hsic_asymmetric(mask_b * gram_b, mask_b * gram_b)
        return float(sim_kl / (np.sqrt(max(sim_kk * sim_ll, 0.0)) + 1e-6))

    @staticmethod
    def two_step_calibrate(s_trained: float, s_rand: float, ceiling: float) -> dict[str, float]:
        """Random-floor subtraction and ceiling-gap scaling."""
        excess = float(s_trained) - float(s_rand)
        denom_floor = 1.0 - float(s_rand)
        ceil_gap = float(ceiling) - float(s_rand)
        return {
            "raw": float(s_trained),
            "random_floor": float(s_rand),
            "excess_over_random": excess,
            "floor_subtracted": excess / denom_floor if abs(denom_floor) > 1e-12 else 0.0,
            "ceiling": float(ceiling),
            "ceiling_minus_random": ceil_gap,
            "fully_calibrated": excess / ceil_gap if abs(ceil_gap) > 1e-12 else 0.0,
        }


centred_gram = AlignmentMetrics.centred_gram
hsic_unbiased_fast = AlignmentMetrics.hsic_unbiased
cka_from_grams = AlignmentMetrics.cka_from_grams
biased_cka = AlignmentMetrics.biased_cka
deconfound_kernel = AlignmentMetrics.deconfound_kernel
procrustes_similarity = AlignmentMetrics.procrustes_similarity
procrustes_residuals = AlignmentMetrics.procrustes_residuals
_cosine_sim_matrix = AlignmentMetrics.cosine_similarity_matrix
top_k_indices = AlignmentMetrics.top_k_indices
mutual_knn_sparse = AlignmentMetrics.mutual_knn_sparse
cknna_sparse = AlignmentMetrics.cknna_sparse
cknna_score = AlignmentMetrics.cknna_score
two_step_calibrate = AlignmentMetrics.two_step_calibrate
