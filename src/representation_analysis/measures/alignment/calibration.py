# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Gram-cached debiased CKA, Procrustes, sparse kNN, and two-step calibration.

Consolidates the calibrated similarity primitives used by E2, E21, E3, E11, E18,
and C7 into a single light-import module.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import svd as _scipy_svd


def centred_gram(X: np.ndarray) -> np.ndarray:
    """Return the mean-centred Gram matrix ``X_c @ X_c.T`` in ``float64``."""
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    return Xc @ Xc.T


def hsic_unbiased_fast(K: np.ndarray, L: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC estimator from Gram matrices K and L."""
    K64 = np.asarray(K, dtype=np.float64)
    L64 = np.asarray(L, dtype=np.float64)
    n = int(K64.shape[0])
    if n < 4:
        return 0.0
    Kt = K64.copy()
    Lt = L64.copy()
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)
    term1 = float(np.sum(Kt * Lt))
    sum_k = Kt.sum(axis=1)
    sum_l = Lt.sum(axis=1)
    all_k = float(sum_k.sum())
    all_l = float(sum_l.sum())
    term2 = (all_k * all_l) / ((n - 1.0) * (n - 2.0))
    term3 = 2.0 * float(sum_k @ sum_l) / (n - 2.0)
    return (term1 + term2 - term3) / (n * (n - 3.0))


def cka_from_grams(
    K: np.ndarray,
    L: np.ndarray,
    self_k: float | None = None,
    self_l: float | None = None,
) -> float:
    """Compute debiased linear CKA from precomputed Gram matrices ``K`` and ``L``."""
    hk = hsic_unbiased_fast(K, K) if self_k is None else float(self_k)
    hl = hsic_unbiased_fast(L, L) if self_l is None else float(self_l)
    if hk <= 0.0 or hl <= 0.0:
        return 0.0
    hkl = hsic_unbiased_fast(K, L)
    return float(hkl / np.sqrt(hk * hl))


def biased_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Standard (biased) linear CKA in feature space."""
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    xty = Xc.T @ Yc
    xtx = Xc.T @ Xc
    yty = Yc.T @ Yc
    denom = float(np.linalg.norm(xtx, "fro") * np.linalg.norm(yty, "fro"))
    if denom <= 0.0:
        return 0.0
    num = float(np.sum(xty * xty))
    return num / denom


def deconfound_kernel(
    K: np.ndarray, C: np.ndarray, ridge: float = 1e-6
) -> np.ndarray:
    """Project out nuisance covariates ``C`` from Gram matrix ``K``."""
    K64 = np.asarray(K, dtype=np.float64)
    C64 = np.asarray(C, dtype=np.float64)
    if C64.ndim == 1:
        C64 = C64[:, None]
    n = K64.shape[0]
    C1 = np.column_stack([np.ones(n, dtype=np.float64), C64])
    gram_c = C1.T @ C1 + ridge * np.eye(C1.shape[1], dtype=np.float64)
    proj = C1 @ np.linalg.solve(gram_c, C1.T)
    R = np.eye(n, dtype=np.float64) - proj
    return R @ K64 @ R


def procrustes_similarity(X: np.ndarray, Y: np.ndarray) -> float:
    """Orthogonal Procrustes similarity on Frobenius-normalised centred spaces."""
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    nx = float(np.linalg.norm(Xc, "fro"))
    ny = float(np.linalg.norm(Yc, "fro"))
    if nx <= 0.0 or ny <= 0.0:
        return 0.0
    Xn = Xc / nx
    Yn = Yc / ny
    _, s, _ = _scipy_svd(Xn.T @ Yn, full_matrices=False, lapack_driver="gesdd")
    return float(np.clip(np.sum(s), 0.0, 1.0))


def procrustes_residuals(
    X: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return per-frame squared Procrustes residuals and total Procrustes similarity."""
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    nx = float(np.linalg.norm(Xc, "fro"))
    ny = float(np.linalg.norm(Yc, "fro"))
    if nx <= 0.0 or ny <= 0.0:
        return np.zeros(Xc.shape[0], dtype=np.float64), 0.0
    Xn = Xc / nx
    Yn = Yc / ny
    d_max = max(Xn.shape[1], Yn.shape[1])
    if Xn.shape[1] < d_max:
        Xn = np.pad(Xn, ((0, 0), (0, d_max - Xn.shape[1])))
    if Yn.shape[1] < d_max:
        Yn = np.pad(Yn, ((0, 0), (0, d_max - Yn.shape[1])))
    u, s, vt = _scipy_svd(Xn.T @ Yn, full_matrices=False, lapack_driver="gesdd")
    Q = u @ vt
    diff = Xn @ Q - Yn
    res_per_frame = np.sum(diff * diff, axis=1)
    return res_per_frame, float(np.clip(np.sum(s), 0.0, 1.0))


def _cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    Z = np.asarray(X, dtype=np.float64)
    Z = Z - Z.mean(axis=0, keepdims=True)
    sd = Z.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = Z / sd
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Zn = Z / norms
    S = Zn @ Zn.T
    np.fill_diagonal(S, -np.inf)
    return S


def top_k_indices(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(indices, similarities)`` of top-``k`` cosine neighbours per frame."""
    S = _cosine_sim_matrix(X)
    n = S.shape[0]
    k_eff = min(int(k), n - 1)
    part = np.argpartition(-S, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(n)[:, None]
    vals = S[rows, part]
    order = np.argsort(-vals, axis=1)
    idx = part[rows, order]
    sim = vals[rows, order]
    return idx, sim


def mutual_knn_sparse(
    idx_x: np.ndarray, idx_y: np.ndarray
) -> tuple[float, np.ndarray]:
    """Compute mean and per-frame mutual k-NN overlap from top-``k`` index arrays."""
    n, k = idx_x.shape
    per_frame = np.empty(n, dtype=np.float64)
    for i in range(n):
        per_frame[i] = (
            len(set(idx_x[i].tolist()).intersection(idx_y[i].tolist()))
            / float(k)
        )
    return float(per_frame.mean()), per_frame


def cknna_sparse(
    idx_x: np.ndarray,
    sim_x: np.ndarray,
    idx_y: np.ndarray,
    sim_y: np.ndarray,
) -> float:
    """Compute local CKNNA from top-``k`` indices and cosine similarities."""
    n, k = idx_x.shape
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        map_x = {int(j): float(s) for j, s in zip(idx_x[i], sim_x[i])}
        map_y = {int(j): float(s) for j, s in zip(idx_y[i], sim_y[i])}
        common = sorted(set(map_x).intersection(map_y))
        if len(common) < 2:
            scores[i] = len(common) / float(k)
            continue
        vx = np.array([map_x[j] for j in common], dtype=np.float64)
        vy = np.array([map_y[j] for j in common], dtype=np.float64)
        vx -= vx.mean()
        vy -= vy.mean()
        denom = float(np.linalg.norm(vx) * np.linalg.norm(vy))
        corr = float(np.clip(vx @ vy / denom, 0.0, 1.0)) if denom > 1e-12 else 1.0
        scores[i] = (len(common) / float(k)) * corr
    return float(scores.mean())


def cknna_score(
    features_a: np.ndarray,
    features_b: np.ndarray,
    k: int,
    normalize: bool = True,
) -> float:
    """Compute exact CKNNA (Huh et al. / AlignmentMetrics.cknna, unbiased)."""
    k_val = int(k)
    if k_val < 2:
        raise ValueError("CKNNA requires k >= 2")
    fa = np.asarray(features_a, dtype=np.float64)
    fb = np.asarray(features_b, dtype=np.float64)
    if normalize:
        fa = fa / (np.linalg.norm(fa, axis=1, keepdims=True) + 1e-12)
        fb = fb / (np.linalg.norm(fb, axis=1, keepdims=True) + 1e-12)
    n = len(fa)
    with np.errstate(all="ignore"):
        gram_a = fa @ fa.T
        gram_b = fb @ fb.T
    gram_a_hat = gram_a.copy()
    gram_b_hat = gram_b.copy()
    np.fill_diagonal(gram_a_hat, -np.inf)
    np.fill_diagonal(gram_b_hat, -np.inf)
    idx_a = np.argsort(-(np.round(gram_a_hat * 1e12) / 1e12), axis=1, kind="stable")[:, :k_val]
    idx_b = np.argsort(-(np.round(gram_b_hat * 1e12) / 1e12), axis=1, kind="stable")[:, :k_val]
    rows = np.arange(n)[:, None]
    mask_a = np.zeros((n, n), dtype=np.float64)
    mask_b = np.zeros((n, n), dtype=np.float64)
    mask_a[rows, idx_a] = 1.0
    mask_b[rows, idx_b] = 1.0
    mask_ab = mask_a * mask_b
    def _hsic_general(mat_k: np.ndarray, mat_l: np.ndarray) -> float:
        if n < 4:
            return 0.0
        kt = mat_k.copy()
        lt = mat_l.copy()
        np.fill_diagonal(kt, 0.0)
        np.fill_diagonal(lt, 0.0)
        term1 = float(np.sum(kt * lt.T))
        sum_k = kt.sum(axis=1)
        sum_l = lt.sum(axis=0)
        term2 = (float(sum_k.sum()) * float(sum_l.sum())) / ((n - 1.0) * (n - 2.0))
        term3 = 2.0 * float(sum_k @ sum_l) / (n - 2.0)
        return (term1 + term2 - term3) / (n * (n - 3.0))

    sim_kl = _hsic_general(mask_ab * gram_a, mask_ab * gram_b)
    sim_kk = _hsic_general(mask_a * gram_a, mask_a * gram_a)
    sim_ll = _hsic_general(mask_b * gram_b, mask_b * gram_b)
    return float(sim_kl / (np.sqrt(max(sim_kk * sim_ll, 0.0)) + 1e-6))


def two_step_calibrate(
    s_trained: float,
    s_rand: float,
    ceiling: float,
) -> dict[str, float]:
    """Compute 2-step calibration: random-floor subtraction then ceiling division."""
    excess = float(s_trained) - float(s_rand)
    denom_floor = 1.0 - float(s_rand)
    floor_sub = excess / denom_floor if abs(denom_floor) > 1e-12 else 0.0
    ceil_gap = float(ceiling) - float(s_rand)
    fully_cal = excess / ceil_gap if abs(ceil_gap) > 1e-12 else 0.0
    return {
        "raw": float(s_trained),
        "random_floor": float(s_rand),
        "excess_over_random": excess,
        "floor_subtracted": floor_sub,
        "ceiling": float(ceiling),
        "ceiling_minus_random": ceil_gap,
        "fully_calibrated": fully_cal,
    }
