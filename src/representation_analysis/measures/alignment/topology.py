# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representation Topology Divergence (RTD) via cross-barcode Vietoris-Rips persistence.

Provides light-import functions for computing RTD between encoder representations
using the auxiliary double-sized distance matrix construction (Barannikov et al., 2022)
with ``ripser`` (or ``ripserplusplus`` when available) loaded lazily at call time.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...config.pairs import (
    ALL_PAIRS,
    WITHOUT_LINEAGE,
    partition,
    spearman_with_permutation,
)


def _compute_dgm_h1(
    dr_double: np.ndarray, card: int = 50
) -> tuple[np.ndarray, str]:
    """Compute H1 persistence intervals of auxiliary distance matrix dr_double."""
    try:
        import ripserplusplus as rpp_py

        r_dict = rpp_py.run("--format distance --dim 1", dr_double)
        dgm = (
            np.asarray(r_dict[1])
            if 1 in r_dict and len(r_dict[1])
            else np.zeros((0, 2))
        )
        backend = "ripserplusplus_gpu"
    except Exception:
        from ripser import ripser

        dgms = ripser(
            np.asarray(dr_double, dtype=np.float64),
            maxdim=1,
            distance_matrix=True,
        )["dgms"]
        dgm = (
            np.asarray(dgms[1])
            if len(dgms) > 1 and len(dgms[1])
            else np.zeros((0, 2))
        )
        backend = "ripser_cpu"

    if dgm.size == 0:
        return np.zeros((card, 2), dtype=np.float64), backend
    dgm = np.asarray(dgm, dtype=np.float64).reshape(-1, 2)
    pers = dgm[:, 1] - dgm[:, 0]
    order = np.argsort(pers)[::-1][:card]
    out = np.zeros((card, 2), dtype=np.float64)
    out[: order.size] = dgm[order]
    return out, backend


def pairwise_normalized_distances(
    X: np.ndarray,
    dist: str = "euclidean",
    norm: str = "quantile",
    q: float = 0.9,
) -> np.ndarray:
    """Compute normalized pairwise distances for cloud ``X``."""
    arr = np.asarray(X, dtype=np.float64)
    if dist == "euclidean":
        sq = np.sum(arr * arr, axis=1, keepdims=True)
        d2 = np.maximum(sq + sq.T - 2.0 * (arr @ arr.T), 0.0)
        R = np.sqrt(d2)
        np.fill_diagonal(R, 0.0)
    elif dist == "cosine":
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        xn = arr / norms
        R = np.maximum(1.0 - (xn @ xn.T), 0.0)
        np.fill_diagonal(R, 0.0)
    else:
        raise ValueError(f"Unsupported distance metric: {dist!r}")

    if norm == "max":
        scale = float(R.max())
    elif norm == "quantile":
        scale = float(np.quantile(R, q))
    elif norm == "median":
        scale = float(np.median(R))
    elif norm == "none":
        scale = 1.0
    else:
        raise ValueError(f"Unsupported normalization: {norm!r}")

    return R / scale if scale > 1e-12 else R


def build_auxiliary_matrix(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Construct ``2n x 2n`` cross-barcode distance matrix from ``r1`` and ``r2``."""
    n = r1.shape[0]
    r_min = np.minimum(r1, r2)
    up = np.concatenate((r1, r_min), axis=1)
    down = np.concatenate((r_min, np.zeros((n, n), dtype=np.float64)), axis=1)
    dr = np.concatenate((up, down), axis=0)
    return np.maximum(dr, dr.T)


def rtd1(
    cl1: np.ndarray,
    cl2: np.ndarray,
    *,
    dist: str = "euclidean",
    norm: str = "quantile",
    q: float = 0.9,
    card: int = 50,
    n_threads: int = 50,
    seed: int = 0,
) -> float:
    """Compute one-sided ``RTD_1(cl1, cl2)`` averaged over ``n_threads`` subsamples."""
    arr1 = np.asarray(cl1, dtype=np.float64)
    arr2 = np.asarray(cl2, dtype=np.float64)
    n = arr1.shape[0]
    c_eff = min(int(card), n)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(int(n_threads)):
        pts = rng.choice(n, size=c_eff, replace=False)
        r1 = pairwise_normalized_distances(arr1[pts], dist=dist, norm=norm, q=q)
        r2 = pairwise_normalized_distances(arr2[pts], dist=dist, norm=norm, q=q)
        dr = build_auxiliary_matrix(r1, r2)
        dgm, _ = _compute_dgm_h1(dr, card=c_eff)
        vals.append(float(np.sum(dgm[:, 1] - dgm[:, 0])))
    return float(np.mean(vals)) if vals else 0.0


def rtd(
    cl1: np.ndarray,
    cl2: np.ndarray,
    *,
    dist: str = "euclidean",
    norm: str = "quantile",
    q: float = 0.9,
    card: int = 50,
    n_threads: int = 50,
    seed: int = 0,
) -> float:
    """Symmetric Representation Topology Divergence ``0.5 * (RTD_1 + RTD_1)``."""
    d12 = rtd1(
        cl1, cl2, dist=dist, norm=norm, q=q, card=card, n_threads=n_threads, seed=seed
    )
    d21 = rtd1(
        cl2,
        cl1,
        dist=dist,
        norm=norm,
        q=q,
        card=card,
        n_threads=n_threads,
        seed=seed + 10000,
    )
    return 0.5 * (d12 + d21)


def summarize_rtd_pairs(
    rtd_by_pair: dict[str, float],
    e3_pairs: dict[str, dict[str, Any]] | None = None,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarize 120 pair RTD values and compute rank correlations with E3."""
    out: dict[str, Any] = {
        "partition": partition(rtd_by_pair),
    }
    if e3_pairs is not None:
        concordance: dict[str, Any] = {}
        for mname in (
            "debiased_cka",
            "procrustes",
            "mutual_knn_k1pct",
            "cknna_k1pct",
        ):
            m_vals = {
                pk: float(pv[mname]["raw"])
                for pk, pv in e3_pairs.items()
                if mname in pv and "raw" in pv[mname]
            }
            if len(m_vals) == 120:
                concordance[mname] = {
                    "all_120": spearman_with_permutation(
                        rtd_by_pair, m_vals, ALL_PAIRS, seed=seed
                    ),
                    "without_lineage_117": spearman_with_permutation(
                        rtd_by_pair, m_vals, WITHOUT_LINEAGE, seed=seed
                    ),
                }
        out["concordance_vs_e3_raw"] = concordance
    return out
