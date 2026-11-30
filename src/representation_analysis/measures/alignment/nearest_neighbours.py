# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Mutual k-nearest neighbour agreement metrics."""

from __future__ import annotations

import numpy as np


def canonical_k(n: int, fraction: float = 0.00406) -> int:
    """Compute neighbourhood size k from the proportional rule.

    The frozen paper rule defines neighbourhood size as 0.406% of the cohort:
        k = max(round(0.00406 * n), 1)
    For FETAL_PLANES biometric natural set (n = 4,632 frames), k = 19.
    """
    return max(int(round(float(fraction) * n)), 1)


def mutual_knn_score(
    features_a: np.ndarray,
    features_b: np.ndarray,
    k: int | None = None,
    normalize: bool = True,
) -> float:
    """Compute mutual k-NN overlap between two feature matrices.

    Args:
        features_a: First feature matrix (N x D_a).
        features_b: Second feature matrix (N x D_b).
        k: Neighbourhood size. If None, computed from the paper's rule:
            k = max(round(0.00406 * n), 1).
        normalize: If True (default), L2-normalizes each row prior to
            computing cosine similarity (decision A: Tayebi Arasteh / Huh et al.
            preprocessing).

    Deterministic implementation rounding to 12 decimal places with stable argsort.
    """
    n = len(features_a)
    k_val = canonical_k(n) if k is None else int(k)
    fa = np.asarray(features_a, dtype=np.float64)
    fb = np.asarray(features_b, dtype=np.float64)
    if normalize:
        fa = fa / (np.linalg.norm(fa, axis=1, keepdims=True) + 1e-12)
        fb = fb / (np.linalg.norm(fb, axis=1, keepdims=True) + 1e-12)

    with np.errstate(all="ignore"):
        sim_a = fa @ fa.T
        sim_b = fb @ fb.T
        np.fill_diagonal(sim_a, -1e18)
        np.fill_diagonal(sim_b, -1e18)
        idx_a = np.argsort(
            -np.round(sim_a, 12), axis=1, kind="stable"
        )[:, :k_val]
        idx_b = np.argsort(
            -np.round(sim_b, 12), axis=1, kind="stable"
        )[:, :k_val]
    overlap = sum(
        len(set(idx_a[i]).intersection(idx_b[i])) for i in range(n)
    ) / (n * k_val)
    return float(overlap)


def same_patient_excluding_knn_score(
    features_a: np.ndarray,
    features_b: np.ndarray,
    patient_ids: np.ndarray,
    k: int | None = None,
    normalize: bool = True,
) -> tuple[float, float]:
    """Compute mutual k-NN overlap excluding same-patient neighbours.

    Args:
        features_a: First encoder feature matrix (N x D_a).
        features_b: Second encoder feature matrix (N x D_b).
        patient_ids: 1D array of patient identifiers of length N.
        k: Neighbourhood size. If None, computed from the paper's rule:
            k = max(round(0.00406 * n), 1).
        normalize: If True (default), L2-normalizes each row prior to
            computing cosine similarity (decision A: Tayebi Arasteh / Huh et al.
            preprocessing).

    Returns:
        Tuple of (overlap_score, chance_level_under_exclusion).
    """
    n = len(features_a)
    k_val = canonical_k(n) if k is None else int(k)
    same_patient = patient_ids[:, None] == patient_ids[None, :]

    fa = np.asarray(features_a, dtype=np.float64)
    fb = np.asarray(features_b, dtype=np.float64)
    if normalize:
        fa = fa / (np.linalg.norm(fa, axis=1, keepdims=True) + 1e-12)
        fb = fb / (np.linalg.norm(fb, axis=1, keepdims=True) + 1e-12)

    with np.errstate(all="ignore"):
        sim_a = fa @ fa.T
        sim_b = fb @ fb.T
        np.fill_diagonal(sim_a, -1e18)
        np.fill_diagonal(sim_b, -1e18)
        sim_a[same_patient] = -1e18
        sim_b[same_patient] = -1e18

        idx_a = np.argsort(
            -np.round(sim_a, 12), axis=1, kind="stable"
        )[:, :k_val]
        idx_b = np.argsort(
            -np.round(sim_b, 12), axis=1, kind="stable"
        )[:, :k_val]

    overlap = sum(
        len(set(idx_a[i]).intersection(idx_b[i])) for i in range(n)
    ) / (n * k_val)
    eligible = n - 1 - (same_patient.sum(axis=1) - 1)
    chance = float(np.mean(k_val / np.maximum(eligible, 1)))
    return float(overlap), chance


# Backward compatibility alias
same_patient_barred_knn_score = same_patient_excluding_knn_score

__all__ = [
    "canonical_k",
    "mutual_knn_score",
    "same_patient_excluding_knn_score",
    "same_patient_barred_knn_score",
]
