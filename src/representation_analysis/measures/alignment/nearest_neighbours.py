#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Mutual k-nearest neighbour agreement metrics."""

from __future__ import annotations

import numpy as np


def canonical_k(n: int, fraction: float = 0.00406) -> int:
    """Compute neighbourhood size k from the proportional rule."""
    return max(int(round(float(fraction) * n)), 1)


def mutual_knn_score(
    features_a: np.ndarray,
    features_b: np.ndarray,
    k: int | None = None,
    normalize: bool = True,
) -> float:
    """Compute mutual k-NN overlap between two feature matrices."""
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
    """Compute mutual k-NN overlap excluding same-patient neighbours."""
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
