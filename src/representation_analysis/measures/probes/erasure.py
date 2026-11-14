# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Linear concept erasure (LEACE) and rank-matched random controls."""

from __future__ import annotations

import numpy as np

from .folds import Erasure


def leace(
    rows: np.ndarray, concept: np.ndarray, eps: float = 1e-6
) -> tuple[Erasure, int]:
    """LEACE (Belrose et al., NeurIPS 2023): least-squares-optimal linear erasure."""
    classes = np.unique(concept)
    indicator = np.eye(len(classes))[np.searchsorted(classes, concept)]
    mean = rows.mean(axis=0)
    centred = rows - mean
    labels = indicator - indicator.mean(axis=0)
    width = centred.shape[1]

    covariance = centred.T @ centred / len(centred) + eps * np.eye(width)
    cross = centred.T @ labels / len(centred)
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, eps)
    whiten = vectors @ np.diag(values ** -0.5) @ vectors.T
    unwhiten = vectors @ np.diag(values ** 0.5) @ vectors.T

    mapped = whiten @ cross
    rank = int(np.linalg.matrix_rank(mapped, tol=1e-8))
    projector = (
        np.eye(width)
        - unwhiten
        @ (mapped @ np.linalg.pinv(mapped.T @ mapped) @ mapped.T)
        @ whiten
    )
    return (lambda matrix: (matrix - mean) @ projector.T + mean), rank


def random_erasure(width: int, rank: int, seed: int) -> Erasure:
    """Remove matched number of random directions."""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(width, rank)))[0]
    projector = np.eye(width) - basis @ basis.T
    return lambda matrix: matrix @ projector.T
