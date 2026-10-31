# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Linear concept erasure with LEACE (Belrose et al. 2023), plus a random-subspace control.

``random_eraser`` removes as many label-free directions as LEACE removes, as a matched baseline.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Eraser = Callable[[np.ndarray], np.ndarray]
"""An erasure applied to a feature matrix."""


def leace_fit(rows: np.ndarray, group: np.ndarray, eps: float = 1e-6) -> tuple[Eraser, int]:
    """Fit LEACE on ``group``; return the eraser and the rank of the subspace it removes."""
    classes = np.unique(group)
    indicator = np.eye(len(classes))[np.searchsorted(classes, group)]
    mean = rows.mean(axis=0)
    centred = rows - mean
    labels = indicator - indicator.mean(axis=0)
    width = centred.shape[1]

    covariance = centred.T @ centred / len(centred) + eps * np.eye(width)
    cross = centred.T @ labels / len(centred)
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, eps)
    whiten = vectors @ np.diag(values**-0.5) @ vectors.T
    unwhiten = vectors @ np.diag(values**0.5) @ vectors.T

    mapped = whiten @ cross
    rank = int(np.linalg.matrix_rank(mapped, tol=1e-8))
    projector = (
        np.eye(width) - unwhiten @ (mapped @ np.linalg.pinv(mapped.T @ mapped) @ mapped.T) @ whiten
    )
    return (lambda matrix: (matrix - mean) @ projector.T + mean), rank


def random_eraser(width: int, rank: int, seed: int) -> Eraser:
    """Project out ``rank`` random orthonormal directions."""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(width, rank)))[0]
    projector = np.eye(width) - basis @ basis.T
    return lambda matrix: matrix @ projector.T
