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

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class ErasureAnalysis(Analysis):
    """Linear concept erasure with LEACE (Belrose et al. 2023), plus a random-subspace control."""
    name = "erasure"
    design = "Linear concept erasure with LEACE (Belrose et al. 2023), plus a random-subspace control."
    requires = Requirements(
        columns=("machine", "operator", "plane"),
        min_encoders=2,
        description="erasure needs machine/operator/plane for concept erasure"
    )

    def __init__(
        self,
        config: Config | None = None,
        target: str = "machine",
    ) -> None:
        super().__init__(config)
        self.target = target

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--target", default="machine",
                            choices=["machine", "operator", "plane"],
                            help="Target concept to erase (default: machine)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        group = np.asarray(getattr(labels, self.target)).astype(int)
        per_encoder = {}
        for name in encoders:
            mat = np.asarray(features[name], dtype=np.float64)
            eraser, rank = leace_fit(mat, group)
            erased = eraser(mat)
            ctrl_eraser = random_eraser(mat.shape[1], rank, seed=0)
            ctrl = ctrl_eraser(mat)
            per_encoder[name] = {
                "rank_removed": int(rank),
                "erased_norm": float(np.linalg.norm(erased)),
                "random_control_norm": float(np.linalg.norm(ctrl)),
            }
        return {
            "target": self.target,
            "n_encoders": len(per_encoder),
            "per_encoder": per_encoder,
        }
