# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""RSA between models over scanner-by-plane category centroids, and its split-half ceiling.

Each category is one plane acquired with one scanner. Categories with fewer than ``MIN_CELL``
images are dropped, which leaves 17 of the 18 and 136 centroid distances.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource

SEED = 0
MIN_CELL = 40
CEILING_SPLITS = 20


@dataclass(frozen=True)
class Cells:
    """Kept scanner-plane categories."""

    names: tuple[str, ...]
    code: np.ndarray
    keep: np.ndarray
    counts: tuple[int, ...]
    dropped: tuple[tuple[str, int], ...]


def build_cells(
    machine: np.ndarray,
    plane: np.ndarray,
    machine_names: list[str],
    plane_names: list[str],
    min_cell: int = MIN_CELL,
) -> Cells:
    """Keep the categories with at least ``min_cell`` images."""
    code = machine.astype(np.int64) * 10 + plane.astype(np.int64)
    present, counts = np.unique(code, return_counts=True)
    kept = present[counts >= min_cell]
    dropped = tuple(
        (f"{machine_names[v // 10]}|{plane_names[v % 10]}", int(c))
        for v, c in zip(present, counts)
        if c < min_cell
    )
    return Cells(
        names=tuple(f"{machine_names[v // 10]}|{plane_names[v % 10]}" for v in kept),
        code=code,
        keep=np.isin(code, kept),
        counts=tuple(int(c) for v, c in zip(present, counts) if c >= min_cell),
        dropped=dropped,
    )


def centroid_distances(features: np.ndarray, code: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Upper triangle of the centroid distance matrix."""
    points = np.stack([features[code == value].mean(axis=0) for value in order])
    difference = points[:, None, :] - points[None, :, :]
    distances = np.linalg.norm(difference, axis=2)
    rows, columns = np.triu_indices(len(points), k=1)
    return distances[rows, columns]


def ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged."""
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), dtype=np.float64)
    out[order] = np.arange(len(values), dtype=np.float64)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        for position, count in enumerate(counts):
            if count > 1:
                where = inverse == position
                out[where] = out[where].mean()
    return out


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    a = first - first.mean()
    b = second - second.mean()
    denominator = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / denominator) if denominator > 0 else float("nan")


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 3:
        return float("nan")
    return _pearson(ranks(first), ranks(second))


def _half_codes(
    code: np.ndarray, patient: np.ndarray, order: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Split the patients of each category into two halves, independently per category."""
    left = np.zeros(len(code), dtype=bool)
    right = np.zeros(len(code), dtype=bool)
    for value in order:
        inside = code == value
        people = np.unique(patient[inside])
        shuffled = rng.permutation(people)
        first = set(shuffled[: max(1, len(shuffled) // 2)].tolist())
        chosen = inside & np.isin(patient, list(first))
        left |= chosen
        right |= inside & ~chosen
    return left, right


def split_half_ceiling(
    features: np.ndarray,
    code: np.ndarray,
    patient: np.ndarray,
    order: np.ndarray,
    splits: int = CEILING_SPLITS,
    seed: int = SEED,
) -> float:
    """Spearman between one model's distances on two random halves of the patients."""
    rng = np.random.default_rng(seed)
    collected = []
    for _ in range(splits):
        left, right = _half_codes(code, patient, order, rng)
        if not left.any() or not right.any():
            continue
        first = centroid_distances(features[left], code[left], order)
        second = centroid_distances(features[right], code[right], order)
        collected.append(spearman(first, second))
    return float(np.nanmean(collected)) if collected else float("nan")


# ---- Analysis registration ---------------------------------------------------------------------

@analyses.register()
class RSAAnalysis(Analysis):
    """RSA between models over scanner-by-plane category centroids, with split-half ceiling."""
    name = "rsa"
    design = "RSA between models over scanner-by-plane category centroids, with split-half ceiling."
    requires = Requirements(
        columns=("plane", "machine", "patient"),
        min_encoders=2,
        description="pairwise RSA needs plane/machine/patient for category centroids"
    )

    def __init__(self, config: Config | None = None, width: int = 150, min_cell: int = 40) -> None:
        super().__init__(config)
        self.width = width
        self.min_cell = min_cell

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--cache", type=Path,
                            help="Cache directory (default: cohort's text-filled cache)")
        parser.add_argument("--labels", type=Path,
                            help="Labels file path (default: cohort's default)")
        parser.add_argument("--encoders", nargs="*",
                            help="Encoder names (default: paper audit set)")
        parser.add_argument("--width", type=int, default=150,
                            help="PCA width (default: 150)")
        parser.add_argument("--min-cell", type=int, default=40,
                            help="Minimum cell size (default: 40)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        machine = np.asarray(labels.machine).astype(int)
        plane = np.asarray(labels.plane).astype(int)
        patient = np.asarray(labels.patient).astype(str)

        from ...experiments.agreement.stitching import Stitching
        stitching = Stitching(self.config, width=self.width)
        spaces = {
            name: values
            for name, values in stitching.load_spaces_for_features(features, encoders, self.width).items()
        }
        
        cells = build_cells(
            machine, plane,
            [str(n) for n in labels.machine_names],
            [str(n) for n in labels.plane_names],
            self.min_cell
        )
        if len(cells.names) < 2:
            cells = build_cells(
                machine, plane,
                [str(n) for n in labels.machine_names],
                [str(n) for n in labels.plane_names],
                getattr(labels, "min_cell", 1)
            )
        inside = cells.keep
        code = cells.code[inside]
        order = np.unique(code)

        distances = {
            name: centroid_distances(values[inside], code, order)
            for name, values in spaces.items()
        }
        per_model = {
            name: {"ceiling": split_half_ceiling(spaces[name][inside], code, patient[inside], order)}
            for name in encoders
        }
        from itertools import combinations
        per_pair = [
            {"a": a, "b": b, "rsa": spearman(distances[a], distances[b])}
            for a, b in combinations(encoders, 2)
        ]
        summary = {
            "rsa": float(np.mean([row["rsa"] for row in per_pair])),
            "ceiling": float(np.nanmean([m["ceiling"] for m in per_model.values()])),
        }

        return {
            "n_frames": labels.n_frames,
            "width": self.width,
            "min_cell": self.min_cell,
            "categories": list(cells.names),
            "dropped_categories": [list(d) for d in cells.dropped],
            "encoders": encoders,
            "per_model": per_model,
            "per_pair": per_pair,
            "summary": summary,
        }
