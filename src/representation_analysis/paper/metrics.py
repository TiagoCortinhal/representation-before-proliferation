#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representational similarity metrics and permutation calibration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from representation_analysis.measures.alignment import (
    cknna_score,
    debiased_cka_features,
    deconfound_kernel,
    mutual_knn_score,
    procrustes_similarity,
)
from representation_analysis.measures.alignment.calibration import (
    centred_gram,
    cka_from_grams,
)


class SimilarityMetric(ABC):
    """Abstract base class for rotation-invariant representation similarity metrics."""

    name: str

    @abstractmethod
    def compute(self, x: np.ndarray, y: np.ndarray, **context: Any) -> float:
        """Compute raw similarity between two (N x D) representation matrices."""


class ProcrustesMetric(SimilarityMetric):
    """Orthogonal Procrustes similarity after Frobenius normalisation."""

    name = "procrustes"

    def compute(self, x: np.ndarray, y: np.ndarray, **context: Any) -> float:
        del context
        return float(procrustes_similarity(x, y))


class DebiasedCKAMetric(SimilarityMetric):
    """Debiased linear CKA using the unbiased HSIC estimator."""

    name = "debiased_cka"

    def compute(self, x: np.ndarray, y: np.ndarray, **context: Any) -> float:
        del context
        return float(debiased_cka_features(x, y))


class DeconfoundedCKAMetric(SimilarityMetric):
    """Deconfounded linear CKA (Cui et al., 2022) removing linear input similarity."""

    name = "deconfounded_cka"

    def compute(self, x: np.ndarray, y: np.ndarray, **context: Any) -> float:
        inp = context.get("input_features")
        if inp is None:
            raise ValueError("DeconfoundedCKAMetric requires 'input_features' in context.")
        gram_inp = context.get("input_gram")
        if gram_inp is None:
            gram_inp = centred_gram(inp)
        kx = deconfound_kernel(centred_gram(x), gram_inp)
        ky = deconfound_kernel(centred_gram(y), gram_inp)
        return float(cka_from_grams(kx, ky))


class MutualKNNMetric(SimilarityMetric):
    """Fraction of shared k nearest neighbours."""

    name = "mutual_knn"

    def compute(self, x: np.ndarray, y: np.ndarray, **context: Any) -> float:
        k = int(context["k_mutual_knn"])
        return float(mutual_knn_score(x, y, k=k))


class CKNNAMetric(SimilarityMetric):
    """CKA restricted to the k nearest neighbours."""

    name = "cknna"

    def compute(self, x: np.ndarray, y: np.ndarray, **context: Any) -> float:
        k = int(context["k_cknna"])
        return float(cknna_score(x, y, k=k))


class MetricRegistry:
    """Mutable registry of similarity metrics, extensible with custom SimilarityMetric subclasses."""

    def __init__(self, metrics: tuple[SimilarityMetric, ...] = ()) -> None:
        self._metrics: dict[str, SimilarityMetric] = {m.name: m for m in metrics}

    def register(self, metric: SimilarityMetric, *, overwrite: bool = False) -> None:
        """Register a similarity metric by its `.name` attribute."""
        if metric.name in self._metrics and not overwrite:
            raise ValueError(f"Metric {metric.name!r} is already registered.")
        self._metrics[metric.name] = metric

    def get(self, name: str) -> SimilarityMetric:
        """Return a registered SimilarityMetric by name."""
        return self._metrics[name]

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered metric names in insertion order."""
        return tuple(self._metrics.keys())


class PermutationCalibrator:
    """Gröger et al. (2026) permutation calibration against shuffled image order."""

    def __init__(self, draws: int = 200, alpha: float = 0.05, seed: int = 0) -> None:
        self.draws = int(draws)
        self.alpha = float(alpha)
        self.seed = int(seed)

    def calibrate(self, observed: float, nulls: np.ndarray) -> tuple[float, float]:
        """Return `(calibrated_score, tau)` from observed and null scores."""
        pool = np.concatenate([[float(observed)], np.asarray(nulls, dtype=np.float64)])
        tau = float(np.quantile(pool, 1.0 - self.alpha))
        if tau >= 1.0 - 1e-12:
            return 0.0, tau
        return float(max((float(observed) - tau) / (1.0 - tau), 0.0)), tau

    def score_pair(
        self,
        metric: SimilarityMetric,
        x: np.ndarray,
        y: np.ndarray,
        permutations: list[np.ndarray] | None = None,
        **context: Any,
    ) -> dict[str, float]:
        """Compute raw, threshold `tau`, and calibrated score for `(x, y)`."""
        n = x.shape[0]
        if permutations is None:
            rng = np.random.default_rng(self.seed)
            permutations = [rng.permutation(n) for _ in range(self.draws)]
        obs = metric.compute(x, y, **context)
        nulls = np.array(
            [metric.compute(x, y[p], **context) for p in permutations],
            dtype=np.float64,
        )
        cal, tau = self.calibrate(obs, nulls)
        return {"raw": float(obs), "tau": float(tau), "calibrated": float(cal)}


def default_metric_registry(*, include_deconfounded: bool = False) -> MetricRegistry:
    """Return a MetricRegistry populated with the paper's similarity metrics."""
    base: list[SimilarityMetric] = [
        ProcrustesMetric(),
        DebiasedCKAMetric(),
        MutualKNNMetric(),
        CKNNAMetric(),
    ]
    if include_deconfounded:
        base.insert(2, DeconfoundedCKAMetric())
    return MetricRegistry(tuple(base))
