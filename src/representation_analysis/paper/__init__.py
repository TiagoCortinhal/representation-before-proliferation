#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Extensible study interfaces for models, similarity metrics, placement, and tables."""

from __future__ import annotations

from .metrics import (
    CKNNAMetric,
    DebiasedCKAMetric,
    DeconfoundedCKAMetric,
    MetricRegistry,
    MutualKNNMetric,
    PermutationCalibrator,
    ProcrustesMetric,
    SimilarityMetric,
    default_metric_registry,
)
from .models import (
    COHORTS,
    MODEL_NAMES,
    MODELS,
    RANDOM_INIT_MODELS,
    CohortSpec,
    ModelRegistry,
    ModelSpec,
    default_model_registry,
)
from .placement import ModelPlacer
from .tables import ResultsLoader

__all__ = [
    "CKNNAMetric",
    "COHORTS",
    "CohortSpec",
    "DebiasedCKAMetric",
    "DeconfoundedCKAMetric",
    "MODEL_NAMES",
    "MODELS",
    "MetricRegistry",
    "ModelPlacer",
    "ModelRegistry",
    "ModelSpec",
    "MutualKNNMetric",
    "PermutationCalibrator",
    "ProcrustesMetric",
    "RANDOM_INIT_MODELS",
    "ResultsLoader",
    "SimilarityMetric",
    "default_metric_registry",
    "default_model_registry",
]
