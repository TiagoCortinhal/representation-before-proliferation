#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representation analysis for fetal ultrasound foundation models."""

from __future__ import annotations

from .config import CATCH_ALL, Config
from .inputs import CONDITIONS, CohortLabels, EmbeddingCache, FrameSource
from .measures import PRESCALINGS, ProbeSuite, ReleaseSpace, Resampler, Similarity, Space
from .paper import (
    COHORTS,
    MODEL_NAMES,
    MODELS,
    RANDOM_INIT_MODELS,
    CKNNAMetric,
    CohortSpec,
    DebiasedCKAMetric,
    DeconfoundedCKAMetric,
    MetricRegistry,
    ModelPlacer,
    ModelRegistry,
    ModelSpec,
    MutualKNNMetric,
    PermutationCalibrator,
    ProcrustesMetric,
    ResultsLoader,
    SimilarityMetric,
    default_metric_registry,
    default_model_registry,
)

__version__ = "1.0.0"

__all__ = [
    "CATCH_ALL",
    "CKNNAMetric",
    "COHORTS",
    "CONDITIONS",
    "CohortLabels",
    "CohortSpec",
    "Config",
    "DebiasedCKAMetric",
    "DeconfoundedCKAMetric",
    "EmbeddingCache",
    "FrameSource",
    "MODEL_NAMES",
    "MODELS",
    "MetricRegistry",
    "ModelPlacer",
    "ModelRegistry",
    "ModelSpec",
    "MutualKNNMetric",
    "PRESCALINGS",
    "PermutationCalibrator",
    "ProbeSuite",
    "ProcrustesMetric",
    "RANDOM_INIT_MODELS",
    "ReleaseSpace",
    "Resampler",
    "ResultsLoader",
    "Similarity",
    "SimilarityMetric",
    "Space",
    "__version__",
    "default_metric_registry",
    "default_model_registry",
]
