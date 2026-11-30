#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Extensible classes for the 18-model fetal ultrasound representation paper."""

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
    COHORTS_18,
    PANEL_18,
    CohortSpec,
    ModelRegistry,
    ModelSpec,
    default_model_registry,
)
from .placement import ModelPlacer
from .tables import PaperResultsLoader

__all__ = [
    "CKNNAMetric",
    "COHORTS_18",
    "CohortSpec",
    "DebiasedCKAMetric",
    "DeconfoundedCKAMetric",
    "MetricRegistry",
    "ModelPlacer",
    "ModelRegistry",
    "ModelSpec",
    "MutualKNNMetric",
    "PANEL_18",
    "PaperResultsLoader",
    "PermutationCalibrator",
    "ProcrustesMetric",
    "SimilarityMetric",
    "default_metric_registry",
    "default_model_registry",
]
