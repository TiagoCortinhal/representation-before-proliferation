#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Manifold embeddings and cross-cohort model maps."""

from __future__ import annotations

from .manifold import ManifoldStressDiagnostics, ModelManifoldAnalyzer
from .manifold_plots import (
    CohortManifoldResult,
    CohortSpec,
    CrossCohortGeometry,
    ManifoldLabelPlacer,
    ManifoldPlotter,
    generate_manifold_suite,
)

__all__ = [
    "CohortManifoldResult",
    "CohortSpec",
    "CrossCohortGeometry",
    "ManifoldLabelPlacer",
    "ManifoldPlotter",
    "ManifoldStressDiagnostics",
    "ModelManifoldAnalyzer",
    "generate_manifold_suite",
]
