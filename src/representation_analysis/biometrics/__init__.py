#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Geometric manifold analysis across cohorts and models."""

from __future__ import annotations

from . import geometry
from .geometry import (
    CohortManifoldResult,
    CohortSpec,
    CrossCohortGeometry,
    ManifoldLabelPlacer,
    ManifoldPlotter,
    ManifoldStressDiagnostics,
    ModelManifoldAnalyzer,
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
    "geometry",
]
