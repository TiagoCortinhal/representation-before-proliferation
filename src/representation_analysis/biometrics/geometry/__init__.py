# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Geometry analysis: manifold structure, stitching, and granularity."""

from __future__ import annotations

from .granularity import CentroidComputer, GranularityLadderAnalyzer
from .manifold import ManifoldStressDiagnostics, ModelManifoldAnalyzer
from .pixel import PixelReferenceDecompositionAnalyzer
from .stitching import LocalLinearStitchingAnalyzer

__all__ = [
    "CentroidComputer",
    "GranularityLadderAnalyzer",
    "LocalLinearStitchingAnalyzer",
    "ManifoldStressDiagnostics",
    "ModelManifoldAnalyzer",
    "PixelReferenceDecompositionAnalyzer",
]
