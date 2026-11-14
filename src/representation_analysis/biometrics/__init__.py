# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Biometric representation analysis: geometry, alignment, and subspaces."""

from __future__ import annotations

from . import clinical, geometry, orchestration, subspaces
from .clinical import (
    CapabilityAgreementAnalyzer,
    CorrectnessConditioningAnalyzer,
    ErrorCovarianceAnalyzer,
)
from .geometry import (
    CentroidComputer,
    GranularityLadderAnalyzer,
    LocalLinearStitchingAnalyzer,
    ManifoldStressDiagnostics,
    ModelManifoldAnalyzer,
    PixelReferenceDecompositionAnalyzer,
)
from .orchestration import BiometricAnalysisSuite
from .subspaces import (
    ComplementSubspaceChecker,
    CrossCohortPooledSubspaceAnalyzer,
    FeatureSpaceSensitivityAnalyzer,
    LinearProbeSubspaceDiagnostics,
    MultisetCanonicalCorrelationAnalysis,
    SharedSubspaceStabilityAnalyzer,
    SpectrumControlAnalyzer,
    SubspaceContentProbeAnalyzer,
    SubspaceVarianceAnalyzer,
)

__all__ = [
    # Subpackages
    "clinical",
    "geometry",
    "orchestration",
    "subspaces",
    # Public analyzers and classes
    "BiometricAnalysisSuite",
    "CapabilityAgreementAnalyzer",
    "CentroidComputer",
    "ComplementSubspaceChecker",
    "CorrectnessConditioningAnalyzer",
    "CrossCohortPooledSubspaceAnalyzer",
    "ErrorCovarianceAnalyzer",
    "FeatureSpaceSensitivityAnalyzer",
    "GranularityLadderAnalyzer",
    "LinearProbeSubspaceDiagnostics",
    "LocalLinearStitchingAnalyzer",
    "ManifoldStressDiagnostics",
    "ModelManifoldAnalyzer",
    "MultisetCanonicalCorrelationAnalysis",
    "PixelReferenceDecompositionAnalyzer",
    "SharedSubspaceStabilityAnalyzer",
    "SpectrumControlAnalyzer",
    "SubspaceContentProbeAnalyzer",
    "SubspaceVarianceAnalyzer",
]
