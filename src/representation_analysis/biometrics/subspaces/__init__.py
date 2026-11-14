# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Subspace decomposition, GCCA consensus, diagnostics, and stability analysis."""

from __future__ import annotations

from .diagnostics import (
    FULL_SPECTRAL_M,
    KNN_K,
    SC_M,
    SHARED_SPECTRAL_M,
    ComplementSubspaceChecker,
    LinearProbeSubspaceDiagnostics,
    SpectrumControlAnalyzer,
)
from .sensitivity import FeatureSpaceSensitivityAnalyzer
from .shared_direction_transfer import (
    HeadBiometryTableBuilder,
    SharedDirectionPanel,
    SharedDirectionTransferAnalyzer,
    StandardisedSpace150,
)
from .stability import SharedSubspaceStabilityAnalyzer, derive_shared_rank
from .subspace import (
    CrossCohortPooledSubspaceAnalyzer,
    MultisetCanonicalCorrelationAnalysis,
    SubspaceContentProbeAnalyzer,
    SubspaceVarianceAnalyzer,
)

__all__ = [
    "ComplementSubspaceChecker",
    "CrossCohortPooledSubspaceAnalyzer",
    "FULL_SPECTRAL_M",
    "FeatureSpaceSensitivityAnalyzer",
    "HeadBiometryTableBuilder",
    "KNN_K",
    "LinearProbeSubspaceDiagnostics",
    "MultisetCanonicalCorrelationAnalysis",
    "SC_M",
    "SHARED_SPECTRAL_M",
    "SharedDirectionPanel",
    "SharedDirectionTransferAnalyzer",
    "SharedSubspaceStabilityAnalyzer",
    "SpectrumControlAnalyzer",
    "StandardisedSpace150",
    "SubspaceContentProbeAnalyzer",
    "SubspaceVarianceAnalyzer",
    "derive_shared_rank",
]
