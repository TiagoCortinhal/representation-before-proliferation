# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Orchestrator suite for comprehensive biometric representation analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..clinical import (
    CapabilityAgreementAnalyzer,
    CorrectnessConditioningAnalyzer,
    ErrorCovarianceAnalyzer,
)
from ..geometry import (
    GranularityLadderAnalyzer,
    LocalLinearStitchingAnalyzer,
    ModelManifoldAnalyzer,
    PixelReferenceDecompositionAnalyzer,
)
from ..subspaces import (
    CrossCohortPooledSubspaceAnalyzer,
    FeatureSpaceSensitivityAnalyzer,
    SubspaceContentProbeAnalyzer,
    SubspaceVarianceAnalyzer,
)


class BiometricAnalysisSuite:
    """Orchestrator for running modular biometric representation analyses."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_natural",
        *,
        space_dir: str | Path | None = None,
        oof_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.space_dir = space_dir
        self.oof_dir = oof_dir

    def run_granularity_analysis(self) -> dict[str, Any]:
        """Execute the granularity hierarchy analysis."""
        return GranularityLadderAnalyzer(
            self.cohort_label, space_dir=self.space_dir
        ).analyze()

    def run_correctness_conditioning(self) -> dict[str, Any]:
        """Execute the correctness conditioning agreement analysis."""
        return CorrectnessConditioningAnalyzer(
            self.cohort_label, space_dir=self.space_dir, oof_dir=self.oof_dir
        ).analyze()

    def run_capability_alignment(
        self,
        pairwise_record: dict[str, Any],
        probe_record: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute capability vs partner agreement correlation analysis."""
        return CapabilityAgreementAnalyzer(
            pairwise_record,
            probe_record,
            cohort_label=self.cohort_label,
            space_dir=self.space_dir,
        ).analyze()

    def run_error_covariance(self) -> dict[str, Any]:
        """Execute error overlap and wrong-class correlation analysis."""
        return ErrorCovarianceAnalyzer(
            self.cohort_label, oof_dir=self.oof_dir
        ).analyze()

    def run_model_manifold(
        self,
        pairwise_record: dict[str, Any],
        *,
        measure: str = "procrustes",
    ) -> dict[str, Any]:
        """Execute metric & rank-monotonic manifold layout and analysis."""
        return ModelManifoldAnalyzer(
            pairwise_record, measure=measure
        ).analyze()

    def run_subspace_variance(self, *, k_axes: int = 5) -> dict[str, Any]:
        """Execute shared subspace variance decomposition."""
        return SubspaceVarianceAnalyzer(
            self.cohort_label, k_axes=k_axes, space_dir=self.space_dir
        ).analyze()

    def run_subspace_content_probing(self) -> dict[str, Any]:
        """Execute cumulative shared subspace content probing."""
        return SubspaceContentProbeAnalyzer(
            self.cohort_label, space_dir=self.space_dir
        ).analyze()

    def run_cross_cohort_subspace(self) -> dict[str, Any]:
        """Execute pooled cross-cohort shared subspace analysis."""
        return CrossCohortPooledSubspaceAnalyzer(
            space_dir=self.space_dir
        ).analyze()

    def run_local_stitching(self) -> dict[str, Any]:
        """Execute global vs local linear stitching analysis."""
        return LocalLinearStitchingAnalyzer(
            cohort_label=self.cohort_label, space_dir=self.space_dir
        ).analyze()

    def run_space_sensitivity(self) -> dict[str, Any]:
        """Execute primary vs full-rank vs PCA-50 space sensitivity."""
        return FeatureSpaceSensitivityAnalyzer(
            cohort_label=self.cohort_label, space_dir=self.space_dir
        ).analyze()

    def run_pixel_reference_decomposition(
        self,
        pixel_reference_record: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute pixel reference low-level image statistics decomposition."""
        return PixelReferenceDecompositionAnalyzer(
            pixel_reference_record,
            cohort_label=self.cohort_label,
            space_dir=self.space_dir,
        ).analyze()
