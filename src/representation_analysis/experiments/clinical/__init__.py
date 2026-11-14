# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Clinical correctness, graded agreement, and error consistency experiments."""

from __future__ import annotations

from .error_consistency import (
    ClassificationErrorConsistencyAnalyzer,
    SegmentationErrorConsistencyAnalyzer,
)
from .graded_agreement import (
    GradedAgreementAnalyzer,
    NeighbourhoodGridAnalyzer,
    SegmentationThresholdSweepAnalyzer,
)
from .matched_segmentation import MatchedCellSegmentationAnalyzer
from .oof_predictions import OutOfFoldPredictionExporter

__all__ = [
    "ClassificationErrorConsistencyAnalyzer",
    "GradedAgreementAnalyzer",
    "MatchedCellSegmentationAnalyzer",
    "NeighbourhoodGridAnalyzer",
    "OutOfFoldPredictionExporter",
    "SegmentationErrorConsistencyAnalyzer",
    "SegmentationThresholdSweepAnalyzer",
]
