# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Dense anatomical segmentation probing, transfer, and error consistency."""

from __future__ import annotations

from .analyzer import DEFAULT_BOOT_DRAWS, SegmentationTransferAnalyzer
from .common import (
    DEFAULT_VIEW_SIDE,
    FP_18_POSITIONS,
    PATIENT_FOLD_ASSIGNMENT_PREFIX,
    SegmentationCohortLoader,
    ViewCoordinateMapper,
)
from .masks import BRAIN_PLANES, SegmentationMaskPreparer
from .trainer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_SEEDS,
    GRID_LR,
    GRID_WD,
    SegmentationHeadTrainer,
)

__all__ = [
    "BRAIN_PLANES",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_BOOT_DRAWS",
    "DEFAULT_EPOCHS",
    "DEFAULT_SEEDS",
    "DEFAULT_VIEW_SIDE",
    "FP_18_POSITIONS",
    "GRID_LR",
    "GRID_WD",
    "PATIENT_FOLD_ASSIGNMENT_PREFIX",
    "SegmentationCohortLoader",
    "SegmentationHeadTrainer",
    "SegmentationMaskPreparer",
    "SegmentationTransferAnalyzer",
    "ViewCoordinateMapper",
]
