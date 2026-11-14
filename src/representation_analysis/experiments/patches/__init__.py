# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Patch-level 7x7 spatial alignment, pooling, and agreement."""

from .agreement import K_RULE_FRAC, PatchAgreementAnalyzer
from .alignment import (
    COVERAGE_TOLERANCE,
    DEFAULT_GRID_SIZE,
    PatchGridAligner,
)
from .correctness import PatchCorrectnessAnalyzer
from .overlays import PatchOverlayRenderer

__all__ = [
    "COVERAGE_TOLERANCE",
    "DEFAULT_GRID_SIZE",
    "K_RULE_FRAC",
    "PatchAgreementAnalyzer",
    "PatchCorrectnessAnalyzer",
    "PatchGridAligner",
    "PatchOverlayRenderer",
]
