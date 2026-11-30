#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Cohort label readers, dispatches, and subplane structures."""

from __future__ import annotations

from . import dispatch, fp_labels, subplanes
from .dispatch import (
    CohortLabels,
    FetalPlanesLabels,
    FramesLabels,
    LabelSource,
    label_sources,
    source_for,
)
from .fp_labels import LABEL_FILE, add_labels_argument, load_fp_labels
from .subplanes import CATCH_ALL, SUBPLANES, BrainSubplanes, SubplaneCells

__all__ = [
    "BrainSubplanes",
    "CATCH_ALL",
    "CohortLabels",
    "FetalPlanesLabels",
    "FramesLabels",
    "LABEL_FILE",
    "LabelSource",
    "SUBPLANES",
    "SubplaneCells",
    "add_labels_argument",
    "dispatch",
    "fp_labels",
    "label_sources",
    "load_fp_labels",
    "source_for",
    "subplanes",
]
