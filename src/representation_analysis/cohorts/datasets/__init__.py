#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Audited cohort dataset implementations."""

from __future__ import annotations

from ..base import datasets
from .african import African
from .fetal_planes import POOLED_OPERATOR, FetalPlanes
from .hc18 import HC18
from .ucl import UCL

COHORTS = datasets.entries()

__all__ = [
    "African",
    "COHORTS",
    "FetalPlanes",
    "HC18",
    "POOLED_OPERATOR",
    "UCL",
    "african",
    "fetal_planes",
    "hc18",
    "ucl",
]
