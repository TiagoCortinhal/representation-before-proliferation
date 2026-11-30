#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Cohort frames and labels sources."""

from .frames import FrameSource
from .labels import CONDITIONS, CohortLabels

__all__ = [
    "CONDITIONS",
    "CohortLabels",
    "FrameSource",
]
