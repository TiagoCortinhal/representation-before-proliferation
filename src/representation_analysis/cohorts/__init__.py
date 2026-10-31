# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The audited cohorts behind one interface.

FETAL PLANES has device and operator, UCL has landmarks and a per-image scale, and the African set
has five countries and no device. An experiment that needs a missing column raises.
"""

from .african import African
from .base import PLANES, Cohort, Frames
from .brain_subplanes import CATCH_ALL, SUBPLANES, BrainSubplanes, SubplaneCells
from .fetal_planes import POOLED_OPERATOR, FetalPlanes
from .ucl import UCL

COHORTS = {cohort.name: cohort for cohort in (FetalPlanes, UCL, African)}
"""Cohort classes by released name."""

__all__ = [
    "CATCH_ALL",
    "PLANES",
    "COHORTS",
    "SUBPLANES",
    "African",
    "BrainSubplanes",
    "Cohort",
    "FetalPlanes",
    "Frames",
    "POOLED_OPERATOR",
    "SubplaneCells",
    "UCL",
]
