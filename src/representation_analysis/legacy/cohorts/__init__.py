# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The cohorts the audit spans, behind one interface.

They agree on almost nothing. FETAL PLANES has the device and the operator; UCL has landmarks and
a per-image scale; the African set has five countries and no device at all. What each one carries
is declared rather than assumed, so an experiment that needs a column a cohort lacks fails on it
instead of comparing against a constant.
"""

from .african import African
from .base import PLANES, Cohort, Frames
from .brain_subplanes import CATCH_ALL, SUBPLANES, BrainSubplanes, SubplaneCells
from .fetal_planes import POOLED_OPERATOR, FetalPlanes
from .ucl import UCL

COHORTS = {cohort.name: cohort for cohort in (FetalPlanes, UCL, African)}
"""Every cohort by its released name, so a runner can take one as an argument."""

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
