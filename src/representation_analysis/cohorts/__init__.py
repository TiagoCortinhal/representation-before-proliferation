# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The audited cohorts behind one interface.

FETAL PLANES has device and operator, UCL has landmarks and a per-image scale, and the African set
has five countries and no device. An experiment that needs a missing column raises.
"""

from .african import African
from .base import PLANES, Cohort, Frames, datasets
from .brain_subplanes import CATCH_ALL, SUBPLANES, BrainSubplanes, SubplaneCells
from .fetal_planes import POOLED_OPERATOR, FetalPlanes
from .hc18 import HC18
from .ucl import UCL

COHORTS = datasets.entries()
"""Cohort classes by released name, a view of :data:`~.base.datasets`.

Derived rather than written out. The hand-written tuple it replaces had to be edited in step with
every new cohort, and the three central tables that were maintained the same way disagreed with
the cohort classes about every cohort. The imports above are what populate the registry, so they
are load-bearing and not merely re-exports.

``BrainSubplanes`` is deliberately absent: it is a labelling of FETAL PLANES frames rather than a
dataset with its own directory and ``load()``, so it is not a :class:`Cohort` and does not
register."""

__all__ = [
    "CATCH_ALL",
    "PLANES",
    "COHORTS",
    "datasets",
    "SUBPLANES",
    "African",
    "BrainSubplanes",
    "Cohort",
    "FetalPlanes",
    "HC18",
    "Frames",
    "POOLED_OPERATOR",
    "SubplaneCells",
    "UCL",
]
