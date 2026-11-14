# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""The audited cohorts behind one interface.

Organized into 3 domain subpackages:

    base/        Cohort, Frames, datasets registry, and plane vocabulary
    datasets/    African, FetalPlanes, HC18, UCL dataset implementations
    labels/      CohortLabels, dispatch, fp_labels reader, and BrainSubplanes

FETAL PLANES has device and operator, UCL has landmarks and a per-image scale, and
the African set has five countries and no device. An experiment that needs a missing
column raises.
"""

from __future__ import annotations

import sys

from . import base, datasets, labels
from .base import (
    PLANES,
    Cohort,
    Frames,
    as_labels,
    datasets as datasets_registry,
)
from .datasets import (
    COHORTS,
    African,
    FetalPlanes,
    HC18,
    POOLED_OPERATOR,
    UCL,
    african,
    fetal_planes,
    hc18,
    ucl,
)
from .labels import (
    CATCH_ALL,
    SUBPLANES,
    BrainSubplanes,
    CohortLabels,
    FetalPlanesLabels,
    FramesLabels,
    LABEL_FILE,
    LabelSource,
    SubplaneCells,
    add_labels_argument,
    dispatch,
    fp_labels,
    label_sources,
    load_fp_labels,
    source_for,
    subplanes,
)

# Registry reference
datasets = datasets_registry
brain_subplanes = subplanes

# Module aliases and sys.modules population for backward compatibility
sys.modules.setdefault("representation_analysis.cohorts.base", base)
sys.modules.setdefault("representation_analysis.cohorts.african", african)
sys.modules.setdefault("representation_analysis.cohorts.fetal_planes", fetal_planes)
sys.modules.setdefault("representation_analysis.cohorts.hc18", hc18)
sys.modules.setdefault("representation_analysis.cohorts.ucl", ucl)
sys.modules.setdefault("representation_analysis.cohorts.labels", labels)
sys.modules.setdefault("representation_analysis.cohorts.fp_labels", fp_labels)
sys.modules.setdefault("representation_analysis.cohorts.brain_subplanes", subplanes)

__all__ = [
    # Subpackages
    "base",
    "datasets",
    "labels",
    # Aliases
    "african",
    "brain_subplanes",
    "dispatch",
    "fetal_planes",
    "fp_labels",
    "hc18",
    "subplanes",
    "ucl",
    # Core types & constants
    "CATCH_ALL",
    "COHORTS",
    "PLANES",
    "SUBPLANES",
    "African",
    "BrainSubplanes",
    "Cohort",
    "CohortLabels",
    "FetalPlanes",
    "FetalPlanesLabels",
    "Frames",
    "FramesLabels",
    "HC18",
    "LABEL_FILE",
    "LabelSource",
    "POOLED_OPERATOR",
    "SubplaneCells",
    "UCL",
    "add_labels_argument",
    "as_labels",
    "datasets",
    "label_sources",
    "load_fp_labels",
    "source_for",
]
