# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Where the numbers come from: frames, labels, embeddings, and selection.

Organized into 4 domain subpackages:

    sources/      CohortLabels, FrameSource -- labels, masks, and frame loading
    embeddings/   EmbeddingCache -- frozen vectors on disk and provenance
    selection/    Frame lists and patient-balanced subsampling
    patients/     Patient clustering units and unknown-patient disambiguation
"""

from __future__ import annotations

import sys

from . import embeddings, patients, selection, sources
from .embeddings import (
    BATCHES,
    DEFAULT_BATCH,
    FRAMES_FILE,
    EmbeddingCache,
    build,
)
from .patients import (
    UNKNOWN as UNKNOWN_PATIENTS,
    apply as apply_patient_unit,
)
from .selection import (
    BIOMETRIC,
    african_unique as african_unique_frame_list,
    build_biometric as build_biometric_frame_lists,
    matched_draws as matched_brain_draws,
    read as read_frame_list,
    write as write_frame_list,
)
from .sources import (
    CONDITIONS,
    CohortLabels,
    FrameSource,
)

# Subpackage and module aliases
embedding = embeddings
frames = sources
frame_lists = selection
patient_unit = patients

# Populate sys.modules for backward compatibility
sys.modules.setdefault("representation_analysis.inputs.frames", sources.frames)
sys.modules.setdefault(
    "representation_analysis.inputs.embedding", embeddings.cache
)
sys.modules.setdefault(
    "representation_analysis.inputs.frame_lists", selection.frame_lists
)
sys.modules.setdefault(
    "representation_analysis.inputs.patient_unit", patients.unit
)

__all__ = [
    # Subpackages
    "embeddings",
    "patients",
    "selection",
    "sources",
    # Aliases
    "embedding",
    "frames",
    "frame_lists",
    "patient_unit",
    # Symbols
    "BATCHES",
    "BIOMETRIC",
    "CONDITIONS",
    "CohortLabels",
    "DEFAULT_BATCH",
    "EmbeddingCache",
    "FRAMES_FILE",
    "FrameSource",
    "UNKNOWN_PATIENTS",
    "african_unique_frame_list",
    "apply_patient_unit",
    "build",
    "build_biometric_frame_lists",
    "matched_brain_draws",
    "read_frame_list",
    "write_frame_list",
]
