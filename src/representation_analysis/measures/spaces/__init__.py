#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Coordinate spaces and persistent representations."""

from .base import (
    PCA_SOLVER,
    PRESCALINGS,
    WHITENED_IS_CANCELLED,
    ReleaseSpace,
    Space,
    load_saved_space,
    save_saved_space,
)
from .store import (
    build,
    load,
    participation_ratio,
    rows_digest,
)

__all__ = [
    "PCA_SOLVER",
    "PRESCALINGS",
    "WHITENED_IS_CANCELLED",
    "ReleaseSpace",
    "Space",
    "load_saved_space",
    "save_saved_space",
    "build",
    "load",
    "participation_ratio",
    "rows_digest",
]
