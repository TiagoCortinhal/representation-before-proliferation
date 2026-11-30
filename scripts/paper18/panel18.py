#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Re-exports the 18-model panel and cohort specifications for paper scripts."""

from __future__ import annotations

import os
from pathlib import Path

from representation_analysis.paper.models import (
    COHORTS_18,
    MODEL_NAMES_18,
    PANEL_18,
    RANDOM_INIT_17,
    CohortSpec,
    ModelSpec,
)


def repo_root() -> Path:
    """Return repository root directory."""
    return Path(os.environ.get("REFACTOR_ROOT", Path(__file__).resolve().parents[2]))


def data_root() -> Path:
    """Return data directory path."""
    return Path(os.environ.get("ACQAUDIT_DATA", repo_root() / "data"))


__all__ = [
    "COHORTS_18",
    "CohortSpec",
    "MODEL_NAMES_18",
    "ModelSpec",
    "PANEL_18",
    "RANDOM_INIT_17",
    "data_root",
    "repo_root",
]
