# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Encoder panel pairs, family partitions, and inference statistics."""

from __future__ import annotations

from . import sets
from .sets import (
    ALL_PAIRS,
    FAMILY_ARCH,
    FAMILY_DOM,
    FAMILY_OBJ,
    LINEAGE_PAIRS,
    PANEL,
    WITHOUT_LINEAGE,
    all_120,
    cross_family,
    encoder_bootstrap,
    leave_one_encoder_out,
    lineage,
    pair_bootstrap,
    partition,
    same_family,
    spearman_with_permutation,
    without_lineage_117,
)

__all__ = [
    "ALL_PAIRS",
    "FAMILY_ARCH",
    "FAMILY_DOM",
    "FAMILY_OBJ",
    "LINEAGE_PAIRS",
    "PANEL",
    "WITHOUT_LINEAGE",
    "all_120",
    "cross_family",
    "encoder_bootstrap",
    "leave_one_encoder_out",
    "lineage",
    "pair_bootstrap",
    "partition",
    "same_family",
    "sets",
    "spearman_with_permutation",
    "without_lineage_117",
]
