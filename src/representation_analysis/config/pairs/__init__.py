#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Model pair partitions and permutation statistics."""

from __future__ import annotations

from . import sets
from .sets import (
    ALL_PAIRS,
    FAMILY_ARCH,
    FAMILY_DOM,
    FAMILY_OBJ,
    LINEAGE_PAIRS,
    PANEL,
    PairPanel,
    WITHOUT_LINEAGE,
    all_pairs,
    cross_family,
    encoder_bootstrap,
    leave_one_encoder_out,
    lineage,
    pair_bootstrap,
    partition,
    same_family,
    spearman_with_permutation,
    without_lineage,
)

__all__ = [
    "ALL_PAIRS",
    "FAMILY_ARCH",
    "FAMILY_DOM",
    "FAMILY_OBJ",
    "LINEAGE_PAIRS",
    "PANEL",
    "PairPanel",
    "WITHOUT_LINEAGE",
    "all_pairs",
    "cross_family",
    "encoder_bootstrap",
    "leave_one_encoder_out",
    "lineage",
    "pair_bootstrap",
    "partition",
    "same_family",
    "sets",
    "spearman_with_permutation",
    "without_lineage",
]
