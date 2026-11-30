#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Runtime configuration and model pair partitions."""

from __future__ import annotations

import sys

from . import runtime
from .runtime import (
    ALLOWED_HOSTS,
    CACHE_VARIABLE,
    CATCH_ALL,
    DATA_VARIABLE,
    FRAMES_VARIABLE,
    HOST_VARIABLE,
    RAW_FETAL_PLANES_CACHE,
    RESULTS_VARIABLE,
    Config,
    Paths,
    Probes,
    cache_root,
    cohort_cache,
    cohort_root,
    data_root,
    describe,
    host_allowed,
    require_allowed_host,
    required_path,
    result,
)
from . import pairs
from .pairs import (
    ALL_PAIRS,
    FAMILY_ARCH,
    FAMILY_DOM,
    FAMILY_OBJ,
    LINEAGE_PAIRS,
    PANEL,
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

paths = runtime.paths
settings = runtime.settings
pair_sets = pairs.sets

sys.modules.setdefault("representation_analysis.config.paths", runtime.paths)
sys.modules.setdefault("representation_analysis.config.settings", runtime.settings)
sys.modules.setdefault("representation_analysis.config.pair_sets", pairs.sets)
sys.modules.setdefault("representation_analysis.config.runtime", runtime)
sys.modules.setdefault("representation_analysis.config.pairs", pairs)

__all__ = [
    "ALLOWED_HOSTS",
    "ALL_PAIRS",
    "CACHE_VARIABLE",
    "CATCH_ALL",
    "Config",
    "DATA_VARIABLE",
    "FAMILY_ARCH",
    "FAMILY_DOM",
    "FAMILY_OBJ",
    "FRAMES_VARIABLE",
    "HOST_VARIABLE",
    "LINEAGE_PAIRS",
    "PANEL",
    "Paths",
    "Probes",
    "RAW_FETAL_PLANES_CACHE",
    "RESULTS_VARIABLE",
    "WITHOUT_LINEAGE",
    "all_pairs",
    "cache_root",
    "cohort_cache",
    "cohort_root",
    "cross_family",
    "data_root",
    "describe",
    "encoder_bootstrap",
    "host_allowed",
    "leave_one_encoder_out",
    "lineage",
    "pair_bootstrap",
    "pair_sets",
    "pairs",
    "partition",
    "paths",
    "require_allowed_host",
    "required_path",
    "result",
    "runtime",
    "same_family",
    "settings",
    "spearman_with_permutation",
    "without_lineage",
]
