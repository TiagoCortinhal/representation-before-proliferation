# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Every constant, every path, and the guards that refuse a run in wrong place.

Organized into 4 domain subpackages:

    runtime/     Config, Paths, Probes, path resolvers, and host allowlist
    manifest/    Manifest reader, cache verification, and digest checking
    frozen/      MIDL frozen specifications, stamps, and record verification
    pairs/       16-encoder panel, 120 pair sets, lineage exclusions, bootstrap
"""

from __future__ import annotations

import sys

from . import frozen, manifest as manifest_pkg, pairs, runtime
from .frozen import (
    FORBIDDEN_KEYS,
    K_MIN,
    LINEAGE_PAIRS,
    NEIGHBOUR_ROUND_DP,
    SPEC,
    axis,
    cell,
    check_record,
    cohort_of,
    encoder_bootstrap as frozen_encoder_bootstrap,
    neighbourhood,
    realised,
    sanction,
    space_fit,
    stamp,
    write_check,
    write_json,
)
from .manifest import (
    COHORT_CACHE_MANIFESTS_DOC,
    MANIFEST,
    PINNED_INPUTS_DOC,
    cache_manifest,
    check_cache,
    check_pinned,
    cohort_cache_digest,
    manifest,
    manifest_entry,
    pinned_md5,
    refused_caches,
)
from .pairs import (
    ALL_PAIRS,
    FAMILY_ARCH,
    FAMILY_DOM,
    FAMILY_OBJ,
    PANEL,
    WITHOUT_LINEAGE,
    all_120,
    cross_family,
    encoder_bootstrap as pair_encoder_bootstrap,
    leave_one_encoder_out,
    lineage,
    pair_bootstrap,
    partition,
    same_family,
    spearman_with_permutation,
    without_lineage_117,
)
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
    row_set,
    row_set_record,
)

# Shared bootstrap function alias
encoder_bootstrap = frozen_encoder_bootstrap

# Module aliases
paths = runtime.paths
settings = runtime.settings
pair_sets = pairs.sets

# Sys.modules population for backward compatibility
sys.modules.setdefault("representation_analysis.config.paths", runtime.paths)
sys.modules.setdefault("representation_analysis.config.settings", runtime.settings)
sys.modules.setdefault("representation_analysis.config.frozen", frozen)
sys.modules.setdefault("representation_analysis.config.pair_sets", pairs.sets)
sys.modules.setdefault("representation_analysis.config.runtime", runtime)
sys.modules.setdefault("representation_analysis.config.manifest", manifest_pkg)
sys.modules.setdefault("representation_analysis.config.pairs", pairs)

__all__ = [
    # Subpackages
    "frozen",
    "manifest",
    "pairs",
    "runtime",
    # Aliases
    "paths",
    "settings",
    "pair_sets",
    # Runtime & Paths
    "ALLOWED_HOSTS",
    "CACHE_VARIABLE",
    "CATCH_ALL",
    "Config",
    "DATA_VARIABLE",
    "FRAMES_VARIABLE",
    "HOST_VARIABLE",
    "Paths",
    "Probes",
    "RAW_FETAL_PLANES_CACHE",
    "RESULTS_VARIABLE",
    "cache_root",
    "cohort_cache",
    "cohort_root",
    "data_root",
    "describe",
    "host_allowed",
    "require_allowed_host",
    "required_path",
    "result",
    "row_set",
    "row_set_record",
    # Manifest
    "COHORT_CACHE_MANIFESTS_DOC",
    "MANIFEST",
    "PINNED_INPUTS_DOC",
    "cache_manifest",
    "check_cache",
    "check_pinned",
    "cohort_cache_digest",
    "manifest",
    "manifest_entry",
    "pinned_md5",
    "refused_caches",
    # Frozen Spec
    "FORBIDDEN_KEYS",
    "K_MIN",
    "LINEAGE_PAIRS",
    "NEIGHBOUR_ROUND_DP",
    "SPEC",
    "axis",
    "cell",
    "check_record",
    "cohort_of",
    "encoder_bootstrap",
    "neighbourhood",
    "realised",
    "sanction",
    "space_fit",
    "stamp",
    "write_check",
    "write_json",
    # Pairs & Partitions
    "ALL_PAIRS",
    "FAMILY_ARCH",
    "FAMILY_DOM",
    "FAMILY_OBJ",
    "PANEL",
    "WITHOUT_LINEAGE",
    "all_120",
    "cross_family",
    "leave_one_encoder_out",
    "lineage",
    "pair_bootstrap",
    "partition",
    "same_family",
    "spearman_with_permutation",
    "without_lineage_117",
]
