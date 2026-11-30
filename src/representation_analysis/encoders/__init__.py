#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Encoder declarations, loaders, custom models, and zoo."""

from __future__ import annotations

import sys

from . import custom, declarations, ensemble, loaders
from .custom import dift, ultrasam
from .declarations import (
    BY_NAME,
    CROP,
    ENCODERS,
    PAPER_AUDIT,
    UNRECORDED,
    Encoder,
    Family,
    Transform,
    get,
    names,
    register,
)
from .ensemble import (
    BACKBONE,
    PAPER_ENCODERS,
    RANDOM_SUFFIX,
    ROUTES,
    Counterpart,
    EncoderZoo,
    zoo,
)
from .loaders import (
    CHECKPOINT_KEYS,
    CHECKPOINT_PREFIXES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LOADERS,
    LOCAL_LOADERS,
    LoadedEncoder,
    LoaderResult,
    MAXIMUM_MISSING,
    REQUIRED_PATHS,
    SAM_CHECKPOINTS,
    USFM_DERIVED,
    USFM_OPTIONS,
    USFM_RENAME,
    USFM_SKELETON,
    USFM_TOLERATED,
    _rename,
    _tensors_in,
    build_transform,
    load,
    missing_requirements,
    require_loadable,
    seed_before_construction,
    untrained,
)

# Subpackage and module aliases
registry = declarations
loading = loaders

# Populate sys.modules for deep backward-compatibility paths
sys.modules.setdefault("representation_analysis.encoders.registry", declarations)
sys.modules.setdefault("representation_analysis.encoders.loading", loaders)
sys.modules.setdefault("representation_analysis.encoders.zoo", ensemble.zoo)
sys.modules.setdefault("representation_analysis.encoders.dift", custom.dift)
sys.modules.setdefault(
    "representation_analysis.encoders.ultrasam", custom.ultrasam
)

__all__ = [
    # Subpackages and modules
    "custom",
    "declarations",
    "dift",
    "ensemble",
    "loaders",
    "loading",
    "registry",
    "ultrasam",
    "zoo",
    # Declarations
    "Encoder",
    "Family",
    "Transform",
    "ENCODERS",
    "BY_NAME",
    "PAPER_AUDIT",
    "CROP",
    "UNRECORDED",
    "get",
    "names",
    "register",
    # Loaders
    "load",
    "LoadedEncoder",
    "build_transform",
    "untrained",
    "seed_before_construction",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    # Zoo
    "EncoderZoo",
    "Counterpart",
    "PAPER_ENCODERS",
    "RANDOM_SUFFIX",
    "BACKBONE",
    "ROUTES",
]
