#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Encoder loading subpackage."""

from __future__ import annotations

from .factories import (
    CHECKPOINT_KEYS,
    CHECKPOINT_PREFIXES,
    LOADERS,
    LOCAL_LOADERS,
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
    EmbedFn,
    LoadedEncoder,
    LoaderResult,
    load,
    missing_requirements,
    require_loadable,
    seed_before_construction,
    untrained,
)
from .transforms import IMAGENET_MEAN, IMAGENET_STD, build_transform

__all__ = [
    "CHECKPOINT_KEYS",
    "CHECKPOINT_PREFIXES",
    "EmbedFn",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "LOADERS",
    "LOCAL_LOADERS",
    "LoadedEncoder",
    "LoaderResult",
    "MAXIMUM_MISSING",
    "REQUIRED_PATHS",
    "SAM_CHECKPOINTS",
    "USFM_DERIVED",
    "USFM_OPTIONS",
    "USFM_RENAME",
    "USFM_SKELETON",
    "USFM_TOLERATED",
    "_rename",
    "_tensors_in",
    "build_transform",
    "load",
    "missing_requirements",
    "require_loadable",
    "seed_before_construction",
    "untrained",
]
