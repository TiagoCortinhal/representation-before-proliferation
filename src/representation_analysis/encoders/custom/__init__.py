#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Custom and specialized encoder model implementations."""

from __future__ import annotations

from .dift import (
    SNAPSHOT_VARIABLE,
    DiftExtractor,
    DiftSettings,
    build as build_dift,
    snapshot_path,
)
from .ultrasam import (
    BACKBONE,
    DETECTOR_SHA256,
    EXPECTED_TENSORS,
    FEED_FORWARD,
    HASH_BLOCK,
    LAYER_NORMS,
    NECK,
    backbone_tensors,
    differences,
    extract_vision_encoder,
    load_onto_stock_encoder,
    rename,
    sha256_of,
    verify_detector,
)

__all__ = [
    "BACKBONE",
    "DETECTOR_SHA256",
    "DiftExtractor",
    "DiftSettings",
    "EXPECTED_TENSORS",
    "FEED_FORWARD",
    "HASH_BLOCK",
    "LAYER_NORMS",
    "NECK",
    "SNAPSHOT_VARIABLE",
    "backbone_tensors",
    "build_dift",
    "differences",
    "extract_vision_encoder",
    "load_onto_stock_encoder",
    "rename",
    "sha256_of",
    "snapshot_path",
    "verify_detector",
]
