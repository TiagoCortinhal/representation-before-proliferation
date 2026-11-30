#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Embedding cache utilities."""

from .cache import (
    BATCHES,
    DEFAULT_BATCH,
    FRAMES_FILE,
    EmbeddingCache,
    build,
)

__all__ = [
    "BATCHES",
    "DEFAULT_BATCH",
    "EmbeddingCache",
    "FRAMES_FILE",
    "build",
]
