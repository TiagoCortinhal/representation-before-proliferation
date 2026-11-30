#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Encoder declarations subpackage."""

from __future__ import annotations

from ...registry import encoders
from .base import CROP, PAPER_AUDIT, UNRECORDED, Encoder, Family, Transform
from .catalog import BY_NAME, ENCODERS, get, names, register

__all__ = [
    "BY_NAME",
    "CROP",
    "ENCODERS",
    "Encoder",
    "Family",
    "PAPER_AUDIT",
    "Transform",
    "UNRECORDED",
    "encoders",
    "get",
    "names",
    "register",
]
