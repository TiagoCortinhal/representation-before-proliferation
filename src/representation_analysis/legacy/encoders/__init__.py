# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The audited encoders: what they are, and how to load them."""

from .loading import LoadedEncoder, build_transform, load
from .registry import (
    BY_NAME,
    ENCODERS,
    PAPER_AUDIT,
    PAPER_SIXTEEN,
    Encoder,
    Family,
    Transform,
    get,
    names,
    register,
)

__all__ = [
    "Encoder",
    "Family",
    "Transform",
    "ENCODERS",
    "PAPER_AUDIT",
    "PAPER_SIXTEEN",
    "BY_NAME",
    "get",
    "names",
    "register",
    "load",
    "LoadedEncoder",
    "build_transform",
]
