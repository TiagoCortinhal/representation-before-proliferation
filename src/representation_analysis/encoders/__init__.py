# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The audited encoders: what they are, how they load, and what their untrained floor is.

Three layers, deliberately not collapsed into one. :mod:`registry` is the declaration of what each
encoder IS, as data: its family, its transform, its native spacing. :mod:`loading` is the five
loader families that turn a declaration into weights, and is the most fragile code here. The
:class:`EncoderZoo` on top is the only layer that is allowed to be convenient: it answers for an
encoder and its architecture-matched untrained counterpart in one object, which is the pairing
every claim in the paper is measured against.

The split matters because the counterpart is not a variant of the encoder, it is a second
construction from the same identifier, and a module that could build one without the other is how
ten of the sixteen floors came to be the pretrained model wearing a floor's name. The zoo reports
buildability per encoder rather than per family for the same reason.
"""

from .loading import LoadedEncoder, build_transform, load, seed_before_construction, untrained
from .registry import (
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
)
from .zoo import BACKBONE, PAPER_ENCODERS, RANDOM_SUFFIX, ROUTES, Counterpart, EncoderZoo

__all__ = [
    # registry: the declarations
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
    # loading: declaration -> weights
    "load",
    "LoadedEncoder",
    "build_transform",
    "untrained",
    "seed_before_construction",
    # zoo: encoder paired with its untrained counterpart
    "EncoderZoo",
    "Counterpart",
    "PAPER_ENCODERS",
    "RANDOM_SUFFIX",
    "BACKBONE",
    "ROUTES",
]
