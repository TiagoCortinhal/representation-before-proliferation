# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Representation analysis: what fetal-ultrasound encoders encode, and where they agree.

Eight classes carry the whole analysis, and the order below is the order data moves through them:

    Config         every constant, in one place, so no two experiments disagree by accident
    FrameSource    frames, labels, masks, and the restriction an analysis starts from
    EncoderZoo     the sixteen encoders and their architecture-matched untrained counterparts
    EmbeddingCache the extracted vectors on disk, and their provenance
    ReleaseSpace   the fixed-width PCA space every cross-model comparison is made in
    Similarity     CKA, CKNNA, RSA and partial RSA within that space
    ProbeSuite     patient-grouped probes, balanced accuracy, and concept erasure
    Resampler      patient jackknife, half-sample, nulls, and the intervals that get published

Importing this package is deliberately cheap: no model is constructed, no cache is read, and
nothing touches ``torch``. The heavy work lives behind the classes, so a script that only wants
``Config`` does not pay for a CUDA context.

**What is at the package root, and what is not.** The root holds the classes above plus
``registry`` and ``paths``, and nothing else: a module here must be used by more than one area,
otherwise it belongs with the area that uses it. Five modules failed that test and were moved --
``fp_labels`` to ``cohorts/`` (it reads one cohort's label file), ``controls``, ``pixels`` and
``frame_cache`` to ``experiments/frames/`` (their subject is the image), and ``training`` to
``experiments/transfer/`` (its only caller is the fine-tuning arm). A root that collects whatever
had no obvious home is how a 951-line geometry control came to sit beside ``Config``.

**The invariant that keeps results comparable.** ``keep`` is in the embedding cache's coordinates
and is the only array that is; everything a :class:`~representation_analysis.data.Cohort` hands
back is already restricted. A space loaded with the same ``keep`` and labels from the same load
are aligned by construction. Breaking that alignment is the one failure here that produces a
plausible number rather than an exception.
"""

from .config import CATCH_ALL, Config
from .data import CONDITIONS, CohortLabels, FrameSource
from .probes import ProbeSuite
from .resampling import Resampler
from .space import PRESCALINGS, ReleaseSpace, Space

__version__ = "1.0.0"

__all__ = [
    "Config",
    "CATCH_ALL",
    "FrameSource",
    "CohortLabels",
    "CONDITIONS",
    "ReleaseSpace",
    "Space",
    "PRESCALINGS",
    "ProbeSuite",
    "Resampler",
    "__version__",
]
