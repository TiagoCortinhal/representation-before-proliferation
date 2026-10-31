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

**The root is this file and nothing else.** Every module lives in a package that can grow:

    config/       Config, Paths, Probes, the manifest reader, the host allowlist
    inputs/       where the numbers come from: frames, labels, masks, cached embeddings
    measures/     what is computed from them: the space, similarity, probes, intervals
    cohorts/      the datasets, their label sources, and the per-cohort mask conditions
    encoders/     the declarations, the five loader families, the untrained counterparts
    experiments/  five subpackages, grouped by subject
    analyses/     the dispatch contract
    registry/     the generic Registry the three open sets are built from
    verification/ which modules have passed their equivalence check

A flat root is where a module goes when nobody decides where it belongs, and this one had
collected a 951-line geometry control, a fine-tuning harness and one cohort's label reader
alongside ``Config``. Each package's ``__init__`` re-exports the names its callers use, so moving
a definition between files inside a package changes nothing outside it. ``experiments/`` is the
one exception and re-exports nothing, because there the modules are many and independent and a
list would be a thing to maintain.

**The invariant that keeps results comparable.** ``keep`` is in the embedding cache's coordinates
and is the only array that is; everything a :class:`~representation_analysis.data.Cohort` hands
back is already restricted. A space loaded with the same ``keep`` and labels from the same load
are aligned by construction. Breaking that alignment is the one failure here that produces a
plausible number rather than an exception.
"""

from .config import CATCH_ALL, Config
from .inputs import CONDITIONS, CohortLabels, FrameSource
from .measures import ProbeSuite
from .measures import Resampler
from .measures import PRESCALINGS, ReleaseSpace, Space

__version__ = "1.0.0"

__all__ = [
    "Config",
    "CATCH_ALL",
    "FrameSource",
    "CohortLabels",
    "EmbeddingCache",
    "Similarity",
    "CONDITIONS",
    "ReleaseSpace",
    "Space",
    "PRESCALINGS",
    "ProbeSuite",
    "Resampler",
    "__version__",
]
