# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Dataset and cache locations, resolved from the environment.

``ACQAUDIT_DATA`` holds the released cohorts, one directory each. ``ACQAUDIT_CACHE`` holds the
embedding caches and result JSONs. Both default to directories under the working directory, and a
script's ``--root`` or ``--cache`` overrides them.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_VARIABLE = "ACQAUDIT_DATA"
CACHE_VARIABLE = "ACQAUDIT_CACHE"


def _registry() -> dict:
    # Imported here to avoid the cycle paths, cohorts, brain_subplanes, fp_labels, paths.
    from ..cohorts import COHORTS

    return COHORTS


def __getattr__(name: str) -> dict:
    """``COHORT_DIRECTORIES`` and ``CACHE_DIRECTORIES``, derived from the cohort classes."""
    if name == "COHORT_DIRECTORIES":
        return {key: cohort.directory for key, cohort in _registry().items()}
    if name == "CACHE_DIRECTORIES":
        return {key: cohort.cache for key, cohort in _registry().items()}
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


RAW_FETAL_PLANES_CACHE = "fp_emb"
"""Unmasked FETAL PLANES cache, never a default. Masked caches borrow its label file."""


def data_root() -> Path:
    return Path(os.environ.get(DATA_VARIABLE, "data"))


def cache_root() -> Path:
    return Path(os.environ.get(CACHE_VARIABLE, "cache"))


def cohort_root(cohort: str) -> Path:
    """Directory of one cohort's released files."""
    return data_root() / _registry()[cohort].directory


def cohort_cache(cohort: str) -> Path:
    """One cohort's embedding cache (the text-filled cache used for the paper)."""
    name = _registry()[cohort].cache
    root = cache_root()
    for candidate in [root / "embeddings" / "pooled" / name, root / "embeddings" / name, root / name]:
        if candidate.exists():
            return candidate
    return root / "embeddings" / "pooled" / name


def result(name: str) -> Path:
    """Path of a result JSON."""
    return cache_root() / name


def describe() -> dict[str, str]:
    """Resolved roots, recorded in a run's output."""
    return {
        DATA_VARIABLE: str(data_root()),
        CACHE_VARIABLE: str(cache_root()),
        "FETAL_PLANES_cache": str(cohort_cache("FETAL_PLANES")),
    }
