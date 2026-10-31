# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Where the datasets and the caches live, resolved from the environment.

Two roots cover everything. ``ACQAUDIT_DATA`` holds the released cohorts as downloaded, one
directory per cohort; ``ACQAUDIT_CACHE`` holds the embedding caches and the result JSONs this
package writes. Both default to directories under the working directory, so a clone runs without
configuration and fails on a missing dataset rather than on a path belonging to another machine.

Every script takes an explicit ``--root`` or ``--cache`` as well, and those win. The defaults exist
so the common case needs no arguments, not to hide where the data is.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePath

DATA_VARIABLE = "ACQAUDIT_DATA"
CACHE_VARIABLE = "ACQAUDIT_CACHE"


def _registry() -> dict:
    """The cohort classes, imported on use rather than at module scope.

    Lazy because a module-level import would be CIRCULAR, and measurably so:
    ``paths`` -> ``cohorts`` -> ``cohorts.brain_subplanes`` -> ``fp_labels`` -> ``paths``, since
    ``fp_labels`` reads ``RAW_FETAL_PLANES_CACHE`` from here. An earlier version of this docstring
    gave a different reason -- keeping pandas out of a ``--help`` -- and that reason is wrong: the
    package ``__init__`` imports ``cohorts`` already, so anything that touches this package has
    pandas loaded before it reaches this line.
    """
    from .cohorts import COHORTS

    return COHORTS


def __getattr__(name: str) -> dict:
    """``COHORT_DIRECTORIES`` and ``CACHE_DIRECTORIES``, derived from the cohort classes.

    Both were literal dicts here, which meant a cohort's three facts -- its released name, the
    directory it unpacks into, and the cache its embeddings live in -- sat in two files that nothing
    shipped enforced agreement between. Adding a dataset took four edits and three of them were in
    files that have nothing to do with loading it. They are now class attributes on
    :class:`acquisition_audit.cohorts.Cohort`, one record per cohort, and these two names are views
    onto that record so the old spelling keeps working.
    """
    if name == "COHORT_DIRECTORIES":
        return {key: cohort.directory for key, cohort in _registry().items()}
    if name == "CACHE_DIRECTORIES":
        return {key: cohort.cache for key, cohort in _registry().items()}
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


RAW_FETAL_PLANES_CACHE = "fp_emb"
"""The unmasked cache, by name, for the one arm that needs it. Never a default."""


def data_root() -> Path:
    return Path(os.environ.get(DATA_VARIABLE, "data"))


def cache_root() -> Path:
    return Path(os.environ.get(CACHE_VARIABLE, "cache"))


def cohort_root(cohort: str) -> Path:
    """Where one cohort's released files are."""
    return data_root() / _registry()[cohort].directory


def cohort_cache(cohort: str) -> Path:
    """Where one cohort's embedding cache is.

    Every cohort resolves to its TEXT-FILLED cache, which is the one every number in the paper was
    computed on; see ``Cohort.cache`` for what a raw default cost when it was the other way round.
    """
    return cache_root() / _registry()[cohort].cache


def result(name: str) -> Path:
    """Where a result JSON is written."""
    return cache_root() / name


def describe() -> dict[str, str]:
    """The resolved roots, for a run to record what it actually read."""
    return {
        DATA_VARIABLE: str(data_root()),
        CACHE_VARIABLE: str(cache_root()),
        "FETAL_PLANES_cache": str(cohort_cache("FETAL_PLANES")),
    }


def cache_label(cache: Path | str) -> str:
    """The cache's own directory name, for a result file to record which input produced it.

    Results record this so that "which cache was this?" is answerable from the file rather than
    from whoever ran it. Two files that differ only in this are not comparable.

    ``PurePath`` rather than ``Path`` deliberately: this is a name for a record, and it must work
    for a cache that is not on this machine -- a result file read on a reader's laptop still has to
    report which cache produced it.
    """
    return PurePath(str(cache)).name
