# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every constant, every path, and the guards that refuse a run in the wrong place.

    settings.py   Config, Paths, Probes, the manifest reader, the host allowlist
    paths.py      the lightweight path helpers the scripts use

Two path resolvers live here and they are NOT interchangeable, which is why both are kept and
named rather than merged: ``Paths`` demands absolute roots and constructing a ``Config`` runs the
host guard, while ``paths`` falls back to relative ``data``/``cache`` defaults and runs anywhere.
Merging them would make seventeen scripts require an allowed host. That is a decision about how
the scripts are meant to run, not a tidy-up.

**This ``__init__`` is a curated interface, not a module list.** It re-exports the names callers
actually use, so moving a definition between files here changes nothing outside. That is the
opposite of ``experiments/``, which deliberately re-exports nothing: there the modules are many
and independent, and a list would be a thing to maintain. Here there are two files and one
vocabulary.
"""

from .settings import (  # noqa: F401
    ALLOWED_HOSTS, CACHE_VARIABLE, CATCH_ALL, COHORT_CACHE_MANIFESTS_DOC, Config, DATA_VARIABLE,
    FRAMES_VARIABLE, HOST_VARIABLE, MANIFEST, PINNED_INPUTS_DOC, Paths, Probes,
    RAW_FETAL_PLANES_CACHE, RESULTS_VARIABLE, cache_manifest, check_cache, check_pinned,
    cohort_cache_digest, host_allowed, manifest, manifest_entry, pinned_md5, refused_caches,
    require_allowed_host, required_path, row_set, row_set_record,
)
