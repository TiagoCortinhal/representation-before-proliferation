# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Manifest reader, cache verification, and digest checking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePath


def _find_manifest() -> Path:
    current = Path(__file__).resolve()
    for p in current.parents:
        cand = p / "data" / "MANIFEST.json"
        if cand.exists():
            return cand
    return current.parents[4] / "data" / "MANIFEST.json"


MANIFEST = _find_manifest()
"""The one place a path or a digest is written down."""

_MANIFEST_CACHE: dict = {}


def manifest() -> dict:
    """The parsed manifest, read once per process."""
    if not _MANIFEST_CACHE:
        _MANIFEST_CACHE.update(json.loads(MANIFEST.read_text()))
    return _MANIFEST_CACHE


def manifest_entry(name: str) -> dict:
    """One file's record, found by its repository path or by its bare filename.

    By filename as well as by path because three files are called ``cv_distances.json``
    and the point of looking one up is to find out WHICH; a bare name that matches
    more than one current entry is an error rather than a first match.
    """
    files = manifest()["files"]
    if name in files:
        return files[name]
    hits = {
        k: v
        for k, v in files.items()
        if PurePath(k).name == PurePath(name).name and v.get("status") == "current"
    }
    if not hits:
        raise KeyError(
            "%s is not in %s; add it rather than hard-coding its digest"
            % (name, MANIFEST)
        )
    if len(hits) > 1:
        raise KeyError(
            "%s matches %d current manifest entries (%s); ask for the full "
            "repository path, since telling them apart is the whole point"
            % (name, len(hits), ", ".join(sorted(hits)))
        )
    return next(iter(hits.values()))


def pinned_md5(name: str) -> str:
    """A pinned input's md5, out of the manifest."""
    return manifest_entry(name)["md5"]


PINNED_INPUTS_DOC = """Inputs identified by their FULL md5, not by name or prefix.

Three files are called ``cv_distances.json``. ``061d10da9cb2f6f15d1f6234fa4a9fbc``
carries ``n_splits = 20`` and is the one every published RSA number comes from;
``950a9464...`` is a second run with the same splits and the same seed but different
values, and it is the copy that sits inside the package directory of ``isbi_repro``;
``240ce605...`` is the superseded 5 x 10 construction. A prefix would have been enough
to tell these three apart today and is the wrong thing to check: a prefix match is a
statement about eight characters, and the whole point of pinning an input is that the
file is exactly the one the numbers came from.
"""


def check_pinned(path, expected: str | None = None) -> str:
    """Return a pinned input's md5, raising if it is not the file that was pinned."""
    path = Path(path)
    expected = expected or pinned_md5(path.name)
    state = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            state.update(block)
    found = state.hexdigest()
    if found != expected:
        raise ValueError(
            "%s has md5 %s; pinned input is %s. Three files share this name and two "
            "carry different numbers, so this is not a warning."
            % (path, found, expected)
        )
    return found


def cohort_cache_digest(name: str) -> str:
    """The pinned directory digest for a cache, read from the manifest.

    READ, not recomputed from the manifest's per-file md5s. Deriving it means a second
    implementation of the same hash, which is a second thing to get wrong, and the
    first attempt at deriving it disagreed with every recorded pin. One fact, written
    once, by the function that checks it.
    """
    for record in manifest().get("caches", {}).values():
        if name in (record.get("source_directory_name"), record.get("cohort")):
            if record.get("status") == "refused":
                raise ValueError(
                    "%s is the %s cache and is REFUSED, not pinned: %s"
                    % (name, record.get("condition"), record.get("note", ""))
                )
            return record["directory_md5"]
    raise KeyError(
        "%s has no cache record in %s; add one rather than hard-coding its digest"
        % (name, MANIFEST)
    )


def refused_caches() -> dict:
    """Caches recorded so they can be refused by CONTENT rather than merely by name."""
    return {
        k: v
        for k, v in manifest().get("caches", {}).items()
        if v.get("status") == "refused"
    }


COHORT_CACHE_MANIFESTS_DOC = """md5 over each cache's E_*.npy files in sorted order.

A directory digest rather than a single file's, because the failure being guarded
against is a cache with the right name and the wrong contents. For the record, the
unmasked African cache ``afr_emb_unmasked`` digests to ``d3c790cd64480b882000c53a0156c46c``,
which is what a raw-cache default would have silently supplied."""


def cache_manifest(root) -> str:
    """The digest of a cache directory, over its encoder files in sorted order."""
    root = Path(root)
    state = hashlib.md5()
    for path in sorted(root.glob("E_*.npy")):
        state.update(path.name.encode())
        state.update(hashlib.md5(path.read_bytes()).digest())
    return state.hexdigest()


def check_cache(root, expected: str | None = None) -> str:
    """Return a cache's digest, refusing one not pinned for its name."""
    root = Path(root)
    expected = expected or cohort_cache_digest(root.name)
    found = cache_manifest(root)
    if found != expected:
        raise ValueError(
            "%s digests to %s; the pinned cache for that name is %s. A cache with the "
            "right name and different contents is the error this check exists for, "
            "so this is not a warning." % (root, found, expected)
        )
    return found
