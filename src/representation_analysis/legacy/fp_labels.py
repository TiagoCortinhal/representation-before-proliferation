# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Resolving the FETAL PLANES label file for a cache that may not carry one.

The raw cache was written with a companion ``fp_labels.npz`` holding the integer codes, the name
lists they index, and the sub-plane and operator fields. The masked caches were written by a later
script that stores a ``frames.npz`` of decoded strings instead, and that file cannot stand in: its
``plane`` column is the cohort loader's four-way translation, where ``fp_labels.npz`` keeps the
six released plane names, so deriving one from the other would silently coarsen the label.

So an analysis of a masked cache borrows the raw cache's label file. That is sound only because
both caches are written in ``cache_order``, which the cache verifier checks on write. Borrowing
without re-checking is how a row-order bug becomes a result, so every borrow here is verified
against the target cache's own ``frames.npz``: same row count, same patient column, position by
position. A mismatch raises, naming both files.

The returned provenance travels into the result JSON, so a number computed from borrowed labels
says so rather than looking like one computed from the cache's own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .paths import RAW_FETAL_PLANES_CACHE

LABEL_FILE = "fp_labels.npz"
FRAME_FILE = "frames.npz"


@dataclass(frozen=True)
class LabelProvenance:
    """Which label file was read, and whether it had to be checked against the cache."""

    source: Path
    cache: Path
    borrowed: bool
    verified_on: tuple[str, ...] = field(default_factory=tuple)

    def as_json(self) -> dict[str, Any]:
        return {
            "label_file": str(self.source),
            "cache": str(self.cache),
            "borrowed_from_another_cache": self.borrowed,
            "alignment_verified_on": list(self.verified_on),
        }


class LabelMismatch(RuntimeError):
    """Borrowed labels do not line up with the cache they were borrowed for."""


def _own_label_file(cache: Path) -> Path | None:
    candidate = cache / LABEL_FILE
    return candidate if candidate.exists() else None


def _borrowed_label_file(explicit: Path | None, fallback: Path | None) -> Path:
    for candidate in (explicit, fallback):
        if candidate is None:
            continue
        path = candidate / LABEL_FILE if candidate.is_dir() else candidate
        if path.exists():
            return path
    raise FileNotFoundError(
        "no %s for this cache and none supplied; pass --labels pointing at the cache that has "
        "one (normally the raw FETAL_PLANES cache)" % LABEL_FILE
    )


def _frames_of(cache: Path) -> dict[str, np.ndarray] | None:
    path = cache / FRAME_FILE
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def _check_rows(
    labels: dict[str, np.ndarray], frames: dict[str, np.ndarray], source: Path, cache: Path
) -> str:
    wanted = len(frames["path"])
    found = len(labels["machine"])
    if wanted != found:
        raise LabelMismatch("%s has %d rows but %s has %d frames" % (source, found, cache, wanted))
    return "row count"


def _check_patients(
    labels: dict[str, np.ndarray], frames: dict[str, np.ndarray], source: Path, cache: Path
) -> str | None:
    if "patient" not in labels or "patient" not in frames:
        return None
    left = np.asarray(labels["patient"]).astype(str)
    right = np.asarray(frames["patient"]).astype(str)
    agree = float((left == right).mean())
    if agree < 1.0:
        raise LabelMismatch(
            "%s and %s disagree on the patient of %.2f%% of rows, so they are not in the same "
            "frame order and the labels cannot be borrowed" % (source, cache, 100.0 * (1.0 - agree))
        )
    return "patient column"


def _check_machines(
    labels: dict[str, np.ndarray], frames: dict[str, np.ndarray], source: Path, cache: Path
) -> str | None:
    if "mach_names" not in labels or "machine" not in frames:
        return None
    names = [str(name) for name in labels["mach_names"]]
    decoded = np.asarray([names[code] for code in labels["machine"].astype(int)])
    agree = float((decoded == np.asarray(frames["machine"]).astype(str)).mean())
    if agree < 1.0:
        raise LabelMismatch(
            "%s and %s disagree on the machine of %.2f%% of rows"
            % (source, cache, 100.0 * (1.0 - agree))
        )
    return "machine column"


def default_fallback(cache: Path) -> Path:
    """Where to borrow labels from when nothing was named: the raw cache beside this one.

    Every masked cache in this project sits beside the raw one it was derived from, so
    ``<cache>/../fp_emb`` is the documented borrow and the only one any script ever passed. It was
    passed per script, which meant each script had to remember, and most did not: twelve of them
    died with "no fp_labels.npz for this cache and none supplied" when run exactly as REPRODUCE.md
    documents them. A default that every caller has to supply is a missing default.
    """
    return cache.parent / RAW_FETAL_PLANES_CACHE


def load_fp_labels(
    cache: Path, labels: Path | None = None, fallback: Path | None = None
) -> tuple[dict[str, np.ndarray], LabelProvenance]:
    """The label arrays for ``cache``, borrowing and verifying them when it carries none.

    ``labels`` is an explicit override and always wins. ``fallback`` is where to look when the
    cache has no label file of its own and none was named; it defaults to the raw cohort cache
    beside ``cache``, which is the borrow every caller was passing by hand.

    Defaulting it changes a script's behaviour from *raising* to *borrowing and verifying*, never
    from raising to assuming: the borrow is checked against the target cache's own ``frames.npz``
    on row count, patient and machine, and raises :class:`LabelMismatch` on any disagreement. A
    wrong borrow fails here; it cannot pass silently.
    """
    own = None if labels is not None else _own_label_file(cache)
    if fallback is None:
        fallback = default_fallback(cache)
    source = own if own is not None else _borrowed_label_file(labels, fallback)
    with np.load(source, allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}

    borrowed = source.parent != cache
    checked: tuple[str, ...] = ()
    if borrowed:
        frames = _frames_of(cache)
        if frames is None:
            raise LabelMismatch(
                "%s has no %s, so borrowed labels from %s cannot be checked against it"
                % (cache, FRAME_FILE, source)
            )
        names = [
            _check_rows(arrays, frames, source, cache),
            _check_patients(arrays, frames, source, cache),
            _check_machines(arrays, frames, source, cache),
        ]
        checked = tuple(name for name in names if name is not None)
    return arrays, LabelProvenance(source, cache, borrowed, checked)


def add_labels_argument(parser) -> None:
    """The flag every script resolving labels should expose, worded the same way."""
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="cache or file holding %s, for a cache written without one; alignment is verified "
        "against the cache's own frame list" % LABEL_FILE,
    )
