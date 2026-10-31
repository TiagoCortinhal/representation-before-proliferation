# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Load the FETAL PLANES label file for a cache.

The text-filled caches hold vectors and a frame list only; the labels (``fp_labels.npz``) sit in
the raw cache ``fp_emb`` beside them. A label file read for another cache must match its frame
list row for row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .paths import RAW_FETAL_PLANES_CACHE

LABEL_FILE = "fp_labels.npz"


def _label_file(cache: Path, labels: Path | None, fallback: Path | None) -> Path:
    candidates = (
        [labels]
        if labels is not None
        else [cache, fallback or cache.parent / RAW_FETAL_PLANES_CACHE]
    )
    for candidate in candidates:
        path = candidate / LABEL_FILE if candidate.is_dir() else candidate
        if path.exists():
            return path
    raise FileNotFoundError("no %s found; pass --labels" % LABEL_FILE)


def load_fp_labels(
    cache: Path, labels: Path | None = None, fallback: Path | None = None
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Label arrays for ``cache`` and the file they were read from."""
    source = _label_file(cache, labels, fallback)
    with np.load(source, allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    frames = cache / "frames.npz"
    if source.parent != cache and frames.exists():
        with np.load(frames, allow_pickle=False) as stored:
            patient = (
                np.asarray(stored["patient"]).astype(str) if "patient" in stored.files else None
            )
            rows = len(stored["path"])
        if rows != len(arrays["machine"]) or (
            patient is not None and not (np.asarray(arrays["patient"]).astype(str) == patient).all()
        ):
            raise SystemExit("%s does not match the frame list of %s" % (source, cache))
    return arrays, {"label_file": str(source)}


def add_labels_argument(parser) -> None:
    """Add the shared ``--labels`` flag."""
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="cache or file holding %s" % LABEL_FILE,
    )
