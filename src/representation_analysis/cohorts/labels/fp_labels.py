# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Load the FETAL PLANES label file for a cache.

The text-filled caches hold vectors and frame list only; labels (``fp_labels.npz``)
sit in the raw cache ``fp_emb`` beside them. A label file read for another cache must
match its frame list row for row.

In ``cohorts/`` because it is about ONE cohort. It sat at the package root beside
``config``, ``probes`` and ``similarity`` -- all of which are cohort-agnostic -- which
read as though loading ``fp_labels.npz`` were a general facility. It is not: the
filename, the ``fp_emb`` fallback and the ``machine``/``operator``/``train`` keys it
validates are FETAL PLANES and nothing else.

**Related but not the same as** :mod:`cohorts.labels`. That module decides WHICH
cohort's labels a caller gets and hands back a :class:`CohortLabels`; this one is the
reader for one file, plus the shared ``--labels`` flag the scripts take. They overlap in
one place: :meth:`FetalPlanesLabels.default_labels_path` resolves the same file by the
same rule. The two are left separate rather than merged because this reader does
something the other does not -- it cross-checks the label file against the cache's
own ``frames.npz`` and exits if the row counts or the patient column disagree -- and
folding that into the dispatch would change what a label load does for every cohort.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...config.runtime.paths import RAW_FETAL_PLANES_CACHE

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
                np.asarray(stored["patient"]).astype(str)
                if "patient" in stored.files
                else None
            )
            rows = len(stored["path"])
        if rows != len(arrays["machine"]) or (
            patient is not None
            and not (np.asarray(arrays["patient"]).astype(str) == patient).all()
        ):
            raise SystemExit(
                "%s does not match the frame list of %s" % (source, cache)
            )
    return arrays, {"label_file": str(source)}


def add_labels_argument(parser) -> None:
    """Add the shared ``--labels`` flag."""
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="cache or file holding %s" % LABEL_FILE,
    )
