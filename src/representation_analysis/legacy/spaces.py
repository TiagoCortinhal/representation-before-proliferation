# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The cached embedding spaces, and which frames an analysis is allowed to read.

Four functions that twelve scripts had been importing from one another. They were defined in
``run_stitch_matrix.py``, which eleven other scripts imported for them, and in
``run_property_stitch.py`` and ``run_pixel_convergence.py``, which two more imported. A script
eleven scripts import is a library wearing a script's name, and it cannot be pruned to the paper's
set: dropping the provider breaks every consumer, and ``pytest`` run the way a reader runs it
cannot even build their parsers, because a subprocess does not inherit the test session's path.

Two duplications collapsed on the way in, rather than moved:

* ``restricted`` existed twice. ``run_property_stitch``'s one-argument version is exactly
  ``run_stitch_matrix``'s with ``include_catch_all=False``, so the default carries the four callers
  that passed one argument and the eleven that passed two are unchanged.
* ``CATCH_ALL = "Other"`` was declared in five scripts and already exists in
  :mod:`acquisition_audit.cohorts`. It is imported here, not redeclared.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .cohorts import CATCH_ALL, FetalPlanes
from .experiments import stitching


def restricted(labels: dict, include_catch_all: bool = False) -> np.ndarray:
    """Frames on a named machine. The fourth level is a bucket, not a scanner.

    ``US_Machine == "Other"`` is a catch-all rather than a device: its frames add a fourth class to
    a machine probe and sit in the training fold of every leave-one-machine-out split, so probes
    and held-out tests drop them. Passing ``include_catch_all=True`` keeps all 12,400 frames, which
    is what the counts over the whole cohort use.
    """
    machine = labels["machine"].astype(int)
    if include_catch_all:
        return np.ones(len(machine), dtype=bool)
    names = [str(name) for name in labels["mach_names"]]
    return machine != names.index(CATCH_ALL)


def available(cache: Path, wanted: list[str]) -> list[str]:
    """The requested encoders whose vectors are actually in this cache."""
    return [name for name in wanted if (cache / ("E_%s.npy" % name)).exists()]


def load_spaces(
    cache: Path, encoders: list[str], keep: np.ndarray, width: int
) -> dict[str, np.ndarray]:
    """Each encoder's kept frames, whitened to ``width`` components.

    Whitened rather than raw because embedding widths range from 256 to 2048 and a wider embedding
    inflates every similarity score; comparisons between models are therefore made on a fixed
    number of unit-variance components.
    """
    spaces = {}
    for name in encoders:
        rows = np.load(cache / ("E_%s.npy" % name))[keep]
        spaces[name] = stitching.whitened(rows, width)
        print("  %-14s %s" % (name, spaces[name].shape), flush=True)
    return spaces


def frame_paths(root: Path, keep: np.ndarray) -> list[str]:
    """The frame list in CACHE ORDER, which is the order every cached embedding was written in.

    Taken from the cohort loader rather than from the label file, so that a pixel row and an
    embedding row refer to the same image. Joining those two by anything else is how a silent
    misalignment would enter, and it would read as a weak result rather than as a bug.
    """
    frames = FetalPlanes(str(root)).cache_order()
    return [str(path) for path in np.asarray(frames.paths)[keep]]
