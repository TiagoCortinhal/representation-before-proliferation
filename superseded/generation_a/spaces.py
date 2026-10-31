# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Load cached embedding spaces and select the frames an analysis reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .cohorts import CATCH_ALL, FetalPlanes
from .experiments import stitching


def restricted(labels: dict, include_catch_all: bool = False) -> np.ndarray:
    """Mask of frames on a named machine.

    ``US_Machine == "Other"`` is a catch-all label and is dropped. ``include_catch_all=True`` keeps
    all 12,400 frames.
    """
    machine = labels["machine"].astype(int)
    if include_catch_all:
        return np.ones(len(machine), dtype=bool)
    names = [str(name) for name in labels["mach_names"]]
    return machine != names.index(CATCH_ALL)


def available(cache: Path, wanted: list[str]) -> list[str]:
    """Requested encoders that have vectors in this cache."""
    return [name for name in wanted if (cache / ("E_%s.npy" % name)).exists()]


def load_spaces(
    cache: Path, encoders: list[str], keep: np.ndarray, width: int
) -> dict[str, np.ndarray]:
    """Each encoder's kept frames, whitened to ``width`` components.

    Native widths range from 256 to 2048, and a fixed width keeps similarity scores comparable.
    """
    spaces = {}
    for name in encoders:
        rows = np.load(cache / ("E_%s.npy" % name))[keep]
        spaces[name] = stitching.whitened(rows, width)
        print("  %-14s %s" % (name, spaces[name].shape), flush=True)
    return spaces


def frame_paths(root: Path, keep: np.ndarray) -> list[str]:
    """Kept frame paths in cache order, matching the rows of the cached embeddings."""
    frames = FetalPlanes(str(root)).cache_order()
    return [str(path) for path in np.asarray(frames.paths)[keep]]
