#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Loads cohorts, caches and masks, under one named condition."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ...config import CATCH_ALL, Config
from .labels import CONDITIONS, CohortLabels


class FrameSource:
    """Loads cohorts, caches and masks, under one named condition."""

    def __init__(
        self,
        config: Config | None = None,
        condition: str = "no-text",
        frames: list[Path] | None = None,
    ):
        if condition not in CONDITIONS:
            raise KeyError(
                f"condition {condition!r} is not one of {list(CONDITIONS)}"
            )
        self.config = config or Config()
        self.condition = condition
        self.frames: list[Path] = frames if frames is not None else []

    @classmethod
    def from_cache(
        cls, directory: Path | str, condition: str = "no-text"
    ) -> FrameSource:
        """Construct FrameSource straight from a cache directory with frames.npz."""
        cache = Path(directory)
        frames_path = cache / "frames.npz"
        frames_list: list[Path] = []
        if frames_path.exists():
            data = np.load(frames_path, allow_pickle=False)
            if "path" in data:
                frames_list = [Path(str(p)) for p in data["path"]]
        return cls(condition=condition, frames=frames_list)

    def cohort(
        self,
        name: str,
        include_catch_all: bool = False,
        min_cell: int | None = None,
        labels_path: Path | None = None,
    ) -> CohortLabels:
        """One cohort's labels, restricted, through its label source."""
        from ...cohorts.labels import source_for

        min_cell = (
            self.config.probes.min_cell if min_cell is None else min_cell
        )
        return source_for(name, self.config).load(
            include_catch_all=include_catch_all,
            min_cell=int(min_cell),
            labels_path=labels_path,
        )

    @staticmethod
    def available(cache: Path, wanted: list) -> list:
        """Requested encoders whose vectors are present in cache."""
        return [
            name
            for name in wanted
            if (Path(cache) / f"E_{name}.npy").exists()
        ]

    @staticmethod
    def restricted(
        labels: dict, include_catch_all: bool = False
    ) -> np.ndarray:
        """Mask of frames on a named machine, from label dictionary."""
        machine = np.asarray(labels["machine"]).astype(int)
        if include_catch_all:
            return np.ones(len(machine), dtype=bool)
        names = [str(name) for name in labels["mach_names"]]
        return machine != names.index(CATCH_ALL)

    @staticmethod
    def frame_paths(root: Path, keep: np.ndarray) -> list:
        """Kept frame paths in cache order."""
        from ...cohorts.datasets.fetal_planes import FetalPlanes

        frames = FetalPlanes(str(root)).cache_order()
        return [str(path) for path in np.asarray(frames.paths)[keep]]

    def embedding(
        self,
        name: str,
        cohort: CohortLabels,
        cache: Path | None = None,
        rows: np.ndarray | None = None,
    ) -> np.ndarray:
        """One encoder's vectors for this cohort's kept frames, unmodified."""
        root = (
            Path(cache)
            if cache is not None
            else self.config.paths.cohort_cache(cohort.name)
        )
        block = np.load(root / f"E_{name}.npy")
        if len(block) == cohort.n_stored:
            block = block[cohort.keep]
        elif len(block) != cohort.n_frames:
            raise ValueError(
                f"{name} has {len(block)} rows; cohort has {cohort.n_frames} "
                f"kept of {cohort.n_stored} stored"
            )
        return block if rows is None else block[rows]
