#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Load the FETAL PLANES label file for a cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...config.runtime.paths import RAW_FETAL_PLANES_CACHE

LABEL_FILE = "fp_labels.npz"


class FetalPlanesLabelLoader:
    """Resolve and validate the `fp_labels.npz` archive alongside an embedding cache."""

    def __init__(
        self,
        cache: Path,
        labels: Path | None = None,
        fallback: Path | None = None,
    ) -> None:
        self.cache = Path(cache)
        self.labels = Path(labels) if labels is not None else None
        self.fallback = Path(fallback) if fallback is not None else None

    def resolve_path(self) -> Path:
        """Locate the `fp_labels.npz` file."""
        candidates = (
            [self.labels]
            if self.labels is not None
            else [self.cache, self.fallback or self.cache.parent / RAW_FETAL_PLANES_CACHE]
        )
        for candidate in candidates:
            path = candidate / LABEL_FILE if candidate.is_dir() else candidate
            if path.exists():
                return path
        raise FileNotFoundError(f"no {LABEL_FILE} found; pass --labels")

    def load(self) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        """Read label arrays and validate alignment with `frames.npz` if present."""
        source = self.resolve_path()
        with np.load(source, allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
        frames = self.cache / "frames.npz"
        if source.parent != self.cache and frames.exists():
            with np.load(frames, allow_pickle=False) as stored:
                patient = np.asarray(stored["patient"]).astype(str) if "patient" in stored.files else None
                rows = len(stored["path"])
            if rows != len(arrays["machine"]) or (
                patient is not None and not (np.asarray(arrays["patient"]).astype(str) == patient).all()
            ):
                raise SystemExit(f"{source} does not match the frame list of {self.cache}")
        return arrays, {"label_file": str(source)}


def load_fp_labels(
    cache: Path, labels: Path | None = None, fallback: Path | None = None
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Label arrays for `cache` and the path they were read from."""
    return FetalPlanesLabelLoader(cache, labels=labels, fallback=fallback).load()


def add_labels_argument(parser) -> None:
    """Add the shared `--labels` flag."""
    parser.add_argument("--labels", type=Path, default=None, help=f"cache or file holding {LABEL_FILE}")
