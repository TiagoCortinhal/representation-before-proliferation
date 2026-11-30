#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Centred PCA space store."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ...config import Config
from ...inputs import frame_lists
from .base import Space, load_saved_space, save_saved_space


class SpaceStore:
    """Build and load archived centred-PCA representation spaces."""

    def __init__(self, space_dir: str | Path | None = None) -> None:
        self.space_dir = Path(space_dir) if space_dir is not None else Config().paths.spaces_root()

    @staticmethod
    def participation_ratio(ev: np.ndarray) -> float:
        """Compute participation ratio `(sum lambda)^2 / sum(lambda^2)`."""
        arr = np.asarray(ev, dtype=np.float64)
        arr = arr[arr > 0]
        if arr.size == 0:
            return 0.0
        s1 = float(arr.sum())
        s2 = float((arr ** 2).sum())
        return (s1 * s1) / s2 if s2 > 0 else 0.0

    @staticmethod
    def rows_digest(rows: np.ndarray) -> str:
        """Return 16-char SHA-256 hex digest over int64 row indices."""
        return hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest()[:16]

    def archive_path(self, cohort_label: str, kind: str = "primary") -> Path:
        """Return archive path for `(cohort_label, kind)`."""
        return self.space_dir / f"{cohort_label.replace('/', '__')}_{kind}.npz"

    def build(
        self,
        cohort_label: str,
        *,
        kind: str = "primary",
        width: int | None = None,
        cache_dir: str | Path | None = None,
        rows: np.ndarray | None = None,
        encoders: list[str] | None = None,
        frame_lists_dir: str | Path | None = None,
    ) -> Path:
        """Fit and save per-encoder `Space` projections for `cohort_label`."""
        cfg = Config()
        if rows is None:
            fl = frame_lists.read(cohort_label, out_dir=frame_lists_dir)
            rows = np.asarray(fl["row_index"], dtype=np.int64)
        else:
            rows = np.asarray(rows, dtype=np.int64)
        assert np.all(rows[:-1] <= rows[1:]), "rows must be sorted ascending"

        cdir = Path(cache_dir) if cache_dir is not None else cfg.paths.cohort_cache(cohort_label)
        if encoders is None:
            from ...config.pairs import PANEL
            encs = list(PANEL)
        else:
            encs = list(encoders)
        target_width = width if width is not None else (50 if kind == "primary" else None)

        spaces: dict[str, Space] = {}
        for enc in encs:
            x_full = np.load(cdir / f"E_{enc}.npy", mmap_mode="r")
            x = np.asarray(x_full[rows], dtype=np.float64)
            spaces[enc] = Space.fit(x, width=target_width, prescale="centre", name=enc)

        self.space_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.archive_path(cohort_label, kind)
        save_saved_space(out_path, spaces, frame_rows=rows, digest=self.rows_digest(rows), prescale="centre")
        return out_path

    def load(
        self,
        cohort_label: str,
        *,
        kind: str = "primary",
        expected_rows: np.ndarray | None = None,
    ) -> tuple[dict[str, Space], dict[str, np.ndarray], np.ndarray]:
        """Load per-encoder `Space` projections and bases for `cohort_label`."""
        in_path = self.archive_path(cohort_label, kind)
        if not in_path.exists():
            raise FileNotFoundError(f"Missing space archive: {in_path}")
        data = load_saved_space(in_path)
        loaded_rows = data["frame_rows"]
        if expected_rows is not None:
            exp = np.asarray(expected_rows, dtype=np.int64)
            if len(exp) != len(loaded_rows) or not np.array_equal(exp, loaded_rows):
                raise ValueError(
                    f"Row mismatch in {in_path}: expected {len(exp)} rows "
                    f"(digest {self.rows_digest(exp)}), got {len(loaded_rows)} rows "
                    f"(digest {data['digest']})"
                )
        return data["spaces"], data["bases"], loaded_rows


participation_ratio = SpaceStore.participation_ratio
rows_digest = SpaceStore.rows_digest


def build(
    cohort_label: str,
    *,
    kind: str = "primary",
    width: int | None = None,
    cache_dir: str | Path | None = None,
    rows: np.ndarray | None = None,
    frame_ids: np.ndarray | None = None,
    space_dir: str | Path | None = None,
    encoders: list[str] | None = None,
    frame_lists_dir: str | Path | None = None,
) -> Path:
    """Fit and save per-encoder `Space` projections for `cohort_label`."""
    del frame_ids
    return SpaceStore(space_dir).build(
        cohort_label,
        kind=kind,
        width=width,
        cache_dir=cache_dir,
        rows=rows,
        encoders=encoders,
        frame_lists_dir=frame_lists_dir,
    )


def load(
    cohort_label: str,
    *,
    kind: str = "primary",
    space_dir: str | Path | None = None,
    expected_rows: np.ndarray | None = None,
) -> tuple[dict[str, Space], dict[str, np.ndarray], np.ndarray]:
    """Load per-encoder `Space` projections and bases for `cohort_label`."""
    return SpaceStore(space_dir).load(cohort_label, kind=kind, expected_rows=expected_rows)
