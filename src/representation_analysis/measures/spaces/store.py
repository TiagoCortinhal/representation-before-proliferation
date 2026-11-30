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


def participation_ratio(ev: np.ndarray) -> float:
    """Compute the participation ratio `(sum lambda)^2 / sum(lambda^2)`."""
    ev = np.asarray(ev, dtype=np.float64)
    ev = ev[ev > 0]
    if ev.size == 0:
        return 0.0
    s1 = float(ev.sum())
    s2 = float((ev ** 2).sum())
    return (s1 * s1) / s2 if s2 > 0 else 0.0


def rows_digest(rows: np.ndarray) -> str:
    """Return a 16-char SHA-256 hex digest over sorted int64 row indices."""
    r = np.asarray(rows, dtype=np.int64)
    return hashlib.sha256(r.tobytes()).hexdigest()[:16]


def _default_space_dir(space_dir: str | Path | None = None) -> Path:
    if space_dir is not None:
        return Path(space_dir)
    return Config().paths.spaces_root()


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
    cfg = Config()
    if rows is None or frame_ids is None:
        fl = frame_lists.read(cohort_label, out_dir=frame_lists_dir)
        rows = np.asarray(fl["row_index"], dtype=np.int64)
        frame_ids = np.asarray(fl["frame_id"])
    else:
        rows = np.asarray(rows, dtype=np.int64)
        frame_ids = np.asarray(frame_ids)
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
        X_full = np.load(cdir / f"E_{enc}.npy", mmap_mode="r")
        X = np.asarray(X_full[rows], dtype=np.float64)
        spaces[enc] = Space.fit(X, width=target_width, prescale="centre", name=enc)

    out_root = _default_space_dir(space_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    safe_label = cohort_label.replace("/", "__")
    out_path = out_root / f"{safe_label}_{kind}.npz"
    save_saved_space(
        out_path,
        spaces,
        frame_rows=rows,
        digest=rows_digest(rows),
        prescale="centre",
    )
    return out_path


def load(
    cohort_label: str,
    *,
    kind: str = "primary",
    space_dir: str | Path | None = None,
    expected_rows: np.ndarray | None = None,
) -> tuple[dict[str, Space], dict[str, np.ndarray], np.ndarray]:
    """Load per-encoder `Space` projections and bases for `cohort_label`."""
    out_root = _default_space_dir(space_dir)
    safe_label = cohort_label.replace("/", "__")
    in_path = out_root / f"{safe_label}_{kind}.npz"
    if not in_path.exists():
        raise FileNotFoundError(f"Missing space archive: {in_path}")
    data = load_saved_space(in_path)
    loaded_rows = data["frame_rows"]
    if expected_rows is not None:
        exp = np.asarray(expected_rows, dtype=np.int64)
        if len(exp) != len(loaded_rows) or not np.array_equal(exp, loaded_rows):
            raise ValueError(
                f"Row mismatch in {in_path}: expected {len(exp)} rows "
                f"(digest {rows_digest(exp)}), got {len(loaded_rows)} rows "
                f"(digest {data['digest']})"
            )
    return data["spaces"], data["bases"], loaded_rows
