#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Patient-level clustering unit helper with singleton clusters for unknowns."""

from __future__ import annotations

from typing import Any
import numpy as np

UNKNOWN: frozenset[str] = frozenset(
    {"", "unknown", "none", "nan", "null", "na", "n/a", "-1"}
)


def apply(
    patient_id: np.ndarray | list[Any],
    row_index: np.ndarray | list[int] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Map unknown patient IDs to distinct singleton cluster identifiers."""
    pid = np.asarray(patient_id).astype(str)
    n = int(pid.shape[0])
    idx = (
        np.arange(n, dtype=np.int64)
        if row_index is None
        else np.asarray(row_index, dtype=np.int64)
    )
    out = pid.copy()
    n_unknown = 0
    max_len = max(int(out.dtype.itemsize // 4), 48)
    out = out.astype(f"<U{max_len}")
    for i in range(n):
        s = pid[i].strip()
        if s.lower() in UNKNOWN:
            out[i] = f"__unknown_patient_row_{int(idx[i])}__"
            n_unknown += 1
    n_known = n - n_unknown
    n_unique_known = int(
        len({out[i] for i in range(n) if not out[i].startswith("__unknown_")})
    )
    n_clusters = int(np.unique(out).size)
    info = {
        "n_frames": n,
        "n_known_frames": n_known,
        "n_unknown_frames": n_unknown,
        "n_unique_known_patients": n_unique_known,
        "n_clusters": n_clusters,
    }
    return out, info
