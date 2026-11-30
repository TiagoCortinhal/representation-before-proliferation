#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Cohort labels, restricted, and alignment to an embedding cache."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

CONDITIONS = ("none", "no-text", "sector_flat", "a_prime")


@dataclass(frozen=True)
class CohortLabels:
    """One cohort's labels, restricted, plus mask into cache that produced them."""

    name: str
    keep: np.ndarray
    plane: np.ndarray
    patient: np.ndarray
    plane_names: list
    cells: np.ndarray
    categories: list
    category_counts: dict
    include_catch_all: bool
    min_cell: int

    machine: np.ndarray | None = None
    operator: np.ndarray | None = None
    train: np.ndarray | None = None
    machine_names: list | None = None
    operator_names: list | None = None
    spacing: np.ndarray | None = None
    centre: np.ndarray | None = None
    subplane: np.ndarray | None = None
    extra: dict | None = None

    OPTIONAL = (
        "machine",
        "operator",
        "train",
        "machine_names",
        "operator_names",
    )

    @property
    def n_frames(self) -> int:
        return int(self.keep.sum())

    def __len__(self) -> int:
        return int(self.keep.sum())

    @property
    def n_stored(self) -> int:
        return int(len(self.keep))

    @property
    def n_categories(self) -> int:
        return len(self.categories)

    def has(self, *fields: str) -> bool:
        """Whether every named column is present."""
        return all(getattr(self, name, None) is not None for name in fields)

    def require(self, *fields: str) -> None:
        """Raise unless every named column is present."""
        missing = [
            name for name in fields if getattr(self, name, None) is None
        ]
        if missing:
            present = (
                ", ".join(n for n in self.OPTIONAL if self.has(n))
                or "none of the optional columns"
            )
            raise ValueError(
                f"cohort {self.name} does not carry {', '.join(missing)}, "
                f"so this analysis cannot run on it. Present: {present}"
            )

    @property
    def scanner(self) -> np.ndarray:
        """Machine names rather than codes, which is what every report prints."""
        self.require("machine", "machine_names")
        return np.array([self.machine_names[m] for m in self.machine])

    @property
    def plane_label(self) -> np.ndarray:
        return np.array([self.plane_names[p] for p in self.plane])

    def envelope(self) -> dict:
        """Cohort metadata envelope for result artifacts."""
        return {
            "cohort": self.name,
            "n_frames": self.n_frames,
            "n_categories": self.n_categories,
            "n_patients": int(len(np.unique(self.patient))),
            "include_catch_all": self.include_catch_all,
            "category_min_cell": self.min_cell,
            "columns": [name for name in self.OPTIONAL if self.has(name)],
        }
