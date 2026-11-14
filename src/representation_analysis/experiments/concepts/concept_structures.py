# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Data structures and constants for category concept geometry."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

NO_CATEGORY = -1
"""Row inside cohort but outside every retained category."""

SPLITS = 20
"""Patient-disjoint halvings averaged into one distance vector."""

BALANCED_DRAWS = 20
PER_CATEGORY = 74
"""Images per category under balance (smallest FETAL PLANES cell)."""

DROPPED_ACQUISITION = ("Voluson S10",)
"""The acquisition level getting a deletion subset of its own."""

EXTERNAL_WIDTH = 30
EXTERNAL_MIN_CELL = 20
"""External cohort component count and category threshold."""

MINIMUM_KEPT_FRACTION = 0.5
"""Floor fraction of kept rows for jackknife replicate."""

GROUPS = ("encoders", "pixels", "untrained")
TERMS = ("acquisition", "plane")

H0_SUBSETS = ("all", "without_Voluson_S10_and_plane_Other")
"""Subsets for H.0 reporting."""


def replicate_splits(n_splits: int) -> int:
    """Number of halvings a jackknife replicate is averaged over."""
    return max(4, n_splits // 4)


@dataclass(frozen=True)
class CategorySpace:
    """Spaces, per-row category codes, and patients for category geometry."""

    spaces: dict
    encoders: list
    pixels: list
    untrained: list
    code: np.ndarray
    patient: np.ndarray
    categories: list
    counts: np.ndarray
    acquisition: np.ndarray
    plane: np.ndarray
    acquisition_factor: str
    note: str

    @property
    def n_categories(self) -> int:
        return len(self.categories)

    @property
    def n_rows(self) -> int:
        return int(len(self.code))

    def members(self, group: str) -> list:
        return {
            "encoders": self.encoders,
            "pixels": self.pixels,
            "untrained": self.untrained,
        }[group]

    def envelope(self) -> dict:
        """Provenance metadata for the category space."""
        return {
            "n_rows": self.n_rows,
            "n_categories": self.n_categories,
            "n_patients": int(len(np.unique(self.patient))),
            "n_rows_in_no_category": int((self.code == NO_CATEGORY).sum()),
            "acquisition_factor": self.acquisition_factor,
            "categories": list(self.categories),
            "category_counts": [int(c) for c in self.counts],
            "n_encoders": len(self.encoders),
            "n_pixel_baselines": len(self.pixels),
            "n_untrained": len(self.untrained),
            "note": self.note,
        }


@dataclass(frozen=True)
class Contrasts:
    """Upper-triangle entries each hypothesis is evaluated on."""

    plane_change: np.ndarray
    acquisition_change: np.ndarray
    different_plane: np.ndarray
    different_acquisition: np.ndarray
    subsets: dict

    def counts(self) -> dict:
        """Counts of pairs by contrast type."""
        diff_plane = self.different_plane.astype(bool)
        diff_acq = self.different_acquisition.astype(bool)
        return {
            "plane_change_same_acquisition": int(self.plane_change.sum()),
            "acquisition_change_same_plane": int(self.acquisition_change.sum()),
            "both_factors_differ": int((diff_plane & diff_acq).sum()),
            "total": int(len(self.plane_change)),
        }
