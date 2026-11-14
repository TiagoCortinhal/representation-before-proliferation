# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representational distances across categories and patient groups."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

CANONICAL_DISTANCES = "cv_distances.json"
DISTANCE_KINDS = ("cv", "plain_squared", "plain_euclidean")
PIXEL_BASELINE = "downsampled_images"
UNTRAINED_PREFIX = "random_"
CEILING_SPLITS = 20


@dataclass(frozen=True)
class Categories:
    """The scanner-plane categories kept, and which kind of distance each pair is."""

    names: tuple
    scanner: np.ndarray
    plane: np.ndarray
    code: np.ndarray
    keep: np.ndarray
    counts: tuple
    dropped: tuple
    catch_all_plane: int | None = None

    @property
    def order(self) -> np.ndarray:
        """The category codes in the order every distance vector is built in."""
        return np.unique(self.code[self.keep])

    @property
    def groups(self) -> dict:
        """Indices into upper triangle, by category difference."""
        rows, columns = np.triu_indices(len(self.names), k=1)
        same_plane = self.plane[rows] == self.plane[columns]
        same_scanner = self.scanner[rows] == self.scanner[columns]
        catch_all = (
            self.plane == self.catch_all_plane
            if self.catch_all_plane is not None
            else np.zeros(len(self.plane), dtype=bool)
        )
        neither = ~catch_all[rows] & ~catch_all[columns]
        return {
            "S": np.flatnonzero(same_plane & ~same_scanner),
            "P": np.flatnonzero(same_scanner & ~same_plane),
            "B": np.flatnonzero(~same_plane & ~same_scanner),
            "S_excluding_the_catch_all_plane": np.flatnonzero(
                same_plane & ~same_scanner & neither
            ),
            "all": np.arange(len(rows)),
        }


@dataclass(frozen=True)
class CategoryDistances:
    """One cohort's block of the pinned cross-validated distance file."""

    cohort: str
    path: str
    md5: str
    kind: str
    n_splits: int
    seed: int
    n_frames: int
    categories: tuple
    pretrained: tuple
    baselines: tuple
    rdm: dict
    replicates: tuple
    reliability: dict
    raw: dict

    @property
    def names(self) -> list:
        """Every space the file scored, pretrained and baseline, sorted."""
        return sorted(self.rdm)

    @property
    def n_entries(self) -> int:
        return int(len(next(iter(self.rdm.values()))))

    def describe(self) -> dict:
        return {
            "canonical_input": self.path,
            "md5": self.md5,
            "distance": self.kind,
            "n_splits": self.n_splits,
            "seed": self.seed,
            "cohort": self.cohort,
            "n_frames": self.n_frames,
            "n_categories": len(self.categories),
            "n_entries": self.n_entries,
            "n_spaces": len(self.rdm),
            "n_replicates": len(self.replicates),
        }
