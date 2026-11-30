#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Common cohort interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ...registry import datasets

PLANES = ("brain", "abdomen", "femur")
"""Planes shared by every cohort, translated from cohort-specific names on load."""


def as_labels(column):
    """Convert an object column to fixed-width unicode."""
    if column is None:
        return None
    column = np.asarray(column)
    return column.astype(str) if column.dtype == object else column


@dataclass(frozen=True)
class Frames:
    """One cohort's frames as aligned arrays, in the row order of its caches."""

    paths: list[Path]
    patient: np.ndarray
    plane: np.ndarray
    subplane: np.ndarray | None = None
    machine: np.ndarray | None = None
    operator: np.ndarray | None = None
    centre: np.ndarray | None = None
    spacing: np.ndarray | None = None
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    LABEL_FIELDS = ("patient", "plane", "subplane", "machine", "operator", "centre")
    """Columns holding names, stored as text."""

    def __post_init__(self) -> None:
        for name in self.LABEL_FIELDS:
            object.__setattr__(self, name, as_labels(getattr(self, name)))
        if self.extra:
            object.__setattr__(
                self,
                "extra",
                {key: as_labels(value) for key, value in self.extra.items()},
            )

    def reindex(self, order) -> Frames:
        """The same frames permuted by ``order``, with every column moved with them."""
        import numpy as _np

        order = _np.asarray(order, dtype=int)
        if len(order) != len(self.paths) or len(_np.unique(order)) != len(order):
            raise ValueError(
                "a reindex must be a permutation of all %d frames, got %d indices "
                "with %d distinct"
                % (len(self.paths), len(order), len(_np.unique(order)))
            )
        moved = {
            name: (
                None
                if getattr(self, name) is None
                else _np.asarray(getattr(self, name))[order]
            )
            for name in (
                "patient",
                "plane",
                "subplane",
                "machine",
                "operator",
                "centre",
                "spacing",
            )
        }
        return Frames(
            paths=[self.paths[i] for i in order],
            extra={k: _np.asarray(v)[order] for k, v in self.extra.items()},
            **moved,
        )

    def __len__(self) -> int:
        return len(self.paths)

    def has(self, *fields: str) -> bool:
        """Whether every named column is present."""
        return all(getattr(self, name, None) is not None for name in fields)

    def envelope(self) -> dict:
        """Cohort summary block for result envelopes."""
        return {
            "cohort": "FRAMES",
            "n_frames": len(self),
            "n_patients": int(len(np.unique(self.patient))),
            "columns": [
                name
                for name in ("subplane", "machine", "operator", "centre", "spacing")
                if self.has(name)
            ],
        }

    def require(self, *fields: str) -> None:
        """Raise if any of ``fields`` is missing."""
        missing = [name for name in fields if getattr(self, name, None) is None]
        if missing:
            raise ValueError(
                f"this cohort has no {', '.join(missing)}; the experiment cannot "
                "be run on it"
            )

    def mask(self, **equals) -> np.ndarray:
        """Boolean mask over frames matching every given field value."""
        keep = np.ones(len(self), dtype=bool)
        for name, value in equals.items():
            column = getattr(self, name, None)
            if column is None:
                raise ValueError(
                    f"cannot filter on {name}: this cohort does not carry it"
                )
            keep &= column == value
        return keep

    def select(self, keep: np.ndarray) -> Frames:
        """Subset of the frames selected by ``keep``."""
        keep = np.asarray(keep, dtype=bool)

        def take(column):
            return None if column is None else column[keep]

        return Frames(
            paths=[p for p, take_it in zip(self.paths, keep) if take_it],
            patient=self.patient[keep],
            plane=self.plane[keep],
            subplane=take(self.subplane),
            machine=take(self.machine),
            operator=take(self.operator),
            centre=take(self.centre),
            spacing=take(self.spacing),
            extra={key: value[keep] for key, value in self.extra.items()},
        )


class Cohort(ABC):
    """Dataset of ultrasound frames."""

    name: str = "cohort"
    """Released cohort identifier."""

    directory: str = ""
    """Directory under the data root."""

    cache: str = ""
    """Embedding cache directory."""

    condition: str = "no-text"
    """Default mask condition for this cohort."""

    conditions: tuple = ("none", "no-text", "sector_flat", "a_prime")
    """Supported frame mask conditions."""

    segmentation_suffix: str = ""
    """Segmentation mask suffix relative to frame path, if available."""

    plane_map: dict[str, str] = {}
    """Cohort plane names to the shared vocabulary. Unmapped names become ``other``."""

    @classmethod
    def require_condition(cls, condition: str) -> str:
        """Return condition if cohort can be read under it, else refuse by name."""
        if condition not in cls.conditions:
            raise KeyError(
                "cohort %s cannot be read under condition %r; offers %s. A condition "
                "this cohort does not list has no released mask behind it, so reading "
                "under it would mean inferring one."
                % (cls.name, condition, list(cls.conditions))
            )
        return condition

    @classmethod
    def segmentation_name(cls, image_name: str) -> str:
        """The dataset's segmentation filename for one frame."""
        if not cls.segmentation_suffix:
            raise KeyError(
                "cohort %s ships no segmentation mask, so no name to resolve. "
                "Only a mask released WITH the dataset counts here; one derived by "
                "this project is a different claim and is not interchangeable with it."
                % cls.name
            )
        stem = str(image_name)
        for extension in (".png", ".jpeg", ".jpg"):
            if stem.lower().endswith(extension):
                stem = stem[: -len(extension)]
                break
        return "%s%s" % (stem, cls.segmentation_suffix)

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    @abstractmethod
    def load(self) -> Frames:
        """Every usable frame, in a deterministic order."""

    def biometry_planes(self) -> Frames:
        """Frames in the three shared planes."""
        frames = self.load()
        return frames.select(np.isin(frames.plane, PLANES))

    def _map_planes(self, values: pd.Series) -> np.ndarray:
        return values.map(lambda v: self.plane_map.get(str(v), "other")).to_numpy()

    def describe(self) -> dict:
        """Frame, patient, plane and metadata counts."""
        frames = self.load()
        summary = {
            "cohort": self.name,
            "n_frames": len(frames),
            "n_patients": int(np.unique(frames.patient).size),
            "planes": {
                p: int((frames.plane == p).sum()) for p in sorted(set(frames.plane))
            },
        }
        for field_name in ("machine", "operator", "centre"):
            column = getattr(frames, field_name)
            if column is not None:
                summary[field_name] = {
                    str(v): int((column == v).sum()) for v in sorted(set(column))
                }
        summary["has_spacing"] = frames.spacing is not None
        return summary
