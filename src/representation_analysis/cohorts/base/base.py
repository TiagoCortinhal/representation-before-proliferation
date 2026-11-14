# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Common cohort interface.

Every cohort provides a patient column for grouping. Acquisition metadata is optional
and ``None`` when absent.
"""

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
    """Convert an object column to fixed-width unicode. Other columns pass through.

    ``np.savez`` would pickle object arrays, which do not load across numpy major
    versions.
    """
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
    """A dataset of ultrasound frames.

    A new dataset is one file: subclass this, declare the four class attributes below,
    implement :meth:`load`, and decorate with ``@datasets.register()``. No central
    file is edited, which is the point: the table that used to list the cohorts
    disagreed with the cohorts about every one of them.

    **The cache name is declared here and GATED by the manifest.**
    ``data/MANIFEST.json`` carries a ``caches`` record per cohort and condition with the
    directory the shipped numbers were computed on, and
    ``checks/check_cohort_metadata.py`` asserts the declaration below matches it.
    Declared rather than read at runtime so the value is greppable and a cohort module
    is readable on its own; gated rather than trusted because this is exactly where the
    drift was. ``UCL.cache`` said ``ucl_emb_notext`` where the manifest, the retired
    config table and ``experiments/external.py`` all say ``ucl_emb_notext_v2``, so
    ``paths.cohort_cache("UCL")``, which derives from this attribute, resolved a
    different directory than the experiment module used.
    """

    name: str = "cohort"
    """Released name, also the value of script's ``--target``, and registry key."""

    directory: str = ""
    """Directory under the data root.

    The manifest records caches but not dataset directories, so this attribute is the
    only source of truth for where a cohort's released files live and the check can
    verify it only against the filesystem. The retired ``config.COHORT_DIRECTORIES``
    was wrong for all three cohorts.
    """

    cache: str = ""
    """Embedding cache under the cache root, built from text-filled frames.

    Detected on-screen text (which names the scanner) is filled with the per-channel
    mean of the retained pixels. The raw FETAL PLANES cache is
    ``paths.RAW_FETAL_PLANES_CACHE``.

    Never the unmasked cache: ``afr_emb_unmasked`` is recorded in the manifest with status
    ``refused`` because a raw-cache default once served it silently, which is a change
    of input rather than a crash.
    """

    condition: str = "no-text"
    """The mask condition :attr:`cache` was built under; half of cache identity.

    Declared because it is not inferable from the name and is not the same for every
    cohort. FETAL PLANES, UCL and the five-country set all carry burnt-in annotation
    that names the scanner, so their caches are the text-filled ones and condition is
    ``no-text``. HC18 carries no burnt-in text at all -- measured at 0.0% contamination
    -- so there is no text-filled variant to choose and its condition is ``none``.

    The manifest keys its cache records by cohort AND condition, so a check that
    assumed ``no-text`` for everything could not find HC18's record and refused a
    correct cache.
    """

    conditions: tuple = ("none", "no-text", "sector_flat", "a_prime")
    """The mask conditions this cohort may be read under.

    Per cohort, because a condition is only available if its mask is. Two sources are
    acceptable: a segmentation the DATASET itself ships, and the OCR text detection used
    to remove burnt-in annotation. ``sector_flat`` and ``a_prime`` are built from a
    detected cone, which is derived rather than released, so a cohort with no shipped
    cone cannot offer them and says so here instead of resolving a mask that was
    inferred.

    :meth:`require_condition` is how a caller checks. Declaring the set is not the same
    as enforcing it at every call site, and the honest reading of a pass here is "this
    cohort claims to support that condition", not "a mask exists for every frame".
    """

    segmentation_suffix: str = ""
    """How a frame's dataset-provided segmentation mask is named, relative to the frame.

    Empty when the dataset ships none. A cohort that sets it is promising that the mask
    is the dataset's own, not one this project inferred: the distinction decides whether
    a result is measured against an expert annotation or against our own detector.
    """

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
        """The dataset's segmentation filename for one frame.

        Raises for a cohort that ships none, rather than returning a plausible name
        that resolves to nothing: a caller that silently found no mask would report
        an unmasked number under a masked label.
        """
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
