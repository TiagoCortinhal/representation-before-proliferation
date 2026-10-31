# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What every cohort must provide, so an experiment never learns which one it has.

The audit spans cohorts that agree on almost nothing: different plane vocabularies, different
acquisition metadata, some with pixel spacing and some without, some with a patient identifier and
some with only a file name. A ``Cohort`` is the narrow surface they do share.

Two rules the interface enforces rather than documents. A cohort must name its grouping variable,
because every estimate here is grouped by patient and a cohort that cannot group is a cohort that
cannot be scored honestly. And acquisition metadata is optional and typed as missing, never as a
placeholder value, so an experiment that needs the scanner fails loudly on a cohort without one
instead of silently comparing against a constant.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PLANES = ("brain", "abdomen", "femur")
"""The three planes every cohort is mapped onto. Cohort-specific names are translated on load."""


def as_labels(column):
    """Text columns as fixed-width unicode, so a cache is readable by any numpy.

    A pandas string column arrives as ``dtype=object``, and ``np.savez`` can only store an object
    array by pickling it. The pickle names the numpy version that wrote it, so a cache written by
    the GPU container (numpy 2) cannot be read by the analysis environment (numpy 1) at all. A
    ``<U`` array has a native binary format and crosses that boundary unchanged. Numeric columns
    and ``None`` are returned untouched.
    """
    if column is None:
        return None
    column = np.asarray(column)
    return column.astype(str) if column.dtype == object else column


@dataclass(frozen=True)
class Frames:
    """One cohort's frames, as aligned arrays in a fixed order.

    The order is the contract: an embedding cache is stored row-for-row against it, so anything
    that changes the order invalidates every cache built from it.
    """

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
    """The columns holding names rather than numbers; stored as text, never as objects."""

    def __post_init__(self) -> None:
        """Every text column, including ``extra``, as storable text.

        ``LABEL_FIELDS`` was covered from the start; ``extra`` was not, so a cohort carrying an
        extra text column produced a Frames whose ``.npz`` could only be written by pickling -- the
        exact hazard ``as_labels`` exists to prevent, on the one path that bypassed it.
        """
        for name in self.LABEL_FIELDS:
            object.__setattr__(self, name, as_labels(getattr(self, name)))
        if self.extra:
            object.__setattr__(
                self, "extra", {key: as_labels(value) for key, value in self.extra.items()}
            )

    def reindex(self, order) -> Frames:
        """The same frames in a different order, with every aligned column moved with them.

        Exists because the order is the contract and a cohort can expose more than one
        deterministic order. Adding an encoder to an existing cache in the wrong one yields a
        cache of the right length, holding the right files, whose every row belongs to a different
        image than the labels say -- and nothing downstream can detect it. Measured here: FETAL
        PLANES' two orders agree on 32.4% of 12,400 positions and the African cohort's label file
        agrees with its loader on 0 of 450.
        """
        import numpy as _np

        order = _np.asarray(order, dtype=int)
        if len(order) != len(self.paths) or len(_np.unique(order)) != len(order):
            raise ValueError(
                "a reindex must be a permutation of all %d frames, got %d indices "
                "with %d distinct" % (len(self.paths), len(order), len(_np.unique(order)))
            )
        moved = {
            name: (None if getattr(self, name) is None else _np.asarray(getattr(self, name))[order])
            for name in ("patient", "plane", "subplane", "machine", "operator", "centre", "spacing")
        }
        return Frames(
            paths=[self.paths[i] for i in order],
            extra={k: _np.asarray(v)[order] for k, v in self.extra.items()},
            **moved,
        )

    def __len__(self) -> int:
        return len(self.paths)

    def require(self, *fields: str) -> None:
        """Fail loudly when an experiment needs metadata this cohort does not carry."""
        missing = [name for name in fields if getattr(self, name, None) is None]
        if missing:
            raise ValueError(
                f"this cohort has no {', '.join(missing)}; " "the experiment cannot be run on it"
            )

    def mask(self, **equals) -> np.ndarray:
        """Boolean mask over frames matching every given field value."""
        keep = np.ones(len(self), dtype=bool)
        for name, value in equals.items():
            column = getattr(self, name, None)
            if column is None:
                raise ValueError(f"cannot filter on {name}: this cohort does not carry it")
            keep &= column == value
        return keep

    def select(self, keep: np.ndarray) -> Frames:
        """The same cohort restricted to a subset, with every column kept aligned."""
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
    """A dataset of ultrasound frames with a known acquisition context.

    One record per dataset. The four class attributes below are everything the rest of the package
    needs to know about a cohort that is not in its ``load``: what it is called, where it unpacks,
    which cache its embeddings live in, and how its plane names translate. Adding a dataset is
    therefore this module plus one line in ``cohorts/__init__.py``.

    ``directory`` and ``cache`` used to be two literal dicts in :mod:`acquisition_audit.paths`,
    which put a cohort's facts in two files with nothing shipped keeping them in step -- the same
    shape that let a model carry one pretraining objective in the registry and another in the
    stitching tables.
    """

    name: str = "cohort"
    """The released name, and the key every script's ``--target`` takes."""

    directory: str = ""
    """The directory this cohort unpacks into under the data root, as the release ships it."""

    cache: str = ""
    """The embedding cache under the cache root. **The text-filled one, always.**

    FETAL PLANES prints the scanner's own name into the image -- legible by OCR in 97.2% of Voluson
    S10 frames and 92.5% of E6 -- so every number in the paper is computed on frames whose detected
    burned-in text has been filled with the per-channel mean of the retained pixels. The raw cache
    is reachable only by name, as ``paths.RAW_FETAL_PLANES_CACHE``.

    The defaults used to be the raw caches, and that is not a stylistic point. A regeneration that
    passed no ``--cache`` produced a complete, plausible, internally consistent set of numbers on
    raw frames that disagreed with the paper by up to 0.027 in a stitching cell, with nothing
    failing and nothing warning. Measured for the other two cohorts rather than inferred: on the
    raw default the UCL arm gave a mean external accuracy of 0.835799 against the shipped 0.866651,
    and turned "16 of 16 models show a site decrease" -- a printed sentence and a Table 1C count --
    into 14 of 16. On ``ucl_emb_notext_v2`` the same command reproduces 0.866651 and 16 of 16
    exactly. The African arm moves from 0.689533 to 0.690242 against a shipped 0.690308; all three
    print 0.690, and which notext generation produced the stored file is still open.

    A default that silently answers a different question is worse than no default.
    """

    plane_map: dict[str, str] = {}
    """This cohort's plane names, mapped to the shared vocabulary. Unmapped becomes ``other``."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    @abstractmethod
    def load(self) -> Frames:
        """Every usable frame, in a deterministic order."""

    def biometry_planes(self) -> Frames:
        """Only the three planes shared across cohorts."""
        frames = self.load()
        return frames.select(np.isin(frames.plane, PLANES))

    def _map_planes(self, values: pd.Series) -> np.ndarray:
        """Translate cohort-specific plane names, marking anything unmapped as ``other``."""
        return values.map(lambda v: self.plane_map.get(str(v), "other")).to_numpy()

    def describe(self) -> dict:
        """Counts a reader needs before trusting any number drawn from this cohort."""
        frames = self.load()
        summary = {
            "cohort": self.name,
            "n_frames": len(frames),
            "n_patients": int(np.unique(frames.patient).size),
            "planes": {p: int((frames.plane == p).sum()) for p in sorted(set(frames.plane))},
        }
        for field_name in ("machine", "operator", "centre"):
            column = getattr(frames, field_name)
            if column is not None:
                summary[field_name] = {
                    str(v): int((column == v).sum()) for v in sorted(set(column))
                }
        summary["has_spacing"] = frames.spacing is not None
        return summary
