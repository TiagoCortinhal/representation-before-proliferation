# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The frames, their labels, their masks, and the restriction every analysis starts from.

One class rather than the five modules and two duplicated helpers this replaces. The duplication
was not cosmetic: ``restricted`` existed twice with different defaults, so whether the catch-all
machine was in a cohort depended on which script's copy a caller had imported.

**The catch-all.** ``US_Machine == "Other"`` is a bucket, not a device. Its frames would add a
fourth class to a three-class scanner probe and would sit in the training fold of every
leave-one-machine-out split, so probes drop them. Counts over the whole cohort keep them. The
default here is to drop, and a caller that wants all 12,400 frames says so.

**Alignment.** ``keep`` is in the cache's coordinates and is the only array that is: every other
array a :class:`Cohort` returns is already restricted. A space loaded with the same ``keep`` and a
label array from the same load are aligned by construction, which is the invariant that the five
separate loaders kept breaking.

**Mask conditions.** A frame is read under exactly one condition, and the condition is part of the
result's identity rather than a flag someone remembers to record:

    none         the frame as stored
    no-text      the burnt-in annotation filled with the per-channel mean; the paper's input
    sector_flat  every pixel outside the cone set to one cohort-wide constant
    a_prime      the recipient's cone intersected with its donors' cones, text removed

``a_prime`` is the only one whose keep mask cannot be classified by scanner: measured balanced
accuracy 0.3228 against a chance of 0.333, where the text mask alone gives 0.9953 and the cone
0.5594. That is why it is the control the spatial work conditions on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import CATCH_ALL, Config

CONDITIONS = ("none", "no-text", "sector_flat", "a_prime")


@dataclass(frozen=True)
class CohortLabels:
    """One cohort's labels, restricted, plus the mask into the cache that produced them.

    Named ``Cohort`` until this stage, which collided with :class:`cohorts.base.Cohort` -- a
    dataset that knows how to read its own files. Two different classes under one name, one
    reachable as ``representation_analysis.Cohort`` and the other as
    ``representation_analysis.cohorts.Cohort``, is a trap for exactly the person this refactor is
    for: someone adding a dataset. This one is the LABELS, aligned to an embedding cache.

    The acquisition columns are optional. FETAL PLANES carries machine, operator and the train
    split; UCL is single-vendor and carries none of them; the five-country set has countries and
    no device. An analysis that needs one asks through :meth:`require`, which names what is
    missing and which cohort is missing it.
    """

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

    # Acquisition metadata, absent in cohorts that do not record it. Declared after the required
    # fields because a dataclass cannot take a defaulted field before a bare one; every caller
    # constructs this by keyword, so the order carries no meaning beyond that rule.
    machine: np.ndarray | None = None
    operator: np.ndarray | None = None
    train: np.ndarray | None = None
    machine_names: list | None = None
    operator_names: list | None = None
    spacing: np.ndarray | None = None
    centre: np.ndarray | None = None
    subplane: np.ndarray | None = None
    extra: dict | None = None

    OPTIONAL = ("machine", "operator", "train", "machine_names", "operator_names")
    """The columns a cohort may legitimately not have."""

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
        """Raise unless every named column is present, naming the cohort and what is missing.

        The counterpart of :meth:`cohorts.base.Frames.require`, and the reason the acquisition
        columns may be ``None`` at all. An analysis that needs the scanner says so and gets one
        error naming this cohort; without it the absence surfaces as ``TypeError: 'NoneType' is
        not subscriptable`` from inside a probe, several frames into a run.
        """
        missing = [name for name in fields if getattr(self, name, None) is None]
        if missing:
            raise ValueError(
                "cohort %s does not carry %s, so this analysis cannot run on it. Present: %s"
                % (self.name, ", ".join(missing),
                   ", ".join(n for n in self.OPTIONAL if self.has(n)) or "none of the optional "
                   "columns"))

    @property
    def scanner(self) -> np.ndarray:
        """Machine names rather than codes, which is what every report prints."""
        self.require("machine", "machine_names")
        return np.array([self.machine_names[m] for m in self.machine])

    @property
    def plane_label(self) -> np.ndarray:
        return np.array([self.plane_names[p] for p in self.plane])

    def envelope(self) -> dict:
        """The block every result file carries, so a number states the cohort it is on."""
        return {"cohort": self.name, "n_frames": self.n_frames,
                "n_categories": self.n_categories,
                "n_patients": int(len(np.unique(self.patient))),
                "include_catch_all": self.include_catch_all,
                "category_min_cell": self.min_cell,
                "columns": [name for name in self.OPTIONAL if self.has(name)]}


class FrameSource:
    """Loads cohorts, caches and masks, under one named condition."""

    def __init__(self, config: Config | None = None, condition: str = "no-text"):
        if condition not in CONDITIONS:
            raise KeyError("condition %r is not one of %s" % (condition, list(CONDITIONS)))
        self.config = config or Config()
        self.condition = condition

    # ---- labels --------------------------------------------------------------------------------

    def cohort(self, name: str, include_catch_all: bool = False,
               min_cell: int | None = None, labels_path: Path | None = None) -> CohortLabels:
        """One cohort's labels, restricted, through that cohort's own label source.

        ``name`` has NO default. It carried ``"FETAL_PLANES"``, which is the defect class that
        produced wrong indices on the external cohorts: a parameter whose default silently
        substitutes a value the caller did not intend. No call site relied on it, so removing it
        costs nothing and makes the substitution impossible rather than merely visible.

        Dispatched rather than hard-coded. This method used to resolve every cohort's labels to
        FETAL PLANES' ``fp_labels.npz`` whatever ``name`` said, so asking for another cohort
        returned FETAL PLANES labels wearing the other cohort's name. The dispatch is in
        :func:`cohorts.labels.source_for`, and a cohort with no registered source gets the
        generic frames-derived one, so a new dataset works as soon as its ``Cohort`` exists.

        Deferred import: ``cohorts.labels`` imports :class:`CohortLabels` from this module, so
        importing it at module scope here would close a cycle.
        """
        from ..cohorts.labels import source_for

        min_cell = self.config.probes.min_cell if min_cell is None else min_cell
        return source_for(name, self.config).load(
            include_catch_all=include_catch_all, min_cell=int(min_cell), labels_path=labels_path)

    # ---- cached embeddings ---------------------------------------------------------------------

    @staticmethod
    def available(cache: Path, wanted: list) -> list:
        """The requested encoders whose vectors are actually in this cache."""
        return [name for name in wanted if (Path(cache) / ("E_%s.npy" % name)).exists()]

    @staticmethod
    def restricted(labels: dict, include_catch_all: bool = False) -> np.ndarray:
        """Mask of frames on a NAMED machine, from an already-loaded label dict.

        :meth:`cohort` is the way in for anything that wants a cohort; this exists for the scripts
        that read ``fp_labels`` directly and need the same restriction without building one. It is
        the same rule and deliberately the same default, which is the whole reason it is a method
        here and not a module function: ``restricted`` previously existed twice with DIFFERENT
        defaults, so whether the catch-all machine was in a cohort depended on which copy a script
        had imported, and both spellings looked correct at the call site.

        ``include_catch_all=True`` keeps all 12,400 frames; the default drops the bucket.
        """
        machine = np.asarray(labels["machine"]).astype(int)
        if include_catch_all:
            return np.ones(len(machine), dtype=bool)
        names = [str(name) for name in labels["mach_names"]]
        return machine != names.index(CATCH_ALL)

    @staticmethod
    def frame_paths(root: Path, keep: np.ndarray) -> list:
        """Kept frame paths in CACHE order, so they line up with the cached embedding rows.

        Cache order, not directory order: the embeddings were written in the order
        ``FetalPlanes.cache_order`` produced, and a listing sorted any other way would pair each
        vector with a different frame while staying the right length.
        """
        from ..cohorts.fetal_planes import FetalPlanes

        frames = FetalPlanes(str(root)).cache_order()
        return [str(path) for path in np.asarray(frames.paths)[keep]]

    def embedding(self, name: str, cohort: CohortLabels, cache: Path | None = None,
                  rows: np.ndarray | None = None) -> np.ndarray:
        """One encoder's vectors for this cohort's kept frames, unmodified.

        No centring and no whitening: that is :class:`ReleaseSpace`'s job, and doing it here would
        mean a caller could not tell which space a matrix was in.
        """
        root = Path(cache) if cache is not None else self.config.paths.cohort_cache(cohort.name)
        block = np.load(root / ("E_%s.npy" % name))
        if len(block) == cohort.n_stored:
            block = block[cohort.keep]
        elif len(block) != cohort.n_frames:
            raise ValueError("%s has %d rows; the cohort has %d kept of %d stored"
                             % (name, len(block), cohort.n_frames, cohort.n_stored))
        return block if rows is None else block[rows]

    # ---- frames and masks ------------------------------------------------------------------------

    def masks(self, masks_root: Path, cohort_name: str):
        """The cone and text mask store, from the copy of the reader INSIDE this package.

        ``cohort_name`` has NO default. It defaulted to ``"FETAL_PLANES"`` and twelve scripts
        called this with no cohort at all, so a run against another cohort silently read FETAL
        PLANES' masks: the recorded consequence is wrong indices externally, 32 failed HC18 dense
        cells and three failed external twin jobs. Nothing about that failure is visible at the
        call site, which is why the default is gone rather than logged.

        It used to import ``detector_masks_local``, a loose file that was never in the
        repository: the module passed its equivalence check while importing something a fresh
        clone does not have, because the check never opened an image. Verified and runnable are
        different claims, and only the second one survives being handed to somebody else.
        """
        from ..experiments.frames.detector_masks import MaskStore

        return MaskStore(masks_root, cohort_name)

    @staticmethod
    def frame_index(listing, cohort_name: str) -> dict:
        """Path to mask index, out of the frame listing the mask build wrote.

        The map is NOT derivable from the store: shards are keyed by the frame's index in the
        build's own order, and that order lives only in this listing. Deriving it from a sorted
        glob instead would bind frames to the wrong masks wherever the two orders disagree, with
        no error at any point.
        """
        import json

        return {str(row["path"]): int(row["index"])
                for row in json.loads(Path(listing).read_text())
                if row["cohort"] == cohort_name}

    def frame(self, path: str, store, index_of: dict, fill: float | None = None,
              key: str | None = None) -> np.ndarray:
        """One frame as the encoder sees it under this source's condition.

        ``key`` separates WHERE the bytes are from WHICH frame this is. The frame list records
        absolute paths on the machine the cohort was built on, and the masks are keyed by those
        paths; a copy of the data elsewhere has the same frames at different paths. Passing the
        original path as ``key`` while reading from the local one keeps each frame bound to its
        own mask. Rekeying the mask store instead would decouple a frame from the mask that was
        built for it, silently and in a way no later check could see.
        """
        from PIL import Image

        from ..experiments.frames.detector_masks import masking_transform

        key = str(key if key is not None else path)
        picture = Image.open(path).convert("RGB")
        if self.condition == "none":
            return np.asarray(picture, dtype=np.float32)
        array = np.asarray(masking_transform(store, index_of, "no-text")(picture, key),
                           dtype=np.float32)
        if self.condition == "no-text":
            return array
        if fill is None:
            raise ValueError("%s needs the cohort-wide fill constant" % self.condition)
        cone = store[index_of[key]].cone
        if self.condition == "sector_flat":
            array[~cone] = fill
            return array
        raise NotImplementedError("a_prime needs its donor assignment; use SpatialAnalysis")

    def shared_fill(self, paths, store, index_of: dict, every: int = 40, keys=None) -> float:
        """The one in-cone mean that every flattening condition fills with.

        Sampled over every ``every``-th frame and shared across frames and scanners, so the fill
        value itself carries no scanner information.
        """
        from PIL import Image

        total, seen = 0.0, 0
        lookup = list(keys) if keys is not None else [str(p) for p in paths]
        for row in range(0, len(paths), every):
            array = np.asarray(Image.open(paths[row]).convert("RGB"), dtype=np.float64)
            cone = store[index_of[lookup[row]]].cone
            total += float(array[cone].sum())
            seen += int(cone.sum()) * array.shape[2]
        return total / max(seen, 1)
