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

from .config import CATCH_ALL, Config

CONDITIONS = ("none", "no-text", "sector_flat", "a_prime")


@dataclass(frozen=True)
class Cohort:
    """One cohort's labels, restricted, plus the mask into the cache that produced them."""

    name: str
    keep: np.ndarray
    machine: np.ndarray
    plane: np.ndarray
    operator: np.ndarray
    patient: np.ndarray
    train: np.ndarray
    machine_names: list
    plane_names: list
    operator_names: list
    cells: np.ndarray
    categories: list
    category_counts: dict
    include_catch_all: bool
    min_cell: int

    @property
    def n_frames(self) -> int:
        return int(self.keep.sum())

    @property
    def n_stored(self) -> int:
        return int(len(self.keep))

    @property
    def n_categories(self) -> int:
        return len(self.categories)

    @property
    def scanner(self) -> np.ndarray:
        """Machine names rather than codes, which is what every report prints."""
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
                "category_min_cell": self.min_cell}


class FrameSource:
    """Loads cohorts, caches and masks, under one named condition."""

    def __init__(self, config: Config | None = None, condition: str = "no-text"):
        if condition not in CONDITIONS:
            raise KeyError("condition %r is not one of %s" % (condition, list(CONDITIONS)))
        self.config = config or Config()
        self.condition = condition

    # ---- labels --------------------------------------------------------------------------------

    def cohort(self, name: str = "FETAL_PLANES", include_catch_all: bool = False,
               min_cell: int | None = None, labels_path: Path | None = None) -> Cohort:
        """The label file, restricted to the paper's cohort unless the catch-all is asked for."""
        min_cell = self.config.probes.min_cell if min_cell is None else min_cell
        path = labels_path or (self.config.paths.cohort_cache(name).parent
                               / "fp_emb" / "fp_labels.npz")
        stored = np.load(path, allow_pickle=True)
        machine_names = [str(s) for s in stored["mach_names"]]
        plane_names = [str(s) for s in stored["plane_names"]]
        machine = stored["machine"].astype(int)
        keep = (np.ones(len(machine), dtype=bool) if include_catch_all
                else machine != machine_names.index(CATCH_ALL))

        machine = machine[keep]
        plane = stored["plane"][keep]
        cells = np.array(["%s|%s" % (machine_names[m], plane_names[p])
                          for m, p in zip(machine, plane)])
        counts = {c: int((cells == c).sum()) for c in np.unique(cells)}
        return Cohort(
            name=name, keep=keep, machine=machine, plane=plane,
            operator=stored["operator"][keep], patient=stored["patient"][keep],
            train=stored["train"][keep], machine_names=machine_names,
            plane_names=plane_names, operator_names=[str(x) for x in stored["op_names"]],
            cells=cells, categories=sorted(c for c, n in counts.items() if n >= min_cell),
            category_counts=counts, include_catch_all=bool(include_catch_all),
            min_cell=int(min_cell))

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
        from .cohorts.fetal_planes import FetalPlanes

        frames = FetalPlanes(str(root)).cache_order()
        return [str(path) for path in np.asarray(frames.paths)[keep]]

    def embedding(self, name: str, cohort: Cohort, cache: Path | None = None,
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

    def masks(self, masks_root: Path, cohort_name: str = "FETAL_PLANES"):
        """The cone and text mask store, from the copy of the reader INSIDE this package.

        It used to import ``detector_masks_local``, a loose file that was never in the
        repository: the module passed its equivalence check while importing something a fresh
        clone does not have, because the check never opened an image. Verified and runnable are
        different claims, and only the second one survives being handed to somebody else.
        """
        from .experiments.detector_masks import MaskStore

        return MaskStore(masks_root, cohort_name)

    @staticmethod
    def frame_index(listing, cohort_name: str = "FETAL_PLANES") -> dict:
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

        from .experiments.detector_masks import masking_transform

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
