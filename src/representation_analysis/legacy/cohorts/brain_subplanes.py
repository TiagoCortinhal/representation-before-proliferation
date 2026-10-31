# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The three brain sub-planes of FETAL PLANES, as a cohort view with its own exclusions.

Section 4.2. The sub-plane question asks whether an encoder separates anatomy at a finer grain
than it separates scanners, and it is asked on brain images only, because sub-plane is the one
column in any released fetal cohort that subdivides a single anatomical plane.

This is a **view** over FETAL PLANES rather than a ``Cohort``: it enumerates no files and reads no
images. It resolves three aligned label columns, applies the two exclusions the comparison needs,
and reports where each column came from. The measurements that read it live in the experiments
modules; nothing here computes an accuracy.

**Two exclusions, and why each is not optional.**

``US_Machine == "Other"`` is a catch-all bucket, not a device. Section 2 drops its 342 frames from
every probe and held-out test. A first run of the sub-plane analysis omitted that filter and
produced twelve scanner-by-sub-plane cells over FOUR scanner classes, making the scanner probe a
four-way problem at chance 1/4 where the paper's is three-way at chance 1/3. Those numbers were
internally consistent and comparable with nothing the paper prints, which is the worse failure.

Cells below a minimum image count are then dropped whole. A cell with a handful of images
contributes a fold that is noise, and leaving it in lets the scanner-by-sub-plane design claim
coverage it does not have. Dropping removes the combination from the probes and the held-out tests
and never from the reported counts, so the exclusion stays visible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..fp_labels import load_fp_labels
from .fetal_planes import FetalPlanes

SUBPLANES = ("trans-thalamic", "trans-cerebellum", "trans-ventricular")
"""The three sub-planes of the brain plane, in the order the release names them."""

CATCH_ALL = "Other"
"""The ``US_Machine`` value that is a bucket rather than a device."""


@dataclass(frozen=True)
class SubplaneCells:
    """Images and patients per scanner-by-sub-plane cell, and which cells fell below the floor."""

    per_cell: dict[str, dict[str, int]]
    min_cell: int
    cells_dropped: list[str] = field(default_factory=list)

    note = (
        "a dropped cell removes that scanner-by-sub-plane combination from the probes and the "
        "held-out tests, never from the counts above"
    )

    def to_json(self) -> dict:
        return {**asdict(self), "note": self.note}


@dataclass(frozen=True)
class BrainSubplanes:
    """Sub-plane, scanner and patient as aligned arrays, with the provenance of each.

    Construct with :meth:`from_labels`, which resolves the sub-plane column and records which
    route it came from. The arrays are full length: the exclusions are returned as masks rather
    than applied in place, so a caller can report counts before and after dropping.
    """

    subplane: np.ndarray
    machine: np.ndarray
    patient: np.ndarray
    provenance: dict

    @classmethod
    def from_labels(
        cls,
        cache: Path,
        labels: Path | None,
        fallback_cache: Path,
        cohort_root: Path | str | None = None,
    ) -> BrainSubplanes:
        """Resolve the three columns, preferring the label file and falling back to the cohort.

        ``load_fp_labels`` runs first because it verifies the borrow. Its arrays carry the
        sub-plane in every cache written since the column was added; where they do not, the
        cohort's ``cache_order()`` is the documented fallback and the provenance says so, so a
        reader never has to work out which route ran.
        """
        stored, provenance = load_fp_labels(cache, labels, fallback_cache)
        subplane, source = cls._resolve_subplane(stored, cohort_root)
        names = [str(value) for value in stored["mach_names"]]
        return cls(
            subplane=subplane,
            machine=np.asarray([names[code] for code in stored["machine"].astype(int)]),
            patient=np.asarray(stored["patient"]).astype(str),
            provenance={"labels": provenance.as_json(), "subplane_from": source},
        )

    @staticmethod
    def _resolve_subplane(stored: dict, cohort_root: Path | str | None) -> tuple[np.ndarray, str]:
        """The sub-plane column, from the label file if it has one and the cohort otherwise."""
        if "subplane" in stored:
            return np.asarray(stored["subplane"]).astype(str), "fp_labels"
        if cohort_root is None:
            raise SystemExit(
                "the label file carries no sub-plane column and no cohort root was given"
            )
        frames = FetalPlanes(str(cohort_root)).cache_order()
        if frames.subplane is None:
            raise SystemExit("neither the label file nor the cohort carries a sub-plane column")
        if len(frames.subplane) != len(stored["plane"]):
            raise SystemExit(
                "the cohort has %d frames and the labels %d rows; the two orders disagree and "
                "the sub-plane cannot be aligned" % (len(frames.subplane), len(stored["plane"]))
            )
        return (
            np.asarray(frames.subplane).astype(str),
            "FetalPlanes.cache_order (the label file carried no sub-plane column)",
        )

    @property
    def brain_rows(self) -> np.ndarray:
        """Rows that are one of the three sub-planes AND on a named scanner."""
        return np.isin(self.subplane, SUBPLANES) & (self.machine != CATCH_ALL)

    def cells(self, rows: np.ndarray, min_cell: int) -> SubplaneCells:
        """Per-cell image and patient counts over ``rows``, and the cells below ``min_cell``."""
        subplane, machine, patient = self.subplane[rows], self.machine[rows], self.patient[rows]
        per_cell, dropped = {}, []
        for scanner in sorted(set(machine.tolist())):
            for level in SUBPLANES:
                inside = (machine == scanner) & (subplane == level)
                images = int(inside.sum())
                key = "%s | %s" % (scanner, level)
                per_cell[key] = {
                    "images": images,
                    "patients": int(np.unique(patient[inside]).size),
                }
                if images < min_cell:
                    dropped.append(key)
        return SubplaneCells(per_cell=per_cell, min_cell=min_cell, cells_dropped=dropped)

    def keep_full_cells(self, dropped: list[str]) -> np.ndarray:
        """Mask excluding the rows of every cell that fell below the floor."""
        keep = np.ones(self.subplane.shape, dtype=bool)
        for key in dropped:
            scanner, level = (part.strip() for part in key.split("|"))
            keep &= ~((self.machine == scanner) & (self.subplane == level))
        return keep

    def restricted(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The three columns under a mask, in the order the measurements take them."""
        return self.subplane[rows], self.machine[rows], self.patient[rows]
