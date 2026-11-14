# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Sub-plane, scanner and patient labels for FETAL PLANES brain frames (Section 4.2).

This is a label view, not a ``Cohort``, and reads no images. The 342
``US_Machine == "Other"`` frames are dropped, leaving a three-way scanner probe
(chance 1/3). Scanner-by-sub-plane cells below a minimum image count are dropped from
probes and held-out tests but kept in the counts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..datasets.fetal_planes import FetalPlanes
from .fp_labels import load_fp_labels

SUBPLANES = ("trans-thalamic", "trans-cerebellum", "trans-ventricular")
"""Brain sub-planes, in release order."""

CATCH_ALL = "Other"
"""``US_Machine`` value that is a catch-all, not a device."""


@dataclass(frozen=True)
class SubplaneCells:
    """Images and patients per scanner-by-sub-plane cell, and cells below min_cell."""

    per_cell: dict[str, dict[str, int]]
    min_cell: int
    cells_dropped: list[str] = field(default_factory=list)

    note = (
        "a dropped cell removes that scanner-by-sub-plane combination from the "
        "probes and the held-out tests, never from the counts above"
    )

    def to_json(self) -> dict:
        return {**asdict(self), "note": self.note}


@dataclass(frozen=True)
class BrainSubplanes:
    """Full-length sub-plane, scanner and patient arrays with their provenance.

    Build with :meth:`from_labels`. Exclusions are returned as masks.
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
        """Read columns from the label file, sub-plane falling back to the cohort."""
        stored, provenance = load_fp_labels(cache, labels, fallback_cache)
        subplane, source = cls._resolve_subplane(stored, cohort_root)
        names = [str(value) for value in stored["mach_names"]]
        return cls(
            subplane=subplane,
            machine=np.asarray(
                [names[code] for code in stored["machine"].astype(int)]
            ),
            patient=np.asarray(stored["patient"]).astype(str),
            provenance={"labels": provenance, "subplane_from": source},
        )

    @staticmethod
    def _resolve_subplane(
        stored: dict, cohort_root: Path | str | None
    ) -> tuple[np.ndarray, str]:
        if "subplane" in stored:
            return np.asarray(stored["subplane"]).astype(str), "fp_labels"
        if "brain" in stored:
            # Codes index SUBPLANES; -1 marks frames outside the three sub-planes.
            codes = np.asarray(stored["brain"]).astype(int)
            if codes.max() >= len(SUBPLANES) or codes.min() < -1:
                raise SystemExit(
                    "unexpected brain codes %s" % sorted(set(codes.tolist()))
                )
            names = np.array(list(SUBPLANES) + ["other"])
            return (
                names[np.where(codes >= 0, codes, len(SUBPLANES))],
                "fp_labels brain codes",
            )
        if cohort_root is None:
            raise SystemExit(
                "the label file carries no sub-plane column and no cohort root was "
                "given"
            )
        frames = FetalPlanes(str(cohort_root)).cache_order()
        if frames.subplane is None:
            raise SystemExit(
                "neither the label file nor the cohort carries a sub-plane column"
            )
        if len(frames.subplane) != len(stored["plane"]):
            raise SystemExit(
                "the cohort has %d frames and the labels %d rows; the two orders "
                "disagree and the sub-plane cannot be aligned"
                % (len(frames.subplane), len(stored["plane"]))
            )
        return (
            np.asarray(frames.subplane).astype(str),
            "FetalPlanes.cache_order (the label file carried no sub-plane column)",
        )

    @property
    def brain_rows(self) -> np.ndarray:
        """Rows in one of the three sub-planes and on a named scanner."""
        return np.isin(self.subplane, SUBPLANES) & (self.machine != CATCH_ALL)

    def cells(self, rows: np.ndarray, min_cell: int) -> SubplaneCells:
        """Per-cell image and patient counts over rows, and cells below min_cell."""
        subplane, machine, patient = (
            self.subplane[rows],
            self.machine[rows],
            self.patient[rows],
        )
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
        return SubplaneCells(
            per_cell=per_cell, min_cell=min_cell, cells_dropped=dropped
        )

    def keep_full_cells(self, dropped: list[str]) -> np.ndarray:
        """Mask excluding the rows of the dropped cells."""
        keep = np.ones(self.subplane.shape, dtype=bool)
        for key in dropped:
            scanner, level = (part.strip() for part in key.split("|"))
            keep &= ~((self.machine == scanner) & (self.subplane == level))
        return keep

    def restricted(
        self, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sub-plane, scanner and patient under a mask."""
        return self.subplane[rows], self.machine[rows], self.patient[rows]
