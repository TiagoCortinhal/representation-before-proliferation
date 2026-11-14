# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Cohort loading and category coding mixin for concept geometry."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np

from ...measures import ReleaseSpace
from .concept_structures import (
    CategorySpace,
    EXTERNAL_MIN_CELL,
    EXTERNAL_WIDTH,
    NO_CATEGORY,
)

if TYPE_CHECKING:
    from ...inputs import CohortLabels


class ConceptCohortsMixin:
    """Cohort builders and representation reduction for category geometry."""

    def _coded(self, cells: np.ndarray, categories: list) -> np.ndarray:
        """Map categorical cells to integer indices or NO_CATEGORY."""
        index = {name: pos for pos, name in enumerate(categories)}
        return np.array(
            [index.get(cell, NO_CATEGORY) for cell in cells], dtype=np.int64
        )

    def _reduced(
        self,
        name: str,
        block: np.ndarray,
        width: int,
        rows: np.ndarray | None,
    ) -> np.ndarray:
        """One encoder's whitened components decomposed on active rows."""
        space = ReleaseSpace(self.config, width=width, prescale=self.prescale)
        return space.build(name, block, rows).matrix(whitened=True)

    def fetal_planes(
        self,
        cohort: CohortLabels,
        cache: Path,
        baselines: Path | None = None,
        rows: np.ndarray | None = None,
        width: int | None = None,
        encoders: list | None = None,
    ) -> CategorySpace:
        """Scanner-by-plane categories for the FETAL PLANES cohort."""
        width = self.probes.width if width is None else width
        cache = Path(cache)
        code = self._coded(cohort.cells, cohort.categories)
        patient = np.asarray(cohort.patient)
        if rows is not None:
            code, patient = code[rows], patient[rows]

        if encoders is None:
            encoders = sorted(path.name[2:-4] for path in cache.glob("E_*.npy"))
        spaces = {}
        for name in encoders:
            block = np.load(cache / f"E_{name}.npy")
            spaces[name] = self._reduced(name, block[cohort.keep], width, rows)

        pixels, untrained = [], []
        if baselines is not None:
            baselines = Path(baselines)
            if (baselines / "pixels32.npy").exists():
                pixels.append("downsampled_images")
                spaces["downsampled_images"] = self._reduced(
                    "downsampled_images",
                    np.load(baselines / "pixels32.npy"),
                    width,
                    rows,
                )
            for path in sorted((baselines / "rand").glob("E_*.npy")):
                name = f"random_{path.stem[2:]}"
                untrained.append(name)
                spaces[name] = self._reduced(name, np.load(path), width, rows)

        categories = list(cohort.categories)
        counts = np.array(
            [float((code == pos).sum()) for pos in range(len(categories))]
        )
        acq = np.array([name.split("|")[0] for name in categories], dtype=object)
        plane = np.array([name.split("|")[1] for name in categories], dtype=object)

        return CategorySpace(
            spaces=spaces,
            encoders=list(encoders),
            pixels=pixels,
            untrained=untrained,
            code=code,
            patient=patient,
            categories=categories,
            counts=counts,
            acquisition=acq,
            plane=plane,
            acquisition_factor="scanner",
            note=(
                "FETAL PLANES cohort: space decomposed on kept rows; cells below "
                "minimum threshold enter no centroid."
            ),
        )

    def african(
        self,
        cache: Path,
        width: int = EXTERNAL_WIDTH,
        min_cell: int = EXTERNAL_MIN_CELL,
        rows: np.ndarray | None = None,
        encoders: list | None = None,
    ) -> CategorySpace:
        """External cohort where acquisition factor is clinical centre."""
        cache = Path(cache)
        with np.load(cache / "frames.npz", allow_pickle=True) as stored:
            plane_vals = np.array([str(v) for v in stored["plane"]])
            patient_vals = np.array([str(v) for v in stored["patient"]])
            centre_vals = np.array([str(v) for v in stored["centre"]])

        cells = np.array(
            [f"{one}|{other}" for one, other in zip(centre_vals, plane_vals)]
        )
        categories = sorted(
            cell
            for cell in np.unique(cells)
            if (cells == cell).sum() >= min_cell
        )
        code = self._coded(cells, categories)
        if rows is not None:
            code = code[rows]
            patient_vals = patient_vals[rows]

        if encoders is None:
            encoders = sorted(path.name[2:-4] for path in cache.glob("E_*.npy"))
        spaces = {
            name: self._reduced(
                name, np.load(cache / f"E_{name}.npy"), width, rows
            )
            for name in encoders
        }
        counts = np.array(
            [float((code == pos).sum()) for pos in range(len(categories))]
        )
        acq = np.array([name.split("|")[0] for name in categories], dtype=object)
        plane_arr = np.array(
            [name.split("|")[1] for name in categories], dtype=object
        )

        return CategorySpace(
            spaces=spaces,
            encoders=list(encoders),
            pixels=[],
            untrained=[],
            code=code,
            patient=patient_vals,
            categories=categories,
            counts=counts,
            acquisition=acq,
            plane=plane_arr,
            acquisition_factor="centre",
            note="External multi-centre cohort.",
        )
