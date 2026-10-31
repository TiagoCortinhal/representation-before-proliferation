# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The UCL subset of the multicentre fetal biometry benchmark.

University College London Hospital, 424 images across head, abdomen and femur, acquired on GE
Voluson and released CC BY 4.0 (doi 10.5522/04/30819911).

What it is NOT. The README advertises 51 pregnancies, but ``SubjectID`` is empty in every row of
every CSV, so 51 is not recoverable from the release; the filename prefix gives 47 distinct
subjects and that is what grouping uses. And UCL is single-vendor GE Voluson, as are FETAL PLANES
(Voluson E6/S10, plus Aloka) -- so a transfer to UCL changes the CENTRE
and the population, never the vendor. Anything written about it must say site, not scanner.

Forty-seven subjects is small. It supports a point estimate and a wide interval; it does not
support a population claim, and nothing here should be written as one.

Layout, as released::

    FetalBiometry-Multicentre-Landmarks-2026/
      annotations/UCL/{Head,Abdomen,Femur}.csv     plus _Train/_Test and a px_to_mm/ copy
      images/UCL/{Head,Abdomen,Femur}/<image_name>
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import Cohort, Frames

ANATOMIES = {"Head": "brain", "Abdomen": "abdomen", "Femur": "femur"}
"""Release folder name to the plane vocabulary the rest of the package uses."""

LANDMARKS: dict[str, dict[str, tuple[str, str]]] = {
    "Head": {"BPD": ("bpd_1", "bpd_2"), "OFD": ("ofd_1", "ofd_2")},
    "Abdomen": {"TAD": ("tad_1", "tad_2"), "APAD": ("apad_1", "apad_2")},
    "Femur": {"FL": ("fl_1", "fl_2")},
}
"""Which landmark pair spans each readout. Five readouts over three anatomies."""

SUBJECT_COLUMNS = ("SubjectID", "Patient")
"""The subject column is named differently per anatomy, and is empty in the released CSVs."""

PLAUSIBLE_MM: dict[str, tuple[float, float]] = {
    "BPD": (20.0, 110.0),
    "OFD": (25.0, 140.0),
    "TAD": (20.0, 130.0),
    "APAD": (20.0, 130.0),
    "FL": (10.0, 90.0),
}
"""Physiological bounds each readout must fall inside, in millimetres.

Three abdominal images carry a ``px_to_mm_rate`` near 0.017 against a cohort median of 0.147, an
order of magnitude out, and they convert to 5 mm abdominal diameters. A 5 mm abdomen does not
exist at any gestational age these are measured at, so the rate is wrong rather than the fetus
small. They are dropped and counted -- three bad scales would otherwise dominate a ridge fitted on
ninety-nine points, and the millimetre arm is exactly where that would land.

The bounds are deliberately generous: they are a broken-value gate, not a clinical filter.
"""


class UCL(Cohort):
    name = "UCL"
    directory = "MULTICENTRE_FETAL_BIOMETRY/FetalBiometry-Multicentre-Landmarks-2026"
    cache = "ucl_emb_notext_v2"
    """``_v2`` is not a version of the code. ``scripts/verify_caches.py`` has carried
    both UCL notext generations as separate caches since round 8; the second is the one
    the shipped result was computed on, and naming it here is what makes that checkable
    instead of remembered."""
    plane_map = {key.lower(): value for key, value in ANATOMIES.items()}

    def __init__(self, root: Path | str) -> None:
        super().__init__(root)
        self.annotations = self.root / "annotations" / "UCL"
        self.images = self.root / "images" / "UCL"

    def _table(self) -> pd.DataFrame:
        """One row per annotated image, with its anatomy and resolved image path."""
        blocks = []
        for anatomy in ANATOMIES:
            path = self.annotations / f"{anatomy}.csv"
            if not path.exists():
                continue
            table = pd.read_csv(path)
            table["anatomy"] = anatomy
            table["path"] = [self.images / anatomy / name for name in table["image_name"]]
            blocks.append(table)
        if not blocks:
            raise FileNotFoundError(
                f"no UCL annotation CSVs under {self.annotations}; download the archive from "
                "the UCL Research Data Repository first"
            )
        return (
            pd.concat(blocks, ignore_index=True)
            .sort_values(["anatomy", "image_name"])
            .reset_index(drop=True)
        )

    @staticmethod
    def _subjects(table: pd.DataFrame) -> np.ndarray:
        """Subject identity, from the released column when it carries anything, else the filename.

        Checking for VALUES rather than for the column: ``SubjectID`` is present and entirely
        empty, so a presence test silently groups every image under NaN and destroys the grouping
        the whole analysis depends on.
        """
        for column in SUBJECT_COLUMNS:
            if column in table.columns and table[column].notna().any():
                filled = table[column]
                if filled.notna().all():
                    return filled.astype(str).to_numpy()
        return table["image_name"].str.extract(r"^(\d+)")[0].to_numpy()

    def load(self) -> Frames:
        table = self._table()
        return Frames(
            paths=list(table["path"]),
            patient=self._subjects(table),
            plane=self._map_planes(table["anatomy"].str.lower()),
            machine=np.array(["GE Voluson"] * len(table)),
            centre=np.array(["UCLH"] * len(table)),
            spacing=table["px_to_mm_rate"].to_numpy(dtype=float),
            extra={
                "anatomy": table["anatomy"].to_numpy(),
                "split": table.get("Split", pd.Series([""] * len(table))).to_numpy(),
            },
        )

    def readouts(self) -> dict[str, dict]:
        """Each biometry readout in PIXELS, beside the spacing that converts it to millimetres.

        Returned in pixels on purpose. The dissociation the paper reports is between an apparent
        size, which an encoder can read off the image, and a physical size, which it cannot
        without the scale -- so the two must stay separate until the experiment combines them.
        """
        table = self._table()
        found = {}
        for anatomy, pairs in LANDMARKS.items():
            block = table[table["anatomy"] == anatomy]
            for readout, (first, second) in pairs.items():
                measured = self._readout(block, anatomy, readout, first, second)
                if measured is not None:
                    found[readout] = measured
        return found

    def _readout(
        self, block: pd.DataFrame, anatomy: str, readout: str, first: str, second: str
    ) -> dict | None:
        """One landmark distance, in pixels and in millimetres, with the rows it had to drop.

        ``None`` when the table has no columns for this landmark pair, which is how a cohort
        release that annotates only some anatomies is handled -- the readout is absent rather than
        present and empty, so a caller counting readouts counts the ones that exist.
        """
        columns = [f"{first}_x", f"{first}_y", f"{second}_x", f"{second}_y"]
        if not all(column in block.columns for column in columns):
            return None

        points = block[columns].to_numpy(dtype=float)
        pixels = np.hypot(points[:, 0] - points[:, 2], points[:, 1] - points[:, 3])
        spacing = block["px_to_mm_rate"].to_numpy(dtype=float)
        millimetres = pixels * spacing

        has_scale = np.isfinite(pixels) & np.isfinite(spacing) & (spacing > 0)
        low, high = PLAUSIBLE_MM[readout]
        plausible = (millimetres >= low) & (millimetres <= high)
        usable = has_scale & plausible

        return {
            "anatomy": anatomy,
            # Every UCL readout is a landmark distance, so one power of the scale. Declared
            # rather than assumed, so the same dose-response code can score UCL,
            # where the head area carries two.
            "scale_exponent": 1,
            "paths": [path for path, keep in zip(block["path"], usable) if keep],
            "patient": self._subjects(block)[usable],
            "pixels": pixels[usable],
            "spacing": spacing[usable],
            "millimetres": millimetres[usable],
            "n_dropped_without_spacing": int((~has_scale).sum()),
            "n_dropped_implausible": int((has_scale & ~plausible).sum()),
            "plausible_range_mm": [low, high],
        }
