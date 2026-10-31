# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The UCL subset of the multicentre fetal biometry release, used as an external site.

University College London Hospital, 424 images across head, abdomen and femur, acquired on GE
Voluson and released CC BY 4.0 (doi 10.5522/04/30819911).

``SubjectID`` is empty in every CSV row, so subjects are taken from the filename prefix. This
gives 47 subjects, against 51 pregnancies in the release README. A transfer from FETAL PLANES
(Voluson E6/S10 and Aloka) to UCL changes site and population more than vendor.

Layout, as released::

    FetalBiometry-Multicentre-Landmarks-2026/
      annotations/UCL/{Head,Abdomen,Femur}.csv     plus _Train/_Test and a px_to_mm/ copy
      images/UCL/{Head,Abdomen,Femur}/<image_name>
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import Cohort, Frames, datasets

ANATOMIES = {"Head": "brain", "Abdomen": "abdomen", "Femur": "femur"}
"""Release folder name to the shared plane vocabulary."""

SUBJECT_COLUMNS = ("SubjectID", "Patient")
"""Subject column names per anatomy, empty in the released CSVs."""


@datasets.register()
class UCL(Cohort):
    name = "UCL"
    directory = "MULTICENTRE_FETAL_BIOMETRY/FetalBiometry-Multicentre-Landmarks-2026"
    cache = "ucl_emb_notext_v2"
    """Two UCL no-text cache generations exist and the shipped result was computed
    on the second. Was ``ucl_emb_notext`` here, which is the FIRST, while the
    manifest and ``experiments/external.py`` both name the second -- so a script
    resolving through ``paths.cohort_cache`` read a different directory than the
    experiment module did. Gated by ``checks/check_cohort_metadata.py``."""
    plane_map = {key.lower(): value for key, value in ANATOMIES.items()}

    def __init__(self, root: Path | str) -> None:
        super().__init__(root)
        self.annotations = self.root / "annotations" / "UCL"
        self.images = self.root / "images" / "UCL"

    def _table(self) -> pd.DataFrame:
        """One row per annotated image, with anatomy and image path."""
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
        """Subject IDs from a filled subject column, else from the filename prefix."""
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
