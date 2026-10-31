# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The five-country African fetal-plane cohort.

450 images from Algeria, Egypt, Ghana, Malawi and Uganda, labelled with the FETAL PLANES plane
vocabulary (Sendra-Balcells et al., Sci Rep 13, 2728, 2023; Zenodo 7540448).

The centre is a country. The release has no device, operator, biometry or pixel spacing, so
``machine`` and ``operator`` are None. Each centre has 25 to 27 patients.

Layout, as released::

    AFRICAN_PLANES/
      African_planes_database.csv          Patient_num, Plane, Train, Center, Filename
      <Center>/<Filename>.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Cohort, Frames, datasets

CSV = "African_planes_database.csv"

PLANE_MAP = {
    "fetal brain": "brain",
    "fetal abdomen": "abdomen",
    "fetal femur": "femur",
    "fetal thorax": "thorax",
    "maternal cervix": "cervix",
    "other": "other",
}
"""Released plane names to the shared vocabulary, keeping thorax and cervix apart from ``other``."""


@datasets.register()
class African(Cohort):
    name = "AFRICAN_PLANES"
    directory = "AFRICAN_PLANES"
    cache = "afr_emb_notext"
    plane_map = PLANE_MAP
    carries_device = False
    """The centre column is a country. There is no device label."""

    def _table(self) -> pd.DataFrame:
        path = self.root / CSV
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found; download Zenodo record 7540448 before using this cohort"
            )
        table = pd.read_csv(path)
        table.columns = [column.strip() for column in table.columns]
        table["path"] = [
            self.root / centre / f"{name}.png"
            for centre, name in zip(table["Center"], table["Filename"])
        ]
        present = table["path"].map(lambda p: p.exists())
        return table[present].sort_values(["Center", "Filename"]).reset_index(drop=True)

    @staticmethod
    def _patients(table: pd.DataFrame) -> np.ndarray:
        """Patient IDs prefixed with the country, since ``Patient_num`` restarts per country."""
        return np.array(
            [
                f"{centre}_{int(number):03d}"
                for centre, number in zip(table["Center"], table["Patient_num"])
            ]
        )

    def load(self) -> Frames:
        table = self._table()
        return Frames(
            paths=list(table["path"]),
            patient=self._patients(table),
            plane=self._map_planes(table["Plane"].str.strip().str.lower()),
            centre=table["Center"].to_numpy(),
            extra={"train": table["Train"].to_numpy()},
        )

    def per_centre_counts(self) -> dict[str, dict]:
        """Frame, patient and plane counts per country."""
        frames = self.load()
        counts = {}
        for centre in sorted(set(frames.centre)):
            keep = frames.centre == centre
            counts[str(centre)] = {
                "n_frames": int(keep.sum()),
                "n_patients": int(np.unique(frames.patient[keep]).size),
                "planes": {
                    plane: int((frames.plane[keep] == plane).sum())
                    for plane in sorted(set(frames.plane[keep]))
                },
            }
        return counts
