# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""The five-country African fetal-plane cohort.

450 images from Algeria, Egypt, Ghana, Malawi and Uganda, labelled with the FETAL PLANES
plane vocabulary (Sendra-Balcells et al., Sci Rep 13, 2728, 2023; Zenodo 7540448).

The centre is a country. The release has no device, operator, biometry or pixel spacing,
so ``machine`` and ``operator`` are None. Each centre has 25 to 27 patients.

Layout, as released::

    AFRICAN_PLANES/
      African_planes_database.csv      Patient_num, Plane, Train, Center, Filename
      <Center>/<Filename>.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Cohort, Frames, datasets

CSV = "African_planes_database.csv"

PLANE_MAP = {
    "fetal brain": "brain",
    "fetal abdomen": "abdomen",
    "fetal femur": "femur",
    "fetal thorax": "thorax",
    "maternal cervix": "cervix",
    "other": "other",
}
"""Released plane names to the shared vocabulary, keeping thorax and cervix apart
from other."""


@datasets.register()
class African(Cohort):
    name = "AFRICAN_PLANES"
    directory = "AFRICAN_PLANES"
    cache = "afr_emb"
    plane_map = PLANE_MAP
    carries_device = False
    """The centre column is a country. There is no device label."""

    def _table(self) -> pd.DataFrame:
        path = self.root / CSV
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; check dataset directory")
        table = pd.read_csv(path)
        table.columns = [c.strip() for c in table.columns]
        return table.sort_values(["Center", "Filename"]).reset_index(drop=True)

    def load(self) -> Frames:
        table = self._table()
        paths = [
            self.root / row["Center"] / f"{row['Filename']}.png"
            for _, row in table.iterrows()
        ]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} of {len(paths)} frames missing under {self.root}"
            )
        return Frames(
            paths=paths,
            patient=table["Patient_num"].astype(str).to_numpy(),
            plane=self._map_planes(table["Plane"]),
            centre=table["Center"].astype(str).to_numpy(),
            extra={"train": table["Train"].to_numpy()},
        )

    def centre_counts(self) -> pd.Series:
        """Patients per centre."""
        table = self._table()
        return table.groupby("Center")["Patient_num"].nunique()
