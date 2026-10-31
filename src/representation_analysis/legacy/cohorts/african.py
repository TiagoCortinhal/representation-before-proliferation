# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The five-country African fetal-plane cohort.

450 images from Algeria, Egypt, Ghana, Malawi and Uganda, labelled with the same plane vocabulary
as FETAL PLANES so a probe fitted in Spain applies unchanged (Sendra-Balcells et al., Sci Rep 13,
2728, 2023; Zenodo 7540448).

**The centre is a COUNTRY, not a device.** This is the trap the cohort sets, and the reason
``machine`` is missing rather than filled with the centre. The release carries no manufacturer, no
model and no serial; a country-to-device mapping was searched for and does not exist. Reading a
country column as a scanner column would turn a population shift, an operator shift and a device
shift into one number and call it the device. So ``machine`` and ``operator`` are None here and
any experiment needing either fails loudly on this cohort.

What else is absent: **no biometry of any kind** -- no masks, no landmarks, no measurements -- and
**no pixel spacing**, so nothing in the scale line of work can be run on it. The release is plane
label, patient number, country and a train flag.

Twenty-five to twenty-seven patients per centre. A per-centre estimate here is a point estimate
with a wide interval and nothing more; the underpowering is why the per-centre arm was dropped
rather than reported.

Layout, as released::

    AFRICAN_PLANES/
      African_planes_database.csv          Patient_num, Plane, Train, Center, Filename
      <Center>/<Filename>.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Cohort, Frames

CSV = "African_planes_database.csv"

PLANE_MAP = {
    "fetal brain": "brain",
    "fetal abdomen": "abdomen",
    "fetal femur": "femur",
    "fetal thorax": "thorax",
    "maternal cervix": "cervix",
    "other": "other",
}
"""Released plane names to the shared vocabulary.

Thorax and cervix map to themselves rather than to ``other``: they are real planes that this
cohort carries and the three-plane biometry subset excludes, and collapsing them into the
catch-all would make an excluded plane indistinguishable from an unlabelled one.
"""

COUNTRIES = ("Algeria", "Egypt", "Ghana", "Malawi", "Uganda")


class African(Cohort):
    name = "AFRICAN_PLANES"
    directory = "AFRICAN_PLANES"
    cache = "afr_emb_notext"
    plane_map = PLANE_MAP
    carries_device = False
    """The centre column is a country. There is no device label in this release at all."""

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
        """Globally unique patient identity.

        ``Patient_num`` restarts at 1 in every country, so using it as released would merge five
        different pregnancies into one group and leak them across a grouped split. The country is
        prefixed to make it unique.
        """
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
        """Frames and patients per country, with the power warning attached to the numbers.

        Reported alongside any per-centre result rather than in prose, because twenty-five
        patients is the kind of denominator that is easy to omit and decisive to know.
        """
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
