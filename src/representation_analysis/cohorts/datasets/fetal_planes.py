# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""FETAL PLANES, the main audited cohort.

Vall d'Hebron and Sant Joan de Deu, Barcelona: 12,400 images of 1,792 patients, with
machine and operator per image and a sub-plane label on brain frames. Operators are
almost nested in machines (Op. 1 and Op. 2 only on Voluson E6, Op. 3 only on Aloka),
and the one operator label spanning machines, ``Other``, is a pool with no
biometry-plane frames on Aloka. ``crossing`` measures both.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..base import Cohort, Frames, datasets

POOLED_OPERATOR = "Other"
"""Operator label for a pool of people."""


@datasets.register()
class FetalPlanes(Cohort):
    name = "FETAL_PLANES"
    directory = "FETAL_PLANES_ZENODO"
    cache = "fp_emb"
    plane_map = {
        "Fetal brain": "brain",
        "Fetal abdomen": "abdomen",
        "Fetal femur": "femur",
    }
    subplane_map = {
        "Trans-thalamic": "trans-thalamic",
        "Trans-cerebellum": "trans-cerebellum",
        "Trans-ventricular": "trans-ventricular",
    }

    def __init__(self, root: Path | str, csv: Path | str | None = None) -> None:
        super().__init__(root)
        self.csv = Path(csv) if csv else self.root / "FETAL_PLANES_DB_data.csv"
        self.images = self.root / "Images"

    def metadata(self) -> pd.DataFrame:
        """Release CSV sorted by image name."""
        table = pd.read_csv(self.csv, sep=";")
        table.columns = [c.strip() for c in table.columns]
        return table.sort_values("Image_name").reset_index(drop=True)

    def load(self) -> Frames:
        table = self.metadata()
        return Frames(
            paths=[self.images / f"{name}.png" for name in table["Image_name"]],
            patient=table["Patient_num"].to_numpy(),
            plane=self._map_planes(table["Plane"]),
            subplane=table["Brain_plane"]
            .map(lambda v: self.subplane_map.get(str(v), "other"))
            .to_numpy(),
            machine=table["US_Machine"].to_numpy(),
            operator=table["Operator"].to_numpy(),
        )

    def cache_order(self) -> Frames:
        """Frames in cache order: raw CSV order with missing files dropped.

        ``load`` sorts by image name instead. Code reading a cache must use this order.
        """
        table = pd.read_csv(self.csv, sep=";")
        table.columns = [c.strip() for c in table.columns]
        table["__path"] = [
            self.images / f"{name}.png"
            for name in table["Image_name"].astype(str).str.strip()
        ]
        table = table[[p.exists() for p in table["__path"]]].reset_index(drop=True)
        return Frames(
            paths=list(table["__path"]),
            patient=table["Patient_num"].astype(int).to_numpy(),
            plane=self._map_planes(table["Plane"]),
            subplane=table["Brain_plane"]
            .map(lambda v: self.subplane_map.get(str(v), "other"))
            .to_numpy(),
            machine=table["US_Machine"].astype(str).str.strip().to_numpy(),
            operator=table["Operator"].astype(str).str.strip().to_numpy(),
        )

    def crossing(self) -> dict:
        """Counts showing how far patients, machines and operators are from crossed."""
        table = self.metadata()
        per_patient = table.groupby("Patient_num")
        machines = per_patient["US_Machine"].nunique()
        operators = per_patient["Operator"].nunique()

        shared_plane = 0
        multi_machines = machines[machines > 1].index
        for _, block in table[table["Patient_num"].isin(multi_machines)].groupby(
            "Patient_num"
        ):
            by_machine = block.groupby("US_Machine")["Plane"].apply(set)
            if len(by_machine) > 1 and set.intersection(*by_machine):
                shared_plane += 1

        pooled = table[table["Operator"] == POOLED_OPERATOR]
        biometry = pooled[pooled["Plane"].isin(self.plane_map)]
        return {
            "n_patients": int(table["Patient_num"].nunique()),
            "patients_on_multiple_machines": int((machines > 1).sum()),
            "patients_on_multiple_operators": int((operators > 1).sum()),
            "patients_with_same_plane_on_two_machines": shared_plane,
            "operator_by_machine_images": pd.crosstab(
                table["Operator"], table["US_Machine"]
            ).to_dict(),
            "pooled_operator_biometry_images_by_machine": biometry["US_Machine"]
            .value_counts()
            .to_dict(),
            "pooled_operator_biometry_patients_by_machine": biometry.groupby(
                "US_Machine"
            )["Patient_num"]
            .nunique()
            .to_dict(),
        }

    def pooled_operator(self) -> Frames:
        """Frames of the pooled operator."""
        frames = self.load()
        frames.require("operator")
        return frames.select(frames.operator == POOLED_OPERATOR)
