#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Patient-grouped fold assignment and probe configuration structures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

Erasure = Callable[[np.ndarray], np.ndarray]
TARGET_CLASSES = {
    "scanner": "scanner_classes",
    "plane": "plane_classes",
    "operator": "operator_classes",
}
NEIGHBOUR_K = 10
CHUNK = 256
CHANCE_STRIDE = 7


@dataclass(frozen=True)
class Fitted:
    """A probe fitted on one set of rows, ready to score another."""

    scaler: object | None
    model: object

    def features(self, rows: np.ndarray) -> np.ndarray:
        return rows if self.scaler is None else self.scaler.transform(rows)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        return self.model.predict(self.features(rows))

    def predict_proba(
        self, rows: np.ndarray, classes: np.ndarray | None = None
    ) -> np.ndarray:
        """Class probabilities, optionally aligned to ``classes`` column order."""
        probabilities = self.model.predict_proba(self.features(rows))
        if classes is None:
            return probabilities

        aligned = np.zeros((len(probabilities), len(classes)), dtype=float)
        position = {label: index for index, label in enumerate(classes)}
        for column, label in enumerate(self.model.classes_):
            if label in position:
                aligned[:, position[label]] = probabilities[:, column]
        return aligned


def stratified_patient_folds(
    y: np.ndarray,
    patient_id: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
    row_index: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Assign frames to folds via StratifiedGroupKFold grouped by patient."""
    from sklearn.model_selection import StratifiedGroupKFold
    from ...inputs.patients.unit import apply as apply_patient_unit

    groups, info = apply_patient_unit(patient_id, row_index=row_index)
    y_arr = np.asarray(y)
    sgkf = StratifiedGroupKFold(
        n_splits=int(n_splits), shuffle=True, random_state=int(seed)
    )
    folds = np.full(y_arr.shape[0], -1, dtype=np.int64)
    for f, (_, te) in enumerate(
        sgkf.split(np.zeros(y_arr.shape[0]), y_arr, groups)
    ):
        folds[te] = f
    return folds, info
