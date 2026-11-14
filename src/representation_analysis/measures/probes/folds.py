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


def load_p3_oof(
    cohort_label: str,
    target: str = "plane",
    oof_dir: str | None = None,
) -> dict:
    """Load saved P3 out-of-fold predictions and log-probabilities."""
    from ...config import Config

    root = (
        Path(oof_dir)
        if oof_dir is not None
        else (Config().paths.results / "oof")
    )
    safe = cohort_label.replace("/", "__")
    p = root / f"p3_{safe}_{target}.npz"
    if not p.exists():
        raise FileNotFoundError(f"P3 OOF archive not found: {p}")
    z = np.load(p, allow_pickle=False)
    classes = [str(c) for c in z["classes"]]
    encoders = [str(e) for e in z["encoders"]]
    out = {
        "rows": np.asarray(z["rows"], dtype=np.int64),
        "frame_id": np.asarray(z["frame_id"]).astype(str),
        "patient_id": np.asarray(z["patient_id"]).astype(str),
        "y_true": np.asarray(z["y_true"], dtype=np.int64),
        "y_true_label": np.asarray(z["y_true_label"]).astype(str),
        "classes": classes,
        "fold": np.asarray(z["fold"], dtype=np.int64),
        "encoders": encoders,
        "linear": {},
        "knn": {},
    }
    for enc in encoders:
        out["linear"][enc] = {
            "y_pred": np.asarray(z[f"lin_pred__{enc}"], dtype=np.int64),
            "log_prob": np.asarray(z[f"lin_logp__{enc}"], dtype=np.float64),
            "correct": (
                np.asarray(z[f"lin_pred__{enc}"], dtype=np.int64)
                == out["y_true"]
            ),
        }
        if f"knn_pred__{enc}" in z.files:
            out["knn"][enc] = {
                "y_pred": np.asarray(z[f"knn_pred__{enc}"], dtype=np.int64),
                "prob": np.asarray(z[f"knn_prob__{enc}"], dtype=np.float64),
                "correct": (
                    np.asarray(z[f"knn_pred__{enc}"], dtype=np.int64)
                    == out["y_true"]
                ),
            }
    return out
