#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Ridge regression probing for continuous biometric readouts."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from .folds import Fitted


def fit_ridge(
    features: np.ndarray, target: np.ndarray, alpha: float
) -> Fitted:
    """Ridge regression with scaler fitted inside the fold."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features)
    model = Ridge(alpha=alpha).fit(scaler.transform(features), target)
    return Fitted(scaler, model)


def out_of_fold_ridge(
    features: np.ndarray,
    target: np.ndarray,
    patient: np.ndarray,
    folds_masks: Sequence[np.ndarray],
    alpha: float,
    max_folds: int = 5,
) -> np.ndarray:
    """One prediction per row from a ridge that never saw that row's patient."""
    target = np.asarray(target, dtype=float)
    unique = np.unique(patient)
    splits = min(max_folds, len(unique))
    if splits < 2 or len(target) < splits:
        return np.full_like(target, np.nan)

    prediction = np.zeros_like(target)
    for mask in folds_masks:
        fitted = fit_ridge(features[~mask], target[~mask], alpha)
        prediction[mask] = fitted.predict(features[mask])
    return prediction


def r2_score(
    features: np.ndarray,
    target: np.ndarray,
    patient: np.ndarray,
    folds_masks: Sequence[np.ndarray],
    alpha: float,
    max_folds: int = 5,
) -> float:
    """Out-of-fold R-squared with whole patients held out."""
    target = np.asarray(target, dtype=float)
    prediction = out_of_fold_ridge(
        features, target, patient, folds_masks, alpha, max_folds
    )
    if not np.isfinite(prediction).all():
        return float("nan")
    residual = float(((target - prediction) ** 2).sum())
    total = float(((target - target.mean()) ** 2).sum())
    return 1.0 - residual / total if total else float("nan")
