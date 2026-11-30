#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Classification probing, scanner shift estimation, and neighbourhood purity."""

from __future__ import annotations

import numpy as np

from ...config import Config
from .folds import CHANCE_STRIDE, CHUNK, NEIGHBOUR_K, TARGET_CLASSES, Fitted


def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Mean per-class recall."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    recalls = [
        float((prediction[truth == value] == value).mean())
        for value in np.unique(truth)
    ]
    return float(np.mean(recalls)) if recalls else float("nan")


def fit_linear(
    features: np.ndarray,
    labels: np.ndarray,
    c_val: float,
    max_iter: int,
    class_weight=None,
    rescale: bool = True,
) -> Fitted:
    """Multinomial logistic regression at configured penalty."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features) if rescale else None
    rows = features if scaler is None else scaler.transform(features)
    model = LogisticRegression(
        C=c_val, max_iter=max_iter, class_weight=class_weight
    )
    return Fitted(scaler, model.fit(rows, labels))


def fit_mlp(
    features: np.ndarray,
    labels: np.ndarray,
    hidden_layer_sizes: tuple,
    alpha: float,
    max_iter: int,
    validation_fraction: float,
    seed: int,
    rescale: bool = True,
) -> Fitted:
    """One hidden layer MLP classifier with early stopping."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features) if rescale else None
    rows = features if scaler is None else scaler.transform(features)
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=validation_fraction,
        random_state=seed,
    )
    return Fitted(scaler, model.fit(rows, labels))


def neighbours(
    rows: np.ndarray, patient: np.ndarray, k: int = NEIGHBOUR_K
) -> tuple[np.ndarray, np.ndarray]:
    """The k nearest frames of a DIFFERENT patient, and same-patient hit count."""
    rows = np.asarray(rows, dtype=np.float64)
    patient = np.asarray(patient)
    count = len(rows)
    found = np.full((count, k), -1, dtype=np.int64)
    same_patient = np.zeros(count, dtype=np.int64)
    squared = (rows ** 2).sum(axis=1)

    for start in range(0, count, CHUNK):
        stop = min(start + CHUNK, count)
        block = (
            squared[start:stop, None]
            + squared[None, :]
            - 2.0 * (rows[start:stop] @ rows.T)
        )
        for offset in range(stop - start):
            index = start + offset
            distance = block[offset]
            distance[index] = np.inf
            order = np.argpartition(distance, min(k, len(distance) - 1))[:k]
            order = order[np.argsort(distance[order])]
            same_patient[index] = int((patient[order] == patient[index]).sum())

            eligible = patient != patient[index]
            eligible[index] = False
            masked = np.where(eligible, distance, np.inf)
            take = np.argpartition(masked, min(k, len(masked) - 1))[:k]
            found[index] = take[np.argsort(masked[take])]
    return found, same_patient


def vote_neighbours(found: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Majority label among neighbours with deterministic tie-break."""
    labels, coded = np.unique(values, return_inverse=True)
    tally = np.zeros((len(found), len(labels)), dtype=np.int64)
    np.add.at(tally, (np.arange(len(found))[:, None], coded[found]), 1)
    return labels[tally.argmax(axis=1)]
