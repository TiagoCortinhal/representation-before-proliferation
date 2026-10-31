# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Linear probes shared by every experiment.

The configuration is fixed: full dimension, no whitening, standardisation fitted inside each
fold and C = 0.1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PLANE_CHANCE, MACHINE_CHANCE = 1.0 / 6.0, 1.0 / 3.0
"""Balanced-accuracy chance for six planes and three named machines (catch-all excluded)."""


def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Mean per-class recall."""
    classes = np.unique(truth)
    recalls = [float((prediction[truth == c] == c).mean()) for c in classes if (truth == c).any()]
    return float(np.mean(recalls)) if recalls else float("nan")


def corrected(value: float, chance: float = PLANE_CHANCE) -> float:
    """Balanced accuracy rescaled so chance is 0 and a perfect probe is 1."""
    return (value - chance) / (1.0 - chance)


@dataclass(frozen=True)
class FittedProbe:
    """Scaler, optional PCA and model fitted on one training set."""

    scaler: StandardScaler
    reducer: PCA | None
    model: LogisticRegression

    def transform(self, features: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(features)
        return scaled if self.reducer is None else self.reducer.transform(scaled)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict(self.transform(features))

    def predict_proba(self, features: np.ndarray, classes: np.ndarray | None = None) -> np.ndarray:
        """Class probabilities, optionally in the column order of ``classes``.

        Classes absent from the training fold get zero columns.
        """
        probabilities = self.model.predict_proba(self.transform(features))
        if classes is None:
            return probabilities

        aligned = np.zeros((len(probabilities), len(classes)), dtype=float)
        position = {label: index for index, label in enumerate(classes)}
        for column, label in enumerate(self.model.classes_):
            if label in position:
                aligned[:, position[label]] = probabilities[:, column]
        return aligned


@dataclass(frozen=True)
class GroupedProbe:
    """Multinomial logistic probe with a fixed configuration.

    ``width=None`` uses the full dimension. Other widths are ablations.

    ``svd_solver`` is passed to :class:`~sklearn.decomposition.PCA` and **defaults to sklearn's
    own default**, deliberately. It is an explicit argument rather than a fixed ``"full"`` because
    the published values were produced with the default and fixing it here would move them; the
    MIDL runs pass ``"full"`` at the call site instead. See the ``svd_solver`` section of
    VERIFICATION.md for the measured size of the difference.

    Note that with ``width=None`` no PCA is constructed at all, so ``svd_solver`` is inert. Every
    call site in this repository currently passes ``width=None``, which is why making the solver
    explicit moves no number anywhere: the argument exists so that the first ablation to pass a
    width does not silently inherit ``randomized``.
    """

    width: int | None = None
    whiten: bool = False
    penalty: float = 0.1
    max_iter: int = 2000
    seed: int = 0
    svd_solver: str = "auto"

    def fit(self, features: np.ndarray, labels: np.ndarray) -> FittedProbe:
        scaler = StandardScaler().fit(features)
        scaled = scaler.transform(features)

        reducer = None
        if self.width is not None and self.width < scaled.shape[1]:
            reducer = PCA(n_components=self.width, whiten=self.whiten, random_state=self.seed,
                          svd_solver=self.svd_solver).fit(
                scaled
            )
            scaled = reducer.transform(scaled)

        model = LogisticRegression(
            C=self.penalty, max_iter=self.max_iter, multi_class="multinomial"
        ).fit(scaled, labels)
        return FittedProbe(scaler, reducer, model)

    def out_of_fold(
        self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray, folds: int = 5
    ) -> np.ndarray:
        """Out-of-fold predictions with whole patients held out."""
        unique = np.unique(groups)
        splits = min(folds, len(unique))
        prediction = np.empty_like(labels)
        for fold in range(splits):
            held = np.isin(groups, unique[fold::splits])
            if held.all() or not held.any():
                continue
            fitted = self.fit(features[~held], labels[~held])
            prediction[held] = fitted.predict(features[held])
        return prediction

    @property
    def label(self) -> str:
        width = "full" if self.width is None else str(self.width)
        return f"logreg(width={width}, whiten={self.whiten}, C={self.penalty})"
