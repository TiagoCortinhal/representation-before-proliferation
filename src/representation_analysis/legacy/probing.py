# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The probe every experiment scores through, defined once.

A probe that differs between experiments makes their numbers incomparable, and the paper's
argument is comparative throughout. So the width, the whitening, the penalty and the scaler live
here, and an experiment chooses a configuration rather than writing one.

The configuration is not innocuous. Earlier rounds found that a PCA step chosen once for the whole
paper changed an unseen-machine number by more than any arm did, so the default here is the one
nested selection actually picks: full dimension, no whitening, per-fold standardisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

PLANE_CHANCE, MACHINE_CHANCE = 1.0 / 6.0, 1.0 / 3.0
"""Balanced-accuracy chance for the two label spaces: six planes, three named machines.

Declared in five scripts before this, each as its own ``1.0 / 6.0, 1.0 / 3.0``. The catch-all
machine is excluded by :func:`acquisition_audit.spaces.restricted`, which is why the machine chance
is a third and not a quarter -- a constant whose value depends on another module's filter is one to
write once.
"""


def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Mean per-class recall, so an imbalanced plane distribution cannot flatter a probe."""
    classes = np.unique(truth)
    recalls = [float((prediction[truth == c] == c).mean()) for c in classes if (truth == c).any()]
    return float(np.mean(recalls)) if recalls else float("nan")


def corrected(value: float, chance: float = PLANE_CHANCE) -> float:
    """Balanced accuracy rescaled so chance reads 0 and a perfect probe reads 1.

    Reported beside the raw value throughout, never instead of it: the correction divides by
    ``1 - chance``, so it magnifies a difference between two arms by 1.2 for planes and 1.5 for
    machines, and the two label spaces are not comparable without it.
    """
    return (value - chance) / (1.0 - chance)


@dataclass(frozen=True)
class FittedProbe:
    """A probe fitted on one training set, ready to score another."""

    scaler: StandardScaler
    reducer: PCA | None
    model: LogisticRegression

    def transform(self, features: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(features)
        return scaled if self.reducer is None else self.reducer.transform(scaled)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict(self.transform(features))

    def predict_proba(self, features: np.ndarray, classes: np.ndarray | None = None) -> np.ndarray:
        """Class probabilities, optionally aligned to a declared class order.

        Averaging probabilities across probes requires the columns to mean the same thing, and
        ``LogisticRegression`` only carries the classes its own training fold contained. A fold
        missing a class silently produces a narrower matrix, so averaging without aligning would
        add column 3 of one model to column 4 of another. Passing the full class list returns a
        matrix in that order with zeros for classes this probe never saw.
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
    """A multinomial logistic probe with a fixed, declared configuration.

    ``width`` of ``None`` means full dimension, which is what nested selection picks and what the
    paper now quotes. Anything else is a deliberate ablation and should be labelled as one.
    """

    width: int | None = None
    whiten: bool = False
    penalty: float = 0.1
    max_iter: int = 2000
    seed: int = 0

    def fit(self, features: np.ndarray, labels: np.ndarray) -> FittedProbe:
        scaler = StandardScaler().fit(features)
        scaled = scaler.transform(features)

        reducer = None
        if self.width is not None and self.width < scaled.shape[1]:
            reducer = PCA(n_components=self.width, whiten=self.whiten, random_state=self.seed).fit(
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
        """Predictions for every row, each made by a probe that never saw that row's patient.

        The only honest way to quote an in-distribution number beside an unseen-machine one. A
        probe fitted and scored on the same rows reports its own capacity, and the comparison the
        paper makes is between two generalisation numbers, not between capacity and generalisation.
        """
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


@dataclass
class GroupedRidge:
    """The regression counterpart, for the biometry readouts.

    Plane and machine are classes and every biometric is a continuous quantity, so the two need
    different estimators. What they must NOT differ in is the protocol: whole patients held out,
    the scaler fitted inside the fold, one configuration for every cohort. Keeping both here is
    what makes UCL's millimetre readouts comparable at all.
    """

    penalty: float = 10.0
    folds: int = 5

    def fit(self, features: np.ndarray, target: np.ndarray) -> FittedProbe:
        scaler = StandardScaler().fit(features)
        model = Ridge(alpha=self.penalty).fit(scaler.transform(features), target)
        return FittedProbe(scaler, None, model)

    def out_of_fold(
        self, features: np.ndarray, target: np.ndarray, groups: np.ndarray
    ) -> np.ndarray:
        """Predictions for every row from a model that never saw that row's patient.

        Returns NaN throughout when there are too few groups to split, rather than falling back to
        a row-wise split. A row-wise split would put the same pregnancy on both sides and score
        memorisation, which reads as a strong result rather than as a broken one.
        """
        target = np.asarray(target, dtype=float)
        unique = np.unique(groups)
        splits = min(self.folds, len(unique))
        if splits < 2 or len(target) < splits:
            return np.full_like(target, np.nan)

        prediction = np.zeros_like(target)
        for fold in range(splits):
            held = np.isin(groups, unique[fold::splits])
            if held.all() or not held.any():
                continue
            fitted = self.fit(features[~held], target[~held])
            prediction[held] = fitted.predict(features[held])
        return prediction

    def r2(self, features: np.ndarray, target: np.ndarray, groups: np.ndarray) -> float:
        """Out-of-fold R^2 with whole patients held out."""
        target = np.asarray(target, dtype=float)
        prediction = self.out_of_fold(features, target, groups)
        if not np.isfinite(prediction).all():
            return float("nan")
        residual = float(((target - prediction) ** 2).sum())
        total = float(((target - target.mean()) ** 2).sum())
        return 1.0 - residual / total if total else float("nan")

    @property
    def label(self) -> str:
        return f"ridge(alpha={self.penalty}, grouped {self.folds}-fold)"


C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
"""The regularisation grid a nested selector searches."""


@dataclass(frozen=True)
class NestedProbe:
    """A probe that chooses C on an inner patient split rather than being told it.

    The paper states C = 0.1 and prints one row computed at C = 0.01, because a leak-free nested
    selector picks the smaller value. Quoting one number as a robustness check on the other needs
    the selector itself, not a second fixed value: the point of the check is that nobody chose.

    ``selections`` is a list so the frozen dataclass can still record what was picked; appending to
    it does not rebind a field.
    """

    width: int | None = None
    whiten: bool = False
    max_iter: int = 2000
    seed: int = 0
    grid: tuple = C_GRID
    inner_folds: int = 3
    selections: list = field(default_factory=list)

    def _at(self, penalty: float) -> GroupedProbe:
        return GroupedProbe(
            width=self.width,
            whiten=self.whiten,
            penalty=penalty,
            max_iter=self.max_iter,
            seed=self.seed,
        )

    def fit(self, features: np.ndarray, labels: np.ndarray) -> FittedProbe:
        rng = np.random.default_rng(self.seed)
        inner = rng.permutation(len(labels))[: max(1, len(labels) // self.inner_folds)]
        mask = np.zeros(len(labels), bool)
        mask[inner] = True
        best, best_score = self.grid[0], -np.inf
        for penalty in self.grid:
            fitted = self._at(penalty).fit(features[~mask], labels[~mask])
            score = balanced_accuracy(labels[mask], fitted.predict(features[mask]))
            if score > best_score:
                best_score, best = score, penalty
        self.selections.append(float(best))
        return self._at(best).fit(features, labels)

    def out_of_fold(
        self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray, folds: int = 5
    ) -> np.ndarray:
        unique = np.unique(groups)
        splits = min(folds, len(unique))
        prediction = np.empty_like(labels)
        for fold in range(splits):
            held = np.isin(groups, unique[fold::splits])
            if held.all() or not held.any():
                continue
            prediction[held] = self.fit(features[~held], labels[~held]).predict(features[held])
        return prediction

    @property
    def label(self) -> str:
        width = "full" if self.width is None else str(self.width)
        return f"logreg(width={width}, whiten={self.whiten}, C=nested{list(self.grid)})"
