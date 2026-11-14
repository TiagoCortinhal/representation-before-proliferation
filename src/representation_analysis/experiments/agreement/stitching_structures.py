# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Data structures and mapping primitives for model stitching experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ...config import Probes

ALPHAS = (0.1, 1.0, 10.0, 100.0)
"""The ridge grid for matrix and geometry, selected per fold and pair."""

MAP_ALPHA = 1.0
"""The property stitch ridge, fixed rather than selected."""

PROBE_MAX_ITER = 300
"""The stitching plane probe iteration cap."""

TEST_FRACTION = 0.3
"""The property stitch held-out share of patients, not of frames."""

NEIGHBOURS = 10
CHUNK = 512
"""Queries per distance block."""

GROUPED_BY = ("architecture", "objective", "domain")
"""The three ways the paper splits pairs (fields on encoder record)."""


@dataclass(frozen=True)
class Fold:
    """One patient-grouped split. Train and test share no patient."""

    index: int
    train: np.ndarray
    test: np.ndarray


@dataclass
class RidgeMap:
    """Linear map from one whitened space to another, fitted without labels."""

    alpha: float
    model: object

    @classmethod
    def fit(
        cls,
        source: np.ndarray,
        target: np.ndarray,
        alphas: Sequence[float] = ALPHAS,
    ) -> RidgeMap:
        """Fit RidgeCV map across candidate alphas."""
        from sklearn.linear_model import RidgeCV

        model = RidgeCV(alphas=list(alphas)).fit(source, target)
        return cls(float(model.alpha_), model)

    @classmethod
    def at(
        cls,
        source: np.ndarray,
        target: np.ndarray,
        alpha: float = MAP_ALPHA,
    ) -> RidgeMap:
        """Map at a stated alpha, for readouts sharing one map."""
        from sklearn.linear_model import Ridge

        return cls(float(alpha), Ridge(alpha=alpha).fit(source, target))

    def apply(self, source: np.ndarray) -> np.ndarray:
        """Push source features through the fitted linear map."""
        return self.model.predict(source)

    def reconstruction(self, source: np.ndarray, target: np.ndarray) -> float:
        """R-squared of the map on rows it was not fitted on."""
        predicted = self.apply(source)
        residual = ((target - predicted) ** 2).sum()
        total = ((target - target.mean(axis=0)) ** 2).sum()
        return float(1.0 - residual / total) if total > 0 else float("nan")


@dataclass(frozen=True)
class Property:
    """One readout: labels, valid rows, and baseline chance rates."""

    name: str
    labels: np.ndarray
    valid: np.ndarray

    @property
    def levels(self) -> int:
        return int(len(np.unique(self.labels[self.valid])))

    @property
    def balanced_chance(self) -> float:
        return 1.0 / self.levels

    @property
    def majority(self) -> float:
        counts = np.bincount(self.labels[self.valid].astype(int))
        return float(counts.max() / counts.sum())

    def describe(self) -> dict:
        return {
            "levels": self.levels,
            "n_rows": int(self.valid.sum()),
            "balanced_chance": self.balanced_chance,
            "majority": self.majority,
        }


WIDTH = Probes().width
"""The shared-space width, at module level as well as on config.Probes."""


@dataclass(frozen=True)
class PairScore:
    """One directed map read for one property, keeping baselines apart."""

    giver: str
    receiver: str
    prop: str
    n_eval: int
    own: float
    stitched: float
    permuted_floor: float
    chance: float

    @property
    def retention(self) -> float:
        """Stitched accuracy over receiver's own accuracy."""
        return (
            float(self.stitched / self.own) if self.own > 0 else float("nan")
        )

    @property
    def corrected_retention(self) -> float:
        """Retention measured against the property's chance baseline."""
        gain = self.own - self.chance
        if gain <= 0:
            return float("nan")
        return float((self.stitched - self.chance) / gain)

    def as_dict(self) -> dict:
        return {
            "giver": self.giver,
            "receiver": self.receiver,
            "property": self.prop,
            "n_eval": self.n_eval,
            "own": self.own,
            "stitched": self.stitched,
            "permuted_floor": self.permuted_floor,
            "retention": self.retention,
            "corrected_retention": self.corrected_retention,
        }


@dataclass
class StitchMatrix:
    """The retention matrix over every ordered pair, with baselines."""

    encoders: list[str]
    n: int
    width: int
    classes: int
    majority: float
    stitched: dict[str, dict[str, float]]
    self_accuracy: dict[str, float]
    permuted_floor: dict[str, float]
    alphas: dict[str, dict[str, float]]

    def retention(self, source: str, target: str) -> float:
        own = self.self_accuracy[target]
        return (
            float(self.stitched[source][target] / own)
            if own > 0
            else float("nan")
        )

    def ordered_pairs(self) -> list[tuple[str, str]]:
        return [
            (a, b)
            for a in self.encoders
            for b in self.encoders
            if a != b
        ]

    def retentions(self) -> dict[tuple[str, str], float]:
        return {
            (a, b): self.retention(a, b) for a, b in self.ordered_pairs()
        }

    def rank_by_own_accuracy(self) -> list[str]:
        return sorted(
            self.encoders, key=lambda e: self.self_accuracy[e], reverse=True
        )

    def directional_means(self) -> dict:
        as_source, as_target = {}, {}
        for encoder in self.encoders:
            pairs_source = [
                self.retention(encoder, target)
                for target in self.encoders
                if target != encoder
            ]
            pairs_target = [
                self.retention(source, encoder)
                for source in self.encoders
                if source != encoder
            ]
            as_source[encoder] = float(
                np.mean([v for v in pairs_source if not np.isnan(v)])
            )
            as_target[encoder] = float(
                np.mean([v for v in pairs_target if not np.isnan(v)])
            )
        return {
            "mean_retention_as_source": as_source,
            "mean_retention_as_target": as_target,
        }

    def above_one(self) -> dict:
        pairs = [
            (a, b)
            for a, b in self.ordered_pairs()
            if self.retention(a, b) > 1.0
        ]
        return {
            "pairs_above_one": len(pairs),
            "share_above_one": float(len(pairs) / len(self.ordered_pairs())),
            "which_above_one": [f"{a}->{b}" for a, b in pairs],
        }

    def summary(self) -> dict:
        values = [v for v in self.retentions().values() if not np.isnan(v)]
        offdiag = [self.stitched[a][b] for a, b in self.ordered_pairs()]
        out = {
            "mean_self": float(np.mean(list(self.self_accuracy.values()))),
            "mean_stitched_offdiagonal": float(np.mean(offdiag)),
            "min_stitched_offdiagonal": float(np.min(offdiag)),
            "mean_permuted_floor": float(
                np.mean(list(self.permuted_floor.values()))
            ),
            "mean_retention": float(np.mean(values)),
            "retention_normalisation": (
                "target: stitched / target's own accuracy"
            ),
            "pairs_within_0.05_of_target_self": int(
                sum(
                    1
                    for a, b in self.ordered_pairs()
                    if self.self_accuracy[b] - self.stitched[a][b] <= 0.05
                )
            ),
            "n_offdiagonal_pairs": len(offdiag),
        }
        out.update(self.directional_means())
        out.update(self.above_one())
        return out

    def as_json(self) -> dict:
        return {
            "encoders": self.encoders,
            "n": self.n,
            "pca_dim": self.width,
            "metric": (
                "balanced accuracy of the plane, source in rows, "
                "target in columns"
            ),
            "majority_baseline": self.majority,
            "chance_balanced": 1.0 / self.classes,
            "stitched": self.stitched,
            "self": self.self_accuracy,
            "permuted_floor": self.permuted_floor,
            "ridge_alpha_selected": self.alphas,
            "rank_by_own_plane_accuracy": self.rank_by_own_accuracy(),
            "summary": self.summary(),
        }
