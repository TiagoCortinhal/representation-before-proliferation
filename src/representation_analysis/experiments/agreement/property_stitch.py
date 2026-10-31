# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Stitching retention per property: plane, sub-plane, scanner and operator.

One ridge map is fitted per ordered pair and read by each property's probe on the receiver. Each
property is scored only where it is defined (sub-plane on brain frames, operator on the three
named operators). Retention is reported raw, chance-corrected and against a permuted-source floor:

    corrected = (stitched - chance) / (own - chance)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from ...measures import ProbeSuite


@dataclass(frozen=True)
class Property:
    """A probed property with its labels and the rows where it is defined."""

    name: str
    labels: np.ndarray
    valid: np.ndarray
    """Rows on which the property is defined."""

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


@dataclass(frozen=True)
class PairScore:
    """Scores of one directed map for one property."""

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
        return self.stitched / self.own if self.own else float("nan")

    @property
    def corrected_retention(self) -> float:
        """(stitched - chance) / (own - chance)."""
        headroom = self.own - self.chance
        return (self.stitched - self.chance) / headroom if headroom > 1e-9 else float("nan")

    def as_dict(self) -> dict:
        return {
            "giver": self.giver,
            "receiver": self.receiver,
            "property": self.prop,
            "n_eval": self.n_eval,
            "own": self.own,
            "stitched": self.stitched,
            "permuted_floor": self.permuted_floor,
            "chance": self.chance,
            "retention": self.retention,
            "corrected_retention": self.corrected_retention,
        }


def grouped_split(groups: np.ndarray, seed: int = 0, test_fraction: float = 0.3):
    """Patient-disjoint train/test split."""
    rng = np.random.default_rng(seed)
    patients = np.unique(groups)
    held = rng.choice(patients, max(1, int(len(patients) * test_fraction)), replace=False)
    test = np.isin(groups, held)
    return ~test, test


def top_one(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Top-1 accuracy."""
    return float((np.asarray(truth) == np.asarray(prediction)).mean())


METRICS = {"balanced": ProbeSuite.balanced_accuracy, "top1": top_one}
"""Scoring conventions. Chance is 1/k for balanced accuracy and the majority share for top-1."""


def score_pair(
    giver_name: str,
    giver: np.ndarray,
    receiver_name: str,
    receiver: np.ndarray,
    properties: list,
    groups: np.ndarray,
    probe: ProbeSuite,
    seed: int = 0,
    metric: str = "balanced",
) -> list:
    """Fit one map and score it with each property's probe, fitted on the receiver only."""
    score = METRICS[metric]
    train, test = grouped_split(groups, seed)

    mapper = Ridge(alpha=1.0).fit(giver[train], receiver[train])
    mapped_test = mapper.predict(giver[test])

    shuffled = np.random.default_rng(seed).permutation(np.flatnonzero(train))
    permuted = Ridge(alpha=1.0).fit(giver[train], receiver[shuffled])
    permuted_test = permuted.predict(giver[test])

    scores = []
    for prop in properties:
        fit_rows = train & prop.valid
        eval_rows = test & prop.valid
        if len(np.unique(prop.labels[fit_rows])) < 2 or eval_rows.sum() < 25:
            continue

        own_probe = probe.fit(receiver[fit_rows], prop.labels[fit_rows])
        truth = prop.labels[eval_rows]
        within = prop.valid[test]

        scores.append(
            PairScore(
                giver=giver_name,
                receiver=receiver_name,
                prop=prop.name,
                n_eval=int(eval_rows.sum()),
                own=score(truth, own_probe.predict(receiver[eval_rows])),
                stitched=score(truth, own_probe.predict(mapped_test[within])),
                permuted_floor=score(truth, own_probe.predict(permuted_test[within])),
                chance=prop.balanced_chance if metric == "balanced" else prop.majority,
            )
        )
    return scores


def bootstrap_mean(values: np.ndarray, draws: int = 2000, seed: int = 0) -> dict:
    """Mean with a 95% percentile bootstrap interval over pairs."""
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not len(values):
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(draws)]
    return {
        "mean": float(values.mean()),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
        "n": int(len(values)),
    }


def summarise(scores: list) -> dict:
    """Summarise scores per property over all ordered pairs."""
    out = {}
    for name in dict.fromkeys(score.prop for score in scores):
        rows = [score for score in scores if score.prop == name]
        out[name] = {
            "n_pairs": len(rows),
            "n_eval": rows[0].n_eval,
            "chance": rows[0].chance,
            "mean_own": float(np.mean([r.own for r in rows])),
            "mean_stitched": float(np.mean([r.stitched for r in rows])),
            "mean_permuted_floor": float(np.mean([r.permuted_floor for r in rows])),
            "retention": bootstrap_mean([r.retention for r in rows]),
            "corrected_retention": bootstrap_mean([r.corrected_retention for r in rows]),
            "pairs_above_permuted_floor": int(sum(r.stitched > r.permuted_floor for r in rows)),
        }
    return out
