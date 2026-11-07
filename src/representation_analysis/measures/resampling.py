# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Intervals, and the groups they are taken over.

Every interval in this work is over PATIENTS, never over frames. A patient contributes many
frames of the same anatomy on the same machine, so a frame-level resample treats correlated
copies as independent and produces an interval several times too narrow. The groups are built by
packing patients into equal-frame-count blocks rather than equal-patient-count blocks, because
patients differ by an order of magnitude in how many frames they contribute and equal-count
blocks would leave one block carrying most of the data.

Two estimators, both delete-a-group:

:meth:`Resampler.jackknife`    the standard delete-a-group jackknife, the default everywhere
:meth:`Resampler.half_sample`  repeated half-samples, for statistics the jackknife handles badly

A third method, :meth:`Resampler.paired`, exists because a difference of two quantities measured
on the same patients has a smaller interval than the two separately: deleting a group moves both
halves together, and the paired replicate keeps that cancellation. Taking the difference of two
independently computed intervals would overstate it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

VERSION = "representation_analysis resampling v1 (ported from midl_core v2)"


@dataclass(frozen=True)
class Interval:
    """A point estimate with its jackknife interval, as written to a result file."""

    point: float
    n_replicates: int
    standard_error: float | None
    ci95: list | None
    replicate_mean: float | None = None
    bias_estimate: float | None = None

    @property
    def includes_zero(self) -> bool:
        return bool(self.ci95 is not None and self.ci95[0] <= 0.0 <= self.ci95[1])

    @property
    def width(self) -> float:
        return float("inf") if self.ci95 is None else float(self.ci95[1] - self.ci95[0])

    def as_dict(self) -> dict:
        out = {"point": self.point, "n_replicates": self.n_replicates,
               "standard_error": self.standard_error, "ci95": self.ci95}
        if self.replicate_mean is not None:
            out["replicate_mean"] = self.replicate_mean
            out["bias_estimate"] = self.bias_estimate
        return out


class Resampler:
    """Patient groups and the intervals taken over them."""

    def __init__(self, groups: int = 20, seed: int = 0, half_samples: int = 200):
        self.groups = groups
        self.seed = seed
        self.half_samples = half_samples

    # ---- groups --------------------------------------------------------------------------------

    def patient_groups(self, patient: np.ndarray, groups: int | None = None,
                       seed: int | None = None) -> list:
        """Pack patients into ``groups`` blocks of roughly equal FRAME count.

        Greedy longest-first into the currently lightest block: patients contribute between one
        and 45 frames here, so twenty equal-PATIENT groups would delete between 2% and 9% of the
        rows depending on which group it was, and the replicates would not be exchangeable.

        ``np.argsort(-counts)`` with the default kind, exactly as the released code, and no
        tie-break jitter. An earlier draft of this method used ``np.lexsort`` with a seeded
        permutation to break ties between patients of equal frame count. That is arguably better
        and it is wrong here: it assigns a different set of patients to each block, so every
        jackknife replicate is taken over a different deletion and no published interval
        reproduces. The seed is accepted and unused for membership, which is why it does not
        appear below.
        """
        groups = self.groups if groups is None else groups
        seed = self.seed if seed is None else seed
        names, counts = np.unique(np.asarray(patient), return_counts=True)
        order = np.argsort(-counts)
        blocks: list = [[] for _ in range(groups)]
        weight = np.zeros(groups, dtype=np.int64)
        for index in order:
            target = int(np.argmin(weight))
            blocks[target].append(names[index])
            weight[target] += int(counts[index])
        return [np.array(block, dtype=names.dtype) for block in blocks]

    def leave_one_group_out(self, patient: np.ndarray, rows: np.ndarray | None = None,
                            minimum_fraction: float = 0.5):
        """Yield the kept row indices for each deleted group.

        A replicate that would keep less than ``minimum_fraction`` of the rows is skipped rather
        than returned: with unequal groups one deletion can remove most of a small subset, and a
        replicate computed on a handful of frames is noise that widens the interval for the wrong
        reason.
        """
        rows = np.arange(len(patient)) if rows is None else np.asarray(rows)
        labels = np.asarray(patient)[rows]
        for block in self.patient_groups(labels):
            keep = rows[~np.isin(labels, block)]
            if len(keep) >= minimum_fraction * len(rows):
                yield keep

    # ---- intervals -----------------------------------------------------------------------------

    @staticmethod
    def jackknife(full: float, replicates: Sequence[float]) -> Interval:
        """Delete-a-group jackknife: ``SE^2 = (g-1)/g * sum_j (theta_j - mean(theta))^2``."""
        values = np.array([v for v in replicates if np.isfinite(v)], dtype=np.float64)
        count = len(values)
        if count < 2 or not np.isfinite(full):
            return Interval(point=float(full), n_replicates=int(count),
                            standard_error=None, ci95=None)
        spread = float(np.sum((values - values.mean()) ** 2))
        error = float(np.sqrt((count - 1) / count * spread))
        return Interval(point=float(full), n_replicates=int(count), standard_error=error,
                        ci95=[float(full - 1.96 * error), float(full + 1.96 * error)],
                        replicate_mean=float(values.mean()),
                        bias_estimate=float((count - 1) * (values.mean() - full)))

    def paired(self, left_full: float, right_full: float,
               left_replicates: Sequence[float], right_replicates: Sequence[float]) -> Interval:
        """The interval on ``left - right`` when both were measured on the same deletions.

        Differencing replicate by replicate, not differencing two finished intervals: the shared
        deletion cancels in each replicate, and that cancellation is most of the precision.
        """
        pairs = [a - b for a, b in zip(left_replicates, right_replicates)
                 if np.isfinite(a) and np.isfinite(b)]
        return self.jackknife(float(left_full) - float(right_full), pairs)

    def half_sample(self, full: float, replicates: Sequence[float],
                    fraction: float = 0.5) -> Interval:
        """Repeated half-samples, scaled to the full sample.

        For statistics the jackknife estimates badly -- medians, quantiles, anything not smooth in
        the data -- the half-sample spread is scaled by ``sqrt(fraction / (1 - fraction))``.
        """
        values = np.array([v for v in replicates if np.isfinite(v)], dtype=np.float64)
        if len(values) < 2 or not np.isfinite(full):
            return Interval(point=float(full), n_replicates=int(len(values)),
                            standard_error=None, ci95=None)
        scale = float(np.sqrt(fraction / (1.0 - fraction)))
        error = float(values.std(ddof=1) * scale)
        return Interval(point=float(full), n_replicates=int(len(values)), standard_error=error,
                        ci95=[float(full - 1.96 * error), float(full + 1.96 * error)],
                        replicate_mean=float(values.mean()), bias_estimate=None)

    # ---- the common shape ----------------------------------------------------------------------

    def over_patients(self, statistic: Callable[[np.ndarray], float], patient: np.ndarray,
                      rows: np.ndarray | None = None) -> Interval:
        """Evaluate ``statistic`` on the full set and on each deletion, and return the interval.

        The one call that replaces the loop written out in thirty scripts.
        """
        rows = np.arange(len(patient)) if rows is None else np.asarray(rows)
        full = float(statistic(rows))
        replicates = [float(statistic(keep)) for keep in self.leave_one_group_out(patient, rows)]
        return self.jackknife(full, replicates)


def encoder_bootstrap(
    pairs: Sequence[tuple[str, str]],
    values: Sequence[float] | np.ndarray,
    encoders: Sequence[str] | None = None,
    draws: int = 2000,
    seed: int = 0,
    percentiles: tuple[float, float] = (2.5, 97.5),
) -> dict:
    """Encoder-bootstrap interval for a mean over pairs. Section 1, panel-level statements.

    pairs    sequence of (a, b) encoder names, aligned with values
    values   the per-pair statistic
    encoders the panel; defaults to every unique name appearing in pairs

    The ENCODERS are resampled with replacement, not the pairs, because each encoder appears in
    15 of the 120 pairs and resampling pairs would treat those as independent. Self-pairs are
    dropped, and the retained pair count per replicate is reported rather than assumed constant.
    Approved 5 Nov 2026.
    """
    values = np.asarray(values, dtype=float)
    if len(pairs) != len(values):
        raise ValueError(
            f"encoder_bootstrap: {len(pairs)} pairs against {len(values)} values"
        )
    if encoders is None:
        seen = []
        for a, b in pairs:
            for name in (a, b):
                if name not in seen:
                    seen.append(name)
        encoders = seen
    encoders = list(encoders)

    lookup = {}
    for index, (a, b) in enumerate(pairs):
        lookup[(a, b)] = index
        lookup[(b, a)] = index

    rng = np.random.default_rng(seed)
    means, retained = [], []
    finite = np.isfinite(values)
    for _ in range(int(draws)):
        drawn = rng.choice(len(encoders), size=len(encoders), replace=True)
        names = [encoders[i] for i in drawn]
        taken = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if names[i] == names[j]:
                    continue  # a self-pair: dropped, never counted
                index = lookup.get((names[i], names[j]))
                if index is not None and finite[index]:
                    taken.append(index)
        retained.append(len(taken))
        means.append(float(np.mean(values[taken])) if taken else float("nan"))

    means = np.asarray(means, dtype=float)
    usable = means[np.isfinite(means)]
    low, high = (
        (float(np.percentile(usable, percentiles[0])), float(np.percentile(usable, percentiles[1])))
        if usable.size
        else (float("nan"), float("nan"))
    )
    return {
        "interval": [low, high],
        "unit": "encoder bootstrap: the 16 encoder labels resampled with replacement",
        "draws": int(draws),
        "replicates_usable": int(usable.size),
        "pairs_retained_mean": float(np.mean(retained)) if retained else float("nan"),
        "pairs_retained_min": int(min(retained)) if retained else 0,
        "pairs_retained_max": int(max(retained)) if retained else 0,
        "pairs_observed": int(len(pairs)),
        "self_pairs": "dropped",
        "seed": int(seed),
    }

