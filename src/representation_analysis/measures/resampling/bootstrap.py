#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Delete-a-group jackknife, half-sample, and encoder bootstrap resampling."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .intervals import Interval

VERSION = "representation_analysis resampling v1 (ported from midl_core v2)"


class Resampler:
    """Patient groups and the intervals taken over them."""

    def __init__(
        self, groups: int = 20, seed: int = 0, half_samples: int = 200
    ):
        self.groups = groups
        self.seed = seed
        self.half_samples = half_samples

    def patient_groups(
        self,
        patient: np.ndarray,
        groups: int | None = None,
        seed: int | None = None,
    ) -> list:
        """Pack patients into ``groups`` blocks of roughly equal frame count."""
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

    def leave_one_group_out(
        self,
        patient: np.ndarray,
        rows: np.ndarray | None = None,
        minimum_fraction: float = 0.5,
    ):
        """Yield the kept row indices for each deleted group."""
        rows = np.arange(len(patient)) if rows is None else np.asarray(rows)
        labels = np.asarray(patient)[rows]
        for block in self.patient_groups(labels):
            keep = rows[~np.isin(labels, block)]
            if len(keep) >= minimum_fraction * len(rows):
                yield keep

    @staticmethod
    def jackknife(full: float, replicates: Sequence[float]) -> Interval:
        """Delete-a-group jackknife."""
        values = np.array(
            [v for v in replicates if np.isfinite(v)], dtype=np.float64
        )
        count = len(values)
        if count < 2 or not np.isfinite(full):
            return Interval(
                point=float(full),
                n_replicates=int(count),
                standard_error=None,
                ci95=None,
            )
        spread = float(np.sum((values - values.mean()) ** 2))
        error = float(np.sqrt((count - 1) / count * spread))
        return Interval(
            point=float(full),
            n_replicates=int(count),
            standard_error=error,
            ci95=[float(full - 1.96 * error), float(full + 1.96 * error)],
            replicate_mean=float(values.mean()),
            bias_estimate=float((count - 1) * (values.mean() - full)),
        )

    def paired(
        self,
        left_full: float,
        right_full: float,
        left_replicates: Sequence[float],
        right_replicates: Sequence[float],
    ) -> Interval:
        """The interval on ``left - right`` when measured on the same deletions."""
        pairs = [
            a - b
            for a, b in zip(left_replicates, right_replicates)
            if np.isfinite(a) and np.isfinite(b)
        ]
        return self.jackknife(float(left_full) - float(right_full), pairs)

    def half_sample(
        self,
        full: float,
        replicates: Sequence[float],
        fraction: float = 0.5,
    ) -> Interval:
        """Repeated half-samples, scaled to the full sample."""
        values = np.array(
            [v for v in replicates if np.isfinite(v)], dtype=np.float64
        )
        if len(values) < 2 or not np.isfinite(full):
            return Interval(
                point=float(full),
                n_replicates=int(len(values)),
                standard_error=None,
                ci95=None,
            )
        scale = float(np.sqrt(fraction / (1.0 - fraction)))
        error = float(values.std(ddof=1) * scale)
        return Interval(
            point=float(full),
            n_replicates=int(len(values)),
            standard_error=error,
            ci95=[float(full - 1.96 * error), float(full + 1.96 * error)],
            replicate_mean=float(values.mean()),
            bias_estimate=None,
        )

    def over_patients(
        self,
        statistic: Callable[[np.ndarray], float],
        patient: np.ndarray,
        rows: np.ndarray | None = None,
    ) -> Interval:
        """Evaluate ``statistic`` on full set and each deletion, returning interval."""
        rows = np.arange(len(patient)) if rows is None else np.asarray(rows)
        full = float(statistic(rows))
        replicates = [
            float(statistic(keep))
            for keep in self.leave_one_group_out(patient, rows)
        ]
        return self.jackknife(full, replicates)


def encoder_bootstrap(
    pairs: Sequence[tuple[str, str]],
    values: Sequence[float] | np.ndarray,
    encoders: Sequence[str] | None = None,
    draws: int = 2000,
    seed: int = 0,
    percentiles: tuple[float, float] = (2.5, 97.5),
) -> dict:
    """Encoder-bootstrap interval for a mean over pairs."""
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
                    continue
                index = lookup.get((names[i], names[j]))
                if index is not None and finite[index]:
                    taken.append(index)
        retained.append(len(taken))
        means.append(float(np.mean(values[taken])) if taken else float("nan"))

    means = np.asarray(means, dtype=float)
    usable = means[np.isfinite(means)]
    low, high = (
        (
            float(np.percentile(usable, percentiles[0])),
            float(np.percentile(usable, percentiles[1])),
        )
        if usable.size
        else (float("nan"), float("nan"))
    )
    return {
        "interval": [low, high],
        "unit": "encoder bootstrap: 16 encoder labels resampled with replacement",
        "draws": int(draws),
        "replicates_usable": int(usable.size),
        "pairs_retained_mean": (
            float(np.mean(retained)) if retained else float("nan")
        ),
        "pairs_retained_min": int(min(retained)) if retained else 0,
        "pairs_retained_max": int(max(retained)) if retained else 0,
        "pairs_observed": int(len(pairs)),
        "self_pairs": "dropped",
        "seed": int(seed),
    }
