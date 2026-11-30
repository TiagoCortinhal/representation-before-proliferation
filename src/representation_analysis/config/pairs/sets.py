#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Model pair partitions and permutation inference."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr

from ...paper.models import MODELS

PANEL: tuple[str, ...] = tuple(m.name for m in MODELS)
FAMILY_ARCH: dict[str, str] = {m.name: m.architecture for m in MODELS}
FAMILY_OBJ: dict[str, str] = {m.name: m.objective for m in MODELS}
FAMILY_DOM: dict[str, str] = {m.name: m.domain for m in MODELS}

_RAW_LINEAGE: tuple[tuple[str, str], ...] = (
    ("DINOv2", "DINOv2-B"),
    ("DINOv2-B", "RAD-DINO"),
    ("SAM", "MedSAM"),
    ("SAM", "UltraSAM"),
    ("FetalCLIP", "SonoCLIP"),
)


class PairPanel:
    """Pairwise partition builder and model-level resampling inference."""

    def __init__(
        self,
        encoders: Sequence[str] = PANEL,
        lineage_pairs: Sequence[tuple[str, str]] = _RAW_LINEAGE,
    ) -> None:
        self.encoders = tuple(encoders)
        self.lineage_pairs = [self.canonical_pair(a, b) for a, b in lineage_pairs]
        self.all_pairs = list(combinations(self.encoders, 2))
        lin_set = set(self.lineage_pairs)
        self.without_lineage = [p for p in self.all_pairs if p not in lin_set]

    def canonical_pair(self, a: str, b: str) -> tuple[str, str]:
        """Order `(a, b)` deterministically by position in `self.encoders`."""
        panel = list(self.encoders)
        ia = panel.index(a) if a in panel else 999
        ib = panel.index(b) if b in panel else 999
        return (a, b) if (ia, a) <= (ib, b) else (b, a)

    def lookup(self, pair_values: dict[Any, float], a: str, b: str) -> float:
        """Read value for pair `(a, b)` regardless of key ordering or separator."""
        p = self.canonical_pair(a, b)
        for key in (p, (b, a)):
            if key in pair_values:
                return float(pair_values[key])
        for sep in ("__", "/", "|", " vs "):
            for k in (f"{p[0]}{sep}{p[1]}", f"{p[1]}{sep}{p[0]}"):
                if k in pair_values:
                    return float(pair_values[k])
        raise KeyError(f"pair {p} not found")

    def normalize(self, pair_values: dict[tuple[str, str] | str, float], key_sep: str = "__") -> dict[tuple[str, str], float]:
        """Normalize a string- or tuple-keyed pair dictionary to canonical tuple keys."""
        norm: dict[tuple[str, str], float] = {}
        for k, v in pair_values.items():
            if isinstance(k, tuple):
                a, b = k
            elif key_sep in str(k):
                a, b = str(k).split(key_sep, 1)
            elif "/" in str(k):
                a, b = str(k).split("/", 1)
            else:
                raise ValueError(f"cannot parse pair key {k!r}")
            norm[self.canonical_pair(a, b)] = float(v)
        return norm

    @staticmethod
    def _summarize(norm: dict[tuple[str, str], float], pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
        vals = np.array([norm[p] for p in pairs if p in norm], dtype=np.float64)
        if vals.size == 0:
            return {"n_pairs": 0, "mean": 0.0, "sd": 0.0, "median": 0.0, "iqr": 0.0}
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        return {
            "n_pairs": int(vals.size),
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "median": float(np.median(vals)),
            "iqr": float(q75 - q25),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    def partition(self, pair_values: dict[tuple[str, str] | str, float], *, key_sep: str = "__") -> dict[str, dict[str, Any]]:
        """Summarize `pair_values` across all, non-lineage, and lineage pairs."""
        norm = self.normalize(pair_values, key_sep=key_sep)
        return {
            "all_pairs": self._summarize(norm, self.all_pairs),
            "without_lineage": self._summarize(norm, self.without_lineage),
            "lineage": self._summarize(norm, self.lineage_pairs),
        }

    def same_family(self, family_of: dict[str, str], *, exclude_lineage: bool = False) -> list[tuple[str, str]]:
        """Return pairs sharing the same group label in `family_of`."""
        base = self.without_lineage if exclude_lineage else self.all_pairs
        return [(a, b) for (a, b) in base if family_of.get(a) == family_of.get(b)]

    def cross_family(self, family_of: dict[str, str], *, exclude_lineage: bool = False) -> list[tuple[str, str]]:
        """Return pairs with distinct group labels in `family_of`."""
        base = self.without_lineage if exclude_lineage else self.all_pairs
        return [(a, b) for (a, b) in base if family_of.get(a) != family_of.get(b)]

    def pair_bootstrap(
        self,
        pair_values: dict[Any, float],
        group_a: Sequence[tuple[str, str]],
        group_b: Sequence[tuple[str, str]],
        *,
        n_boot: int = 1000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Pair-level bootstrap difference `mean(group_a) - mean(group_b)`."""
        va = np.array([self.lookup(pair_values, a, b) for a, b in group_a], dtype=np.float64)
        vb = np.array([self.lookup(pair_values, a, b) for a, b in group_b], dtype=np.float64)
        rng = np.random.default_rng(seed)
        diffs = va[rng.integers(0, va.size, (n_boot, va.size))].mean(1) - vb[rng.integers(0, vb.size, (n_boot, vb.size))].mean(1)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return {
            "n_a": int(va.size),
            "n_b": int(vb.size),
            "mean_a": float(va.mean()),
            "sd_a": float(va.std(ddof=1)) if va.size > 1 else 0.0,
            "mean_b": float(vb.mean()),
            "sd_b": float(vb.std(ddof=1)) if vb.size > 1 else 0.0,
            "diff": float(va.mean() - vb.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "se": float(diffs.std(ddof=1)),
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    def _pair_matrices(
        self,
        pair_values: dict[Any, float],
        group_a: Sequence[tuple[str, str]],
        group_b: Sequence[tuple[str, str]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(self.encoders)
        set_a = {self.canonical_pair(a, b) for a, b in group_a}
        set_b = {self.canonical_pair(a, b) for a, b in group_b}
        mat_val = np.zeros((m, m), dtype=np.float64)
        mat_a = np.zeros((m, m), dtype=bool)
        mat_b = np.zeros((m, m), dtype=bool)
        for i in range(m):
            for j in range(i + 1, m):
                try:
                    v = self.lookup(pair_values, self.encoders[i], self.encoders[j])
                except KeyError:
                    continue
                p = self.canonical_pair(self.encoders[i], self.encoders[j])
                mat_val[i, j] = mat_val[j, i] = v
                mat_a[i, j] = mat_a[j, i] = p in set_a
                mat_b[i, j] = mat_b[j, i] = p in set_b
        return mat_val, mat_a, mat_b

    def encoder_bootstrap(
        self,
        pair_values: dict[Any, float],
        group_a: Sequence[tuple[str, str]],
        group_b: Sequence[tuple[str, str]],
        *,
        n_boot: int = 1000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Model-cluster bootstrap for `mean(group_a) - mean(group_b)`."""
        mat_val, mat_a, mat_b = self._pair_matrices(pair_values, group_a, group_b)
        va0 = np.array([self.lookup(pair_values, a, b) for a, b in group_a], dtype=np.float64)
        vb0 = np.array([self.lookup(pair_values, a, b) for a, b in group_b], dtype=np.float64)
        m = len(self.encoders)
        rng = np.random.default_rng(seed)
        iu, ju = np.triu_indices(m, k=1)
        draws: list[float] = []
        for _ in range(n_boot):
            pick = rng.integers(0, m, size=m)
            ii, jj = pick[iu], pick[ju]
            neq = ii != jj
            ii, jj = ii[neq], jj[neq]
            in_a, in_b = mat_a[ii, jj], mat_b[ii, jj]
            if in_a.any() and in_b.any():
                vals = mat_val[ii, jj]
                draws.append(float(vals[in_a].mean() - vals[in_b].mean()))
        arr = np.asarray(draws, dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5]) if arr.size else (float("nan"), float("nan"))
        return {
            "diff": float(va0.mean() - vb0.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "se": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "n_valid_draws": int(arr.size),
            "n_boot": int(n_boot),
            "unit": "encoder",
            "seed": int(seed),
        }

    def leave_one_encoder_out(
        self,
        pair_values: dict[Any, float],
        group_a: Sequence[tuple[str, str]],
        group_b: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        """Leave-one-model-out jackknife for `mean(group_a) - mean(group_b)`."""
        per_dropped: dict[str, dict[str, float]] = {}
        diffs: list[float] = []
        for drop in self.encoders:
            ga = [(a, b) for a, b in group_a if a != drop and b != drop]
            gb = [(a, b) for a, b in group_b if a != drop and b != drop]
            if not ga or not gb:
                continue
            va = np.array([self.lookup(pair_values, a, b) for a, b in ga], dtype=np.float64)
            vb = np.array([self.lookup(pair_values, a, b) for a, b in gb], dtype=np.float64)
            d = float(va.mean() - vb.mean())
            per_dropped[drop] = {"mean_a": float(va.mean()), "mean_b": float(vb.mean()), "diff": d, "n_a": int(va.size), "n_b": int(vb.size)}
            diffs.append(d)
        arr = np.asarray(diffs, dtype=np.float64)
        return {
            "min_diff": float(arr.min()) if arr.size else 0.0,
            "max_diff": float(arr.max()) if arr.size else 0.0,
            "mean_diff": float(arr.mean()) if arr.size else 0.0,
            "all_same_sign": bool(np.all(arr > 0) or np.all(arr < 0)) if arr.size else False,
            "per_dropped_encoder": per_dropped,
        }

    def spearman_with_permutation(
        self,
        values_x: dict[Any, float],
        values_y: dict[Any, float],
        pairs: list[tuple[str, str]] | None = None,
        *,
        n_perm: int = 10000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Spearman correlation across pairs with a model-label permutation test."""
        ps = self.all_pairs if pairs is None else list(pairs)
        idx = {e: i for i, e in enumerate(self.encoders)}
        x = np.array([self.lookup(values_x, a, b) for a, b in ps], dtype=np.float64)
        y = np.array([self.lookup(values_y, a, b) for a, b in ps], dtype=np.float64)
        rho, p_indep = spearmanr(x, y)
        rho = float(rho)

        m = len(self.encoders)
        mat_y = np.full((m, m), np.nan, dtype=np.float64)
        for a, b in self.all_pairs:
            try:
                v = self.lookup(values_y, a, b)
                mat_y[idx[a], idx[b]] = mat_y[idx[b], idx[a]] = v
            except KeyError:
                pass
        pair_i = np.array([idx[a] for a, _ in ps], dtype=np.int64)
        pair_j = np.array([idx[b] for _, b in ps], dtype=np.int64)
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        rx -= rx.mean()
        rx_norm = float(np.linalg.norm(rx))

        rng = np.random.default_rng(seed)
        ge = valid = 0
        for _ in range(n_perm):
            perm = rng.permutation(m)
            yp = mat_y[perm[pair_i], perm[pair_j]]
            if np.isnan(yp).any():
                continue
            ry = np.argsort(np.argsort(yp)).astype(np.float64)
            ry -= ry.mean()
            denom = rx_norm * float(np.linalg.norm(ry))
            r_p = float(rx @ ry / denom) if denom > 0 else 0.0
            valid += 1
            if abs(r_p) >= abs(rho) - 1e-12:
                ge += 1
        return {
            "n_pairs": int(len(ps)),
            "spearman_rho": rho,
            "p_independent_reference": float(p_indep),
            "p_encoder_permutation": float((ge + 1) / (valid + 1) if valid else 1.0),
            "n_perm": int(valid),
            "seed": int(seed),
        }


_DEFAULT_PANEL = PairPanel()
LINEAGE_PAIRS: list[tuple[str, str]] = list(_DEFAULT_PANEL.lineage_pairs)
ALL_PAIRS: list[tuple[str, str]] = list(_DEFAULT_PANEL.all_pairs)
WITHOUT_LINEAGE: list[tuple[str, str]] = list(_DEFAULT_PANEL.without_lineage)


def all_pairs(encoders: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """Return all unordered pairs for `encoders`."""
    return list(combinations(PANEL if encoders is None else encoders, 2))


def lineage() -> list[tuple[str, str]]:
    """Return direct-lineage encoder pairs."""
    return list(LINEAGE_PAIRS)


def without_lineage(encoders: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """Return non-lineage encoder pairs."""
    return list(_DEFAULT_PANEL.without_lineage if encoders is None else PairPanel(encoders).without_lineage)


def partition(pair_values: dict[tuple[str, str] | str, float], *, key_sep: str = "__") -> dict[str, dict[str, float]]:
    """Summarize `pair_values` across all, non-lineage, and lineage pairs."""
    return _DEFAULT_PANEL.partition(pair_values, key_sep=key_sep)


def same_family(family_of: dict[str, str], *, exclude_lineage: bool = False) -> list[tuple[str, str]]:
    """Return pairs sharing a group label in `family_of`."""
    return _DEFAULT_PANEL.same_family(family_of, exclude_lineage=exclude_lineage)


def cross_family(family_of: dict[str, str], *, exclude_lineage: bool = False) -> list[tuple[str, str]]:
    """Return pairs with distinct group labels in `family_of`."""
    return _DEFAULT_PANEL.cross_family(family_of, exclude_lineage=exclude_lineage)


def pair_bootstrap(pair_values: dict[Any, float], group_a: list[tuple[str, str]], group_b: list[tuple[str, str]], *, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Pair-level bootstrap difference `mean(group_a) - mean(group_b)`."""
    return _DEFAULT_PANEL.pair_bootstrap(pair_values, group_a, group_b, n_boot=n_boot, seed=seed)


def encoder_bootstrap(pair_values: dict[Any, float], group_a: list[tuple[str, str]], group_b: list[tuple[str, str]], *, encoders: Sequence[str] | None = None, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Model-cluster bootstrap for `mean(group_a) - mean(group_b)`."""
    panel = _DEFAULT_PANEL if encoders is None else PairPanel(encoders)
    return panel.encoder_bootstrap(pair_values, group_a, group_b, n_boot=n_boot, seed=seed)


def leave_one_encoder_out(pair_values: dict[Any, float], group_a: list[tuple[str, str]], group_b: list[tuple[str, str]], *, encoders: Sequence[str] | None = None) -> dict[str, Any]:
    """Leave-one-model-out jackknife for `mean(group_a) - mean(group_b)`."""
    panel = _DEFAULT_PANEL if encoders is None else PairPanel(encoders)
    return panel.leave_one_encoder_out(pair_values, group_a, group_b)


def spearman_with_permutation(values_x: dict[Any, float], values_y: dict[Any, float], pairs: list[tuple[str, str]] | None = None, *, encoders: Sequence[str] | None = None, n_perm: int = 10000, seed: int = 0) -> dict[str, Any]:
    """Spearman correlation across pairs with a model-label permutation test."""
    panel = _DEFAULT_PANEL if encoders is None else PairPanel(encoders)
    return panel.spearman_with_permutation(values_x, values_y, pairs, n_perm=n_perm, seed=seed)
