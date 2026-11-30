#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Kernel alignment, Gram matrices, HSIC, and permutation nulls."""

from __future__ import annotations

import itertools
from typing import Callable

import numpy as np
from scipy.stats import pearsonr, spearmanr

RBF_SCALE = 0.2
"""Kernel bandwidth as a fraction of a set's own median pairwise distance."""

NULL_DRAWS = 1000
"""Permutations behind a rank-correlation null."""

ALIGNMENT_MEASURES = ("linear_cka", "unbiased_cka", "debiased_cka")
"""The alignment arms run by default."""


class KernelAlignmentMixin:
    """Methods for kernel Gram matrices, HSIC, CKA, and permutation tests."""

    @staticmethod
    def centre(gram: np.ndarray) -> np.ndarray:
        """Double-centre a Gram matrix."""
        means = gram.mean(axis=0, keepdims=True)
        return gram - means - means.T + gram.mean()

    @staticmethod
    def linear_gram(features: np.ndarray) -> np.ndarray:
        """Inner-product kernel of mean-centred features."""
        centred = features - features.mean(axis=0)
        return centred @ centred.T

    @staticmethod
    def inner_product_gram(rows: np.ndarray) -> np.ndarray:
        """Kernel without centering in float32."""
        features = np.asarray(rows, dtype=np.float32)
        return features @ features.T

    @staticmethod
    def rbf_gram(
        features: np.ndarray, scale: float = RBF_SCALE
    ) -> np.ndarray:
        """Gaussian kernel bandwidth from median squared distance."""
        squared = np.sum(features ** 2, axis=1)
        distances = np.maximum(
            squared[:, None] + squared[None, :] - 2 * features @ features.T, 0.0
        )
        median = np.median(distances[np.triu_indices_from(distances, k=1)])
        if not np.isfinite(median) or median <= 0:
            return np.eye(len(features))
        sigma = scale * np.sqrt(median)
        return np.exp(-distances / (2 * sigma ** 2))

    @staticmethod
    def debiased_hsic(first: np.ndarray, second: np.ndarray) -> float:
        """Song et al.'s debiased HSIC estimator evaluated through trace."""
        count = first.shape[0]
        if count < 4:
            return float("nan")
        left, right = first.copy(), second.copy()
        np.fill_diagonal(left, 0.0)
        np.fill_diagonal(right, 0.0)
        total_left, total_right = left.sum(), right.sum()
        trace_val = np.trace(left @ right)
        term2 = total_left * total_right / ((count - 1) * (count - 2))
        term3 = 2 * (left.sum(axis=0) @ right.sum(axis=0)) / (count - 2)
        return float((trace_val + term2 - term3) / (count * (count - 3)))

    @staticmethod
    def unbiased_hsic(left: np.ndarray, right: np.ndarray) -> float:
        """Unbiased HSIC estimator factorised in O(n^2)."""
        count = left.shape[0]
        if count < 4:
            raise ValueError("unbiased estimator requires >= 4 rows")
        a = np.array(left, dtype=np.float64, copy=True)
        b = np.array(right, dtype=np.float64, copy=True)
        np.fill_diagonal(a, 0.0)
        np.fill_diagonal(b, 0.0)
        elementwise = float(np.sum(a * b.T))
        totals = float(a.sum()) * float(b.sum()) / ((count - 1) * (count - 2))
        through = 2.0 * float(a.sum(axis=0) @ b.sum(axis=1)) / (count - 2)
        return (elementwise + totals - through) / (count * (count - 3))

    @staticmethod
    def unbiased_hsic_linear(X: np.ndarray, Y: np.ndarray) -> float:
        """HSIC_1 for linear kernels from features in O(n d^2)."""
        x_mat = np.asarray(X, dtype=np.float64)
        y_mat = np.asarray(Y, dtype=np.float64)
        n = x_mat.shape[0]
        if y_mat.shape[0] != n:
            raise ValueError(f"row mismatch: {n} against {y_mat.shape[0]}")
        if n < 4:
            return float("nan")
        cross = x_mat.T @ y_mat
        kx = np.einsum("ij,ij->i", x_mat, x_mat)
        ky = np.einsum("ij,ij->i", y_mat, y_mat)
        ux = x_mat.sum(axis=0)
        uy = y_mat.sum(axis=0)
        trace = float((cross ** 2).sum() - float(kx @ ky))
        sum_k = float(ux @ ux - kx.sum())
        sum_l = float(uy @ uy - ky.sum())
        row_k = x_mat @ ux - kx
        row_l = y_mat @ uy - ky
        cross_rows = float(row_k @ row_l)
        num = (
            trace
            + (sum_k * sum_l) / ((n - 1) * (n - 2))
            - (2.0 / (n - 2)) * cross_rows
        )
        return float(num / (n * (n - 3)))

    @staticmethod
    def debiased_cka_features(X: np.ndarray, Y: np.ndarray) -> float:
        """Debiased linear CKA evaluated from features in O(n d^2)."""
        num = KernelAlignmentMixin.unbiased_hsic_linear(X, Y)
        left = KernelAlignmentMixin.unbiased_hsic_linear(X, X)
        right = KernelAlignmentMixin.unbiased_hsic_linear(Y, Y)
        scale = np.sqrt(left * right)
        if not np.isfinite(scale) or scale <= 0:
            return float("nan")
        return float(num / scale)

    @staticmethod
    def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
        """Biased linear CKA through feature-space Gram products."""
        a = np.atleast_2d(left) - np.atleast_2d(left).mean(axis=0)
        b = np.atleast_2d(right) - np.atleast_2d(right).mean(axis=0)
        cross = float(np.sum((a.T @ b) ** 2))
        norm_a = float(np.sum((a.T @ a) ** 2))
        norm_b = float(np.sum((b.T @ b) ** 2))
        if norm_a <= 0 or norm_b <= 0:
            return float("nan")
        return cross / np.sqrt(norm_a * norm_b)

    def _ratio(
        self, numerator: float, left_self: float, right_self: float
    ) -> float:
        """Safely scale correlation ratio."""
        scale = np.sqrt(left_self * right_self)
        return (
            float(numerator / scale)
            if np.isfinite(scale) and scale > 0
            else float("nan")
        )

    def debiased_cka(
        self,
        left: np.ndarray,
        right: np.ndarray,
        use_fast: bool = True,
    ) -> float:
        """Debiased linear CKA with feature-space shortcut."""
        if (
            use_fast
            and left.ndim == 2
            and right.ndim == 2
            and left.shape[1] < left.shape[0]
        ):
            return self.debiased_cka_features(left, right)
        first, second = self.linear_gram(left), self.linear_gram(right)
        return self._ratio(
            self.debiased_hsic(first, second),
            self.debiased_hsic(first, first),
            self.debiased_hsic(second, second),
        )

    def rbf_cka(
        self,
        left: np.ndarray,
        right: np.ndarray,
        scale: float = RBF_SCALE,
    ) -> float:
        """Debiased CKA on Gaussian kernels at median bandwidth."""
        first, second = self.rbf_gram(left, scale), self.rbf_gram(right, scale)
        return self._ratio(
            self.debiased_hsic(first, second),
            self.debiased_hsic(first, first),
            self.debiased_hsic(second, second),
        )

    def unbiased_cka(self, left: np.ndarray, right: np.ndarray) -> float:
        """Unbiased CKA on uncentred float32 Grams."""
        first, second = (
            self.inner_product_gram(left),
            self.inner_product_gram(right),
        )
        return float(
            self.unbiased_hsic(first, second)
            / np.sqrt(
                self.unbiased_hsic(first, first)
                * self.unbiased_hsic(second, second)
            )
        )

    def measure(self, name: str) -> Callable[[np.ndarray, np.ndarray], float]:
        """Look up alignment measure callable by name."""
        table = {
            "linear_cka": self.linear_cka,
            "unbiased_cka": self.unbiased_cka,
            "debiased_cka": self.debiased_cka,
            "rbf_cka": self.rbf_cka,
        }
        if name not in table:
            raise KeyError(
                f"{name!r} is not an alignment measure; one of {sorted(table)}"
            )
        return table[name]

    def patient_folds(self, patient: np.ndarray) -> list:
        """Held-out row indices per fold using GroupKFold."""
        from sklearn.model_selection import GroupKFold

        patient_arr = np.asarray(patient)
        splitter = GroupKFold(self.probes.folds)
        blank = np.zeros((len(patient_arr), 1))
        return [test for _, test in splitter.split(blank, groups=patient_arr)]

    @staticmethod
    def within_cell_permutation(cell: np.ndarray, seed: int) -> np.ndarray:
        """Permutation restricted to scanner-plane cell boundaries."""
        rng = np.random.default_rng(seed)
        order = np.arange(len(cell))
        for value in np.unique(cell):
            rows = np.flatnonzero(cell == value)
            if len(rows) > 1:
                order[rows] = rows[rng.permutation(len(rows))]
        return order

    @staticmethod
    def unpermutable_share(cell: np.ndarray) -> float:
        """Share of rows alone in their cell."""
        _, counts = np.unique(cell, return_counts=True)
        singles = int(counts[counts == 1].sum())
        return float(singles / len(cell)) if len(cell) else float("nan")

    def encoder_alignment(
        self,
        spaces: dict,
        patient: np.ndarray,
        cell: np.ndarray,
        measures: tuple = ALIGNMENT_MEASURES,
        folds: int | None = None,
        seed: int | None = None,
    ) -> dict:
        """Pairwise alignment and nulls pooled over patient folds."""
        seed_val = self.probes.seed if seed is None else int(seed)
        patient_arr = np.asarray(patient)
        cell_arr = np.asarray(cell)
        names = sorted(spaces)
        pairs = list(itertools.combinations(names, 2))
        blocks = self.patient_folds(patient_arr)
        if folds:
            blocks = blocks[:folds]

        collected: dict = {}
        shares = []
        rng = np.random.default_rng(seed_val)
        for rows in blocks:
            order = rng.permutation(len(rows))
            cell_order = self.within_cell_permutation(cell_arr[rows], seed_val)
            shares.append(self.unpermutable_share(cell_arr[rows]))
            for left, right in pairs:
                a, b = spaces[left][rows], spaces[right][rows]
                for name in measures:
                    call = self.measure(name)
                    for suffix, val in (
                        ("", call(a, b)),
                        ("_permuted_floor", call(a[order], b)),
                        ("_within_cell", call(a[cell_order], b)),
                    ):
                        key = name + suffix
                        collected.setdefault(key, {}).setdefault(
                            (left, right), []
                        ).append(val)

        pooled = {
            key: {
                pair: float(np.mean(values))
                for pair, values in table.items()
            }
            for key, table in collected.items()
        }
        return {
            "folds": len(blocks),
            "n_pairs": len(pairs),
            "seed": seed_val,
            "encoders": names,
            "rows_alone_in_their_cell": (
                float(np.mean(shares)) if shares else float("nan")
            ),
            "means": {
                key: float(np.mean(list(table.values())))
                for key, table in pooled.items()
            },
            "per_pair": {
                key: {"|".join(pair): val for pair, val in table.items()}
                for key, table in pooled.items()
            },
        }

    @staticmethod
    def consistency(first: np.ndarray, second: np.ndarray) -> dict:
        """Evaluate Pearson and Spearman correlation between pair vectors."""
        usable = np.isfinite(first) & np.isfinite(second)
        if (
            usable.sum() < 5
            or np.std(first[usable]) < 1e-12
            or np.std(second[usable]) < 1e-12
        ):
            return {
                "n": int(usable.sum()),
                "pearson": float("nan"),
                "spearman": float("nan"),
            }
        return {
            "n": int(usable.sum()),
            "pearson": float(pearsonr(first[usable], second[usable])[0]),
            "spearman": float(spearmanr(first[usable], second[usable])[0]),
        }

    @staticmethod
    def ranks(values: np.ndarray) -> np.ndarray:
        """Average-tied ranks."""
        val_arr = np.asarray(values, dtype=np.float64)
        order = np.argsort(val_arr, kind="stable")
        out = np.empty(len(val_arr), dtype=np.float64)
        out[order] = np.arange(len(val_arr), dtype=np.float64)
        _, inverse, counts = np.unique(
            val_arr, return_inverse=True, return_counts=True
        )
        if (counts > 1).any():
            for position, count in enumerate(counts):
                if count > 1:
                    where = inverse == position
                    out[where] = out[where].mean()
        return out

    @staticmethod
    def pearson(first: np.ndarray, second: np.ndarray) -> float:
        """Sample Pearson correlation."""
        a = np.asarray(first, dtype=np.float64)
        b = np.asarray(second, dtype=np.float64)
        a_c = a - a.mean()
        b_c = b - b.mean()
        denom = np.sqrt(float(a_c @ a_c) * float(b_c @ b_c))
        return float(a_c @ b_c / denom) if denom > 0 else float("nan")

    def spearman(self, first: np.ndarray, second: np.ndarray) -> float:
        """Spearman rank correlation using average-tied ranks."""
        if len(first) < 3:
            return float("nan")
        return self.pearson(self.ranks(first), self.ranks(second))

    def permutation_null(
        self,
        first: np.ndarray,
        second: np.ndarray,
        draws: int = NULL_DRAWS,
        seed: int | None = None,
    ) -> dict:
        """Spearman permutation null distribution."""
        seed_val = self.probes.seed if seed is None else int(seed)
        if len(first) < 3:
            return {"mean": float("nan"), "p95": float("nan"), "draws": 0}
        rng = np.random.default_rng(seed_val)
        a, b = self.ranks(first), self.ranks(second)
        values = np.empty(draws, dtype=np.float64)
        for draw in range(draws):
            values[draw] = self.pearson(a, b[rng.permutation(len(b))])
        return {
            "mean": float(values.mean()),
            "p95": float(np.percentile(values, 95)),
            "draws": int(draws),
        }
