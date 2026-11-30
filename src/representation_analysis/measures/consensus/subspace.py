# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Multi-view GCCA consensus subspace and leave-one-out variance share.

Quantifies the degree to which heterogeneous encoders collapse onto a shared latent
core. Computes the consensus projection operator across M vision encoders:

    M_cons = (1 / M) * sum_{i=1}^M U_i U_i^T

where U_i is the orthonormal basis for encoder i. The eigenvalues define the
sharedness spectrum s_k = lambda_k / M. The consensus rank r is determined by the
Majority Crossing criterion (s_k >= 0.50), denoting directions spanned by at least
half of the encoder panel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ConsensusResult:
    """Summary of multi-view GCCA consensus decomposition."""

    spectrum: np.ndarray
    majority_dim: int
    mean_inside_variance: float
    loo_variance_shares: dict[str, float]
    null_variance_shares: dict[str, float]
    margins_over_null: dict[str, float]


class ConsensusSubspaceExtractor:
    """Extracts shared consensus subspaces and evaluates leave-one-out variance."""

    def __init__(
        self, majority_threshold: float = 0.50, ambient_dim: int = 150
    ):
        self.majority_threshold = majority_threshold
        self.ambient_dim = ambient_dim

    def compute_spectrum(
        self,
        bases: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, int]:
        """Compute the sharedness spectrum and majority crossing dimension."""
        encoder_names = list(bases.keys())
        m = len(encoder_names)
        if m == 0:
            return np.array([]), 0

        n_samples = bases[encoder_names[0]].shape[0]
        total_cols = sum(bases[name].shape[1] for name in encoder_names)

        with np.errstate(all="ignore"):
            if n_samples <= total_cols:
                operator = np.zeros((n_samples, n_samples), dtype=np.float64)
                for name in encoder_names:
                    u = bases[name]
                    operator += u @ u.T
                eigvals = np.linalg.eigvalsh(operator)
            else:
                stacked = np.concatenate(
                    [bases[name] for name in encoder_names], axis=1
                )
                eigvals = np.linalg.eigvalsh(stacked.T @ stacked)

            spectrum = np.clip(np.sort(eigvals)[::-1], 0.0, None)
            sharedness = spectrum / float(m)

        above_threshold = np.where(sharedness >= self.majority_threshold)[0]
        majority_dim = (
            int(above_threshold[-1] + 1) if len(above_threshold) > 0 else 0
        )
        return sharedness, majority_dim

    def leave_one_out_shares(
        self,
        features_dict: dict[str, np.ndarray],
        r: int = 34,
        draws: int = 20,
        seed: int = 0,
        target_encoders: Sequence[str] | None = None,
    ) -> ConsensusResult:
        """Evaluate leave-one-out variance share against nested random null."""
        encoder_names = list(features_dict.keys())
        rng = np.random.default_rng(seed)

        loo_shares = {}
        null_shares = {}
        margins = {}

        bases = {}
        for name in encoder_names:
            x = features_dict[name]
            q, _ = np.linalg.qr(x)
            bases[name] = q

        spectrum, majority_dim = self.compute_spectrum(bases)
        eval_dim = r if r is not None and r > 0 else majority_dim
        targets = (
            list(target_encoders)
            if target_encoders is not None
            else encoder_names
        )

        with np.errstate(all="ignore"):
            for target in targets:
                x_target = np.asarray(features_dict[target], dtype=np.float64)
                centred_target = x_target - x_target.mean(
                    axis=0, keepdims=True
                )
                total_var = float(np.sum(centred_target ** 2))

                other_names = [
                    name for name in encoder_names if name != target
                ]
                blk = np.concatenate(
                    [
                        np.asarray(features_dict[name], dtype=np.float64)
                        for name in other_names
                    ],
                    axis=1,
                )
                c = blk - blk.mean(axis=0, keepdims=True)
                left, _, _ = np.linalg.svd(c, full_matrices=False)
                basis_minus_i = left[:, :eval_dim]

                proj_target = basis_minus_i.T @ centred_target
                inside_var = float(np.sum(proj_target ** 2))
                loo_share = inside_var / (total_var + 1e-12)
                loo_shares[target] = loo_share

                null_draw_shares = []
                width = x_target.shape[1]
                for _ in range(draws):
                    random_matrix = rng.standard_normal((width, eval_dim))
                    q_rand, _ = np.linalg.qr(random_matrix)
                    proj_null = centred_target @ q_rand
                    null_var = float(np.sum(proj_null ** 2))
                    null_draw_shares.append(null_var / (total_var + 1e-12))

                null_mean = float(np.mean(null_draw_shares))
                null_shares[target] = null_mean
                margins[target] = loo_share - null_mean

        mean_share = float(np.mean(list(loo_shares.values())))

        return ConsensusResult(
            spectrum=spectrum,
            majority_dim=eval_dim,
            mean_inside_variance=mean_share,
            loo_variance_shares=loo_shares,
            null_variance_shares=null_shares,
            margins_over_null=margins,
        )
