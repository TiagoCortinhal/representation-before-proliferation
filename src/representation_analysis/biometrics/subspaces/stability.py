# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Leave-one-encoder-out shared-subspace stability and external cohort matching."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...config import Config
from ...experiments.capacity.resnet_series import PANEL_ENCODERS
from ...measures.consensus import ConsensusSubspaceExtractor
from ...measures.probes import balanced_accuracy, fit_linear
from .diagnostics import ComplementSubspaceChecker, _round_or_none


def derive_shared_rank(
    views: dict[str, np.ndarray], encoders: list[str]
) -> int:
    """Compute majority-crossing shared rank across the given encoder views."""
    bases = {}
    for name in encoders:
        q_mat, _ = np.linalg.qr(np.asarray(views[name], dtype=np.float64))
        bases[name] = q_mat
    _, majority_dim = ConsensusSubspaceExtractor().compute_spectrum(bases)
    return int(majority_dim)


class SharedSubspaceStabilityAnalyzer:
    """Evaluates leave-one-encoder-out stability of the 34-d consensus subspace.

    Computes principal-angle overlap `||U_loo^T U_all||_F^2 / d`, mean and max
    principal angles in degrees, 15-encoder derived shared rank, and out-of-fold
    plane decoding accuracy deltas when each encoder is dropped in turn.
    """

    def __init__(
        self,
        config: Config | None = None,
        panel_encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.panel_encoders = panel_encoders

    @staticmethod
    def principal_angle_agreement(
        u_loo: np.ndarray, u_all: np.ndarray
    ) -> dict[str, float]:
        """Compute subspace overlap and principal angles in degrees."""
        cross = u_loo.T @ u_all
        sing = np.linalg.svd(cross, compute_uv=False)
        cos = np.clip(sing, 0.0, 1.0)
        angles_deg = np.degrees(np.arccos(cos))
        d_dim = u_all.shape[1]
        return {
            "subspace_overlap": round(float(np.sum(cos**2) / d_dim), 6),
            "mean_principal_angle_deg": round(float(np.mean(angles_deg)), 6),
            "max_principal_angle_deg": round(float(np.max(angles_deg)), 6),
            "min_cosine": round(float(np.min(cos)), 6),
            "mean_cosine": round(float(np.mean(cos)), 6),
        }

    @staticmethod
    def decode_consensus_planes(
        consensus_coords: np.ndarray,
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        seed: int = 0,
    ) -> float:
        """Decode plane balanced accuracy from consensus coordinates."""
        _ = seed
        pred = np.empty(len(plane_labels), dtype=object)
        for fold in range(n_folds):
            held = fold_of_row == fold
            fitted = fit_linear(
                consensus_coords[~held],
                plane_labels[~held],
                c_val=0.1,
                max_iter=2000,
                rescale=True,
            )
            pred[held] = fitted.predict(consensus_coords[held])
        return float(
            balanced_accuracy(plane_labels.astype(str), pred.astype(str))
        )

    def evaluate_leave_one_out(
        self,
        views: dict[str, np.ndarray],
        plane_labels: np.ndarray,
        fold_of_row: np.ndarray,
        n_folds: int,
        shared_dim_d: int = 34,
        scored_encoders: list[str] | tuple[str, ...] | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run leave-one-encoder-out stability across all scored encoders."""
        scored = (
            list(scored_encoders)
            if scored_encoders is not None
            else list(self.panel_encoders)
        )
        u_all = ComplementSubspaceChecker.consensus_basis(
            views, self.panel_encoders, shared_dim_d
        )
        full_derived_crossing = int(
            derive_shared_rank(views, list(self.panel_encoders))
        )
        full_decode = self.decode_consensus_planes(
            u_all, plane_labels, fold_of_row, n_folds, seed
        )

        per_encoder: dict[str, Any] = {}
        for held in scored:
            remaining = tuple(x for x in self.panel_encoders if x != held)
            u_loo = ComplementSubspaceChecker.consensus_basis(
                views, remaining, shared_dim_d
            )
            agreement = self.principal_angle_agreement(u_loo, u_all)
            loo_derived_crossing = int(
                derive_shared_rank(
                    {x: views[x] for x in remaining}, list(remaining)
                )
            )
            loo_decode = self.decode_consensus_planes(
                u_loo, plane_labels, fold_of_row, n_folds, seed
            )
            per_encoder[held] = {
                "crossing": {
                    "majority_crossing_fixed_d": shared_dim_d,
                    "derived_crossing_fifteen_encoders": loo_derived_crossing,
                    "derived_crossing_sixteen_encoders": full_derived_crossing,
                },
                "principal_angle_agreement": agreement,
                "plane_decodability": {
                    "consensus_plane_acc_leave_one_out": round(loo_decode, 6),
                    "consensus_plane_acc_full_sixteen": round(full_decode, 6),
                    "delta_leave_one_out_minus_full": round(
                        float(loo_decode - full_decode), 6
                    ),
                },
            }

        overlaps = [
            per_encoder[x]["principal_angle_agreement"]["subspace_overlap"]
            for x in scored
        ]
        mean_angles = [
            per_encoder[x]["principal_angle_agreement"][
                "mean_principal_angle_deg"
            ]
            for x in scored
        ]
        max_angles = [
            per_encoder[x]["principal_angle_agreement"][
                "max_principal_angle_deg"
            ]
            for x in scored
        ]
        deltas = {
            x: per_encoder[x]["plane_decodability"][
                "delta_leave_one_out_minus_full"
            ]
            for x in scored
        }
        crossings = [
            per_encoder[x]["crossing"]["derived_crossing_fifteen_encoders"]
            for x in scored
        ]
        most_decode = min(deltas, key=lambda k: deltas[k]) if deltas else None
        least_overlap = (
            min(scored, key=lambda k: overlaps[scored.index(k)])
            if scored
            else None
        )

        summary = {
            "subspace_overlap_median": _round_or_none(
                float(np.median(overlaps)) if overlaps else None
            ),
            "subspace_overlap_range": (
                [
                    round(float(np.min(overlaps)), 6),
                    round(float(np.max(overlaps)), 6),
                ]
                if overlaps
                else None
            ),
            "mean_principal_angle_deg_median": _round_or_none(
                float(np.median(mean_angles)) if mean_angles else None
            ),
            "max_principal_angle_deg_over_rounds": _round_or_none(
                float(np.max(max_angles)) if max_angles else None
            ),
            "derived_crossing_fifteen_range": (
                [int(np.min(crossings)), int(np.max(crossings))]
                if crossings
                else None
            ),
            "derived_crossing_sixteen": full_derived_crossing,
            "plane_decodability_delta_median": _round_or_none(
                float(np.median(list(deltas.values()))) if deltas else None
            ),
            "plane_decodability_delta_range": (
                [
                    round(float(np.min(list(deltas.values()))), 6),
                    round(float(np.max(list(deltas.values()))), 6),
                ]
                if deltas
                else None
            ),
            "encoder_whose_removal_drops_decodability_most": most_decode,
            "encoder_whose_removal_turns_subspace_most": least_overlap,
        }
        return {
            "full_sixteen": {
                "majority_crossing_fixed_d": shared_dim_d,
                "derived_crossing_sixteen_encoders": full_derived_crossing,
                "consensus_plane_acc_full_sixteen": round(full_decode, 6),
            },
            "per_encoder": per_encoder,
            "summary": summary,
        }
