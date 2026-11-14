# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Granularity hierarchy analysis across anatomical and acquisition levels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from representation_analysis.config import pair_sets
from representation_analysis.inputs import frame_lists, patient_unit
from representation_analysis.measures import calibration, space_store


class CentroidComputer:
    """Computes mean-centered representations aggregated by groupings."""

    def __init__(
        self,
        min_count: int = 1,
        excluded_labels: set[str] | None = None,
    ) -> None:
        default_excluded = {"Unknown", "Other", "", "nan", "None"}
        self.excluded_labels = (
            default_excluded if excluded_labels is None else excluded_labels
        )
        self.min_count = min_count

    def compute(
        self,
        features_by_encoder: dict[str, np.ndarray],
        group_labels: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], list[str]]:
        """Compute mean-centered group centroid matrices for each encoder."""
        string_labels = np.asarray(group_labels).astype(str)

        # Identify unique labels meeting minimum count requirements
        unique_valid_labels = sorted([
            label for label in np.unique(string_labels)
            if (
                label not in self.excluded_labels
                and int(np.sum(string_labels == label)) >= self.min_count
            )
        ])

        centroids_by_encoder: dict[str, np.ndarray] = {}
        for encoder_name, feature_matrix in features_by_encoder.items():
            centered_features = feature_matrix - feature_matrix.mean(
                axis=0, keepdims=True
            )
            centroid_rows = [
                centered_features[string_labels == label].mean(axis=0)
                for label in unique_valid_labels
            ]
            centroids_by_encoder[encoder_name] = np.stack(
                centroid_rows, axis=0
            )

        return centroids_by_encoder, unique_valid_labels


class GranularityLadderAnalyzer:
    """Evaluates agreement escalation across granularity levels."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_natural",
        *,
        space_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.space_dir = space_dir
        self.centroid_computer = CentroidComputer()

    def analyze(self) -> dict[str, Any]:
        """Run the granularity hierarchy evaluation across all levels."""
        _, features_by_encoder, frame_rows = space_store.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        frame_metadata = frame_lists.read(self.cohort_label)
        patient_groups, _ = patient_unit.apply(
            frame_metadata["patient_id"], frame_metadata["row_index"]
        )

        # Assemble feature representations for each hierarchy level
        granularity_levels = self._build_granularity_levels(
            features_by_encoder,
            frame_metadata,
            patient_groups,
            int(frame_rows.size),
        )

        results_by_level: dict[str, Any] = {}
        for level_name, (matrices, n_units) in granularity_levels.items():
            results_by_level[level_name] = self._evaluate_level(
                matrices, n_units
            )

        return {
            "name": "granularity_hierarchy",
            "cohort_label": self.cohort_label,
            "levels": results_by_level,
        }

    def _build_granularity_levels(
        self,
        features_by_encoder: dict[str, np.ndarray],
        frame_metadata: dict[str, Any],
        patient_groups: np.ndarray,
        num_frames: int,
    ) -> dict[str, tuple[dict[str, np.ndarray], int]]:
        levels: dict[str, tuple[dict[str, np.ndarray], int]] = {
            "frame": (features_by_encoder, num_frames),
        }
        patient_centroids, unique_pts = CentroidComputer(
            min_count=1
        ).compute(features_by_encoder, patient_groups)
        levels["patient"] = (patient_centroids, len(unique_pts))

        self._build_subplane_centroids(
            levels, features_by_encoder, frame_metadata
        )
        self._build_metadata_centroids(
            levels, features_by_encoder, frame_metadata
        )
        return levels

    def _build_subplane_centroids(
        self,
        levels: dict[str, tuple[dict[str, np.ndarray], int]],
        features_by_encoder: dict[str, np.ndarray],
        frame_metadata: dict[str, Any],
    ) -> None:
        """Compute subplane centroids on fetal brain frames if present."""
        if "sub_plane" not in frame_metadata:
            return
        brain_mask = (
            np.asarray(frame_metadata["plane"]).astype(str) == "Fetal brain"
        )
        brain_features = {
            e: feats[brain_mask] for e, feats in features_by_encoder.items()
        }
        computer = CentroidComputer(
            min_count=10,
            excluded_labels={"Unknown", "Other", "Not a Brain", ""},
        )
        centroids, unique_vals = computer.compute(
            brain_features,
            np.asarray(frame_metadata["sub_plane"])[brain_mask],
        )
        if len(unique_vals) >= 3:
            levels["sub_plane_brain"] = (centroids, len(unique_vals))

    def _build_metadata_centroids(
        self,
        levels: dict[str, tuple[dict[str, np.ndarray], int]],
        features_by_encoder: dict[str, np.ndarray],
        frame_metadata: dict[str, Any],
    ) -> None:
        """Compute scanner, operator, and plane centroid levels."""
        for col in ("scanner", "operator", "plane"):
            if col in frame_metadata:
                centroids, unique_vals = CentroidComputer(
                    min_count=30
                ).compute(features_by_encoder, frame_metadata[col])
                if len(unique_vals) >= 3:
                    levels[col] = (centroids, len(unique_vals))

    def _evaluate_level(
        self,
        encoder_matrices: dict[str, np.ndarray],
        num_units: int,
    ) -> dict[str, Any]:
        debiased_cka_values: dict[str, float] = {}
        procrustes_values: dict[str, float] = {}

        # Compute pairwise representational similarity across all model pairs
        for encoder_a, encoder_b in pair_sets.ALL_PAIRS:
            pair_key = f"{encoder_a}__{encoder_b}"
            procrustes_values[pair_key] = calibration.procrustes_similarity(
                encoder_matrices[encoder_a], encoder_matrices[encoder_b]
            )

            # Use debiased CKA when sufficient sample size is available
            if num_units >= 4:
                gram_a = calibration.centred_gram(
                    encoder_matrices[encoder_a]
                )
                gram_b = calibration.centred_gram(
                    encoder_matrices[encoder_b]
                )
                debiased_cka_values[pair_key] = calibration.cka_from_grams(
                    gram_a, gram_b
                )
            else:
                debiased_cka_values[pair_key] = calibration.biased_cka(
                    encoder_matrices[encoder_a], encoder_matrices[encoder_b]
                )

        return {
            "n_units": int(num_units),
            "debiased_cka": pair_sets.partition(debiased_cka_values),
            "procrustes": pair_sets.partition(procrustes_values),
        }
