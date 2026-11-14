# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Decomposition of encoder representations into low-level image statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from ...config import frozen, pair_sets
from ...measures import spaces


class PixelReferenceDecompositionAnalyzer:
    """Decomposes per-encoder variance into low-level image statistics."""

    def __init__(
        self,
        pixel_reference_record: dict[str, Any],
        *,
        cohort_label: str = "FP_BIOMETRIC_natural",
        space_dir: str | Path | None = None,
    ) -> None:
        self.pixel_reference_record = pixel_reference_record
        self.cohort_label = cohort_label
        self.space_dir = space_dir

    def analyze(self) -> dict[str, Any]:
        """Compute explained variance R^2 of top feature PCs from stats."""
        from ...experiments.frames.image_stats import (
            compute_cohort_image_stats,
        )

        _, features_by_encoder, frame_rows = spaces.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        image_stats_raw, stat_names = compute_cohort_image_stats(
            cohort=frozen.cohort_of(self.cohort_label), rows=frame_rows
        )
        standardized_stats = StandardScaler().fit_transform(image_stats_raw)

        per_encoder_r2: dict[str, float] = {}
        for encoder in pair_sets.PANEL:
            encoder_features = features_by_encoder[encoder]
            top_pcs = encoder_features[:, :5]
            ridge_reg = Ridge(alpha=10.0).fit(standardized_stats, top_pcs)
            predicted_pcs = ridge_reg.predict(standardized_stats)
            per_encoder_r2[encoder] = float(
                r2_score(
                    top_pcs, predicted_pcs, multioutput="variance_weighted"
                )
            )

        return {
            "name": "pixel_reference_decomposition",
            "cohort_label": self.cohort_label,
            "statistic_names": stat_names,
            "image_stats_r2_top5_pcs": per_encoder_r2,
            "pixel_reference_summary": self.pixel_reference_record.get(
                "per_encoder", {}
            ),
        }
