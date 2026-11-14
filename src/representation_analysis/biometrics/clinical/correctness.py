# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Pairwise agreement conditioned on downstream classification correctness."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from representation_analysis.config import pair_sets
from representation_analysis.measures import calibration, probes, space_store


class CorrectnessConditioningAnalyzer:
    """Evaluates agreement on jointly-correct vs any-wrong frames."""

    def __init__(
        self,
        cohort_label: str = "FP_BIOMETRIC_natural",
        *,
        space_dir: str | Path | None = None,
        oof_dir: str | Path | None = None,
    ) -> None:
        self.cohort_label = cohort_label
        self.space_dir = space_dir
        self.oof_dir = oof_dir

    def analyze(self) -> dict[str, Any]:
        """Compute conditional CKA and Procrustes agreement by prediction."""
        _, features_by_encoder, frame_rows = space_store.load(
            self.cohort_label, kind="primary", space_dir=self.space_dir
        )
        oof_records = probes.load_p3_oof(
            self.cohort_label, target="plane", oof_dir=self.oof_dir
        )

        pairs, cka_diffs, proc_diffs = self._evaluate_all_pairs(
            features_by_encoder, oof_records
        )

        return {
            "name": "correctness_conditioning",
            "cohort_label": self.cohort_label,
            "n_frames": int(frame_rows.size),
            "cka_diff_partition": pair_sets.partition(cka_diffs),
            "procrustes_diff_partition": pair_sets.partition(proc_diffs),
            "pairs": pairs,
        }

    def _evaluate_all_pairs(
        self,
        features_by_encoder: dict[str, np.ndarray],
        oof_records: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
        """Evaluate agreement differences between correct and wrong frames."""
        pairs: dict[str, Any] = {}
        cka_diffs: dict[str, float] = {}
        proc_diffs: dict[str, float] = {}

        for enc_a, enc_b in pair_sets.ALL_PAIRS:
            pair_key = f"{enc_a}__{enc_b}"
            corr_a = oof_records["linear"][enc_a]["correct"]
            corr_b = oof_records["linear"][enc_b]["correct"]

            joint_corr = np.nonzero(corr_a & corr_b)[0]
            any_wrong = np.nonzero(~(corr_a & corr_b))[0]
            if joint_corr.size < 10 or any_wrong.size < 10:
                continue

            res = self._evaluate_pair_split(
                features_by_encoder[enc_a],
                features_by_encoder[enc_b],
                joint_corr,
                any_wrong,
            )
            cka_diffs[pair_key] = res["cka_diff"]
            proc_diffs[pair_key] = res["procrustes_diff"]
            pairs[pair_key] = res

        return pairs, cka_diffs, proc_diffs

    def _evaluate_pair_split(
        self,
        features_a: np.ndarray,
        features_b: np.ndarray,
        jointly_correct_indices: np.ndarray,
        any_incorrect_indices: np.ndarray,
    ) -> dict[str, Any]:
        features_a_correct = features_a[jointly_correct_indices]
        features_b_correct = features_b[jointly_correct_indices]
        features_a_wrong = features_a[any_incorrect_indices]
        features_b_wrong = features_b[any_incorrect_indices]

        # Centered Gram matrices for subset CKA
        gram_a_correct = calibration.centred_gram(features_a_correct)
        gram_b_correct = calibration.centred_gram(features_b_correct)
        gram_a_wrong = calibration.centred_gram(features_a_wrong)
        gram_b_wrong = calibration.centred_gram(features_b_wrong)

        cka_correct = calibration.cka_from_grams(
            gram_a_correct, gram_b_correct
        )
        cka_wrong = calibration.cka_from_grams(gram_a_wrong, gram_b_wrong)

        procrustes_correct = calibration.procrustes_similarity(
            features_a_correct, features_b_correct
        )
        procrustes_wrong = calibration.procrustes_similarity(
            features_a_wrong, features_b_wrong
        )

        return {
            "n_both_correct": int(jointly_correct_indices.size),
            "n_any_wrong": int(any_incorrect_indices.size),
            "cka_both_correct": cka_correct,
            "cka_any_wrong": cka_wrong,
            "cka_diff": cka_correct - cka_wrong,
            "procrustes_both_correct": procrustes_correct,
            "procrustes_any_wrong": procrustes_wrong,
            "procrustes_diff": procrustes_correct - procrustes_wrong,
        }
