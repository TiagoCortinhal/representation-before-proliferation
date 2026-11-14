# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Table 2 benchmark replication: mutual k-NN agreement against literature.

Replicates the cross-encoder agreement benchmark (Table 2) comparing mutual
k-NN overlap against published same-recipe radiology baselines (Tayebi Arasteh
et al. 2026):
  - Standardized 150-component PCA space (main representation analysis space)
  - Preprocessing-matched native features under cosine distance
  - Excluding same-patient neighbours from candidate neighbourhoods

Deterministic evaluation uses stable argsort and 12-decimal precision rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Sequence

import numpy as np

from ...measures.alignment import (
    mutual_knn_score,
    same_patient_excluding_knn_score,
)

PUBLISHED_BENCHMARKS = {
    "source": (
        "Tayebi Arasteh et al. 2026, chest radiographs, mutual k-NN, "
        "k=10, n=2500"
    ),
    "overall_mean": 0.091,
    "overall_sd": 0.009,
    "overall_enrichment": 22.7,
    "same_recipe_pair_uni_phikon": 0.245,
    "random_network": 0.036,
}


@dataclass(frozen=True)
class BenchmarkRow:
    """Summary of a single Table 2 evaluation row."""

    measure: str
    mean: float
    sd: float
    chance: float
    enrichment_over_chance: float
    k: int
    n: int
    draws: int
    space_method: str
    per_draw: list[float]


@dataclass(frozen=True)
class BenchmarkResult:
    """Full results object for Table 2 benchmark replication."""

    cohort: str
    n_encoders: int
    n_pairs: int
    encoder_order: list[str]
    primary_row: BenchmarkRow
    preprocessing_matched_row: BenchmarkRow
    same_patient_excluded_row: BenchmarkRow
    published_reference: dict


class BenchmarkReplication:
    """Orchestrates the published Table 2 mutual k-NN benchmark replication."""

    def __init__(
        self,
        k: int = 10,
        n_draw: int = 2500,
        n_draws: int = 20,
        seed: int = 0,
    ):
        self.k = int(k)
        self.n_draw = int(n_draw)
        self.n_draws = int(n_draws)
        self.seed = int(seed)

    @staticmethod
    def draw_patient_disjoint_subset(
        patient_ids: np.ndarray,
        target_size: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw patient-disjoint frame indices until target_size is reached."""
        pats = list(dict.fromkeys(patient_ids.tolist()))
        rng.shuffle(pats)

        by_patient = {}
        for idx, pat in enumerate(patient_ids):
            by_patient.setdefault(pat, []).append(idx)

        chosen = []
        count = 0
        for pat in pats:
            if count >= target_size:
                break
            indices = by_patient[pat]
            chosen.extend(indices)
            count += len(indices)

        return np.array(chosen[:target_size], dtype=np.int64)

    def run(
        self,
        features_standardized: dict[str, np.ndarray],
        features_raw: dict[str, np.ndarray],
        patient_ids: np.ndarray,
        cohort: str = "FETAL_PLANES",
        encoder_order: Sequence[str] | None = None,
    ) -> BenchmarkResult:
        """Run Table 2 replication over standardized and raw feature sets."""
        if encoder_order is None:
            order = sorted(features_standardized.keys())
        else:
            order = list(encoder_order)

        n_models = len(order)
        n_pairs = n_models * (n_models - 1) // 2
        pairs = list(itertools.combinations(order, 2))

        pats = np.asarray(patient_ids)
        total_rows = len(pats)
        rng = np.random.default_rng(self.seed)

        # Standard analytical chance without exclusion
        chance_primary = float(self.k / max(self.n_draw - 1, 1))

        # 1. Primary standardized space draws
        draw_scores_primary = []
        draw_scores_raw = []
        draw_scores_excluded = []
        draw_chances_excluded = []

        # Pre-normalize raw features once
        raw_normed = {}
        for name in order:
            f_raw = np.asarray(features_raw[name], dtype=np.float64)
            denom = np.linalg.norm(f_raw, axis=1, keepdims=True) + 1e-12
            raw_normed[name] = f_raw / denom

        try:
            import torch
            use_torch = True
        except ImportError:
            use_torch = False

        for _ in range(self.n_draws):
            draw_idx = self.draw_patient_disjoint_subset(
                pats, self.n_draw, rng
            )
            pats_draw = pats[draw_idx]
            n_samples = len(draw_idx)
            same_patient = pats_draw[:, None] == pats_draw[None, :]

            knns_prim: dict[str, np.ndarray] = {}
            knns_raw: dict[str, np.ndarray] = {}
            knns_ex: dict[str, np.ndarray] = {}

            if use_torch:
                same_t = torch.from_numpy(same_patient)
                for name in order:
                    # 1. Primary standardized
                    f_p = torch.from_numpy(
                        np.asarray(
                            features_standardized[name][draw_idx],
                            dtype=np.float64,
                        )
                    )
                    sim_p = (f_p @ f_p.T).fill_diagonal_(-1e8)
                    sim_p = torch.round(sim_p * 1e12) / 1e12
                    kp = sim_p.argsort(
                        dim=1, descending=True, stable=True
                    )[:, : self.k]
                    knns_prim[name] = kp.cpu().numpy()

                    # 2. Raw native cosine
                    f_r = torch.from_numpy(raw_normed[name][draw_idx])
                    sim_r = (f_r @ f_r.T).fill_diagonal_(-1e8)
                    sim_r = torch.round(sim_r * 1e12) / 1e12
                    kr = sim_r.argsort(
                        dim=1, descending=True, stable=True
                    )[:, : self.k]
                    knns_raw[name] = kr.cpu().numpy()

                    # 3. Excluding same-patient neighbours
                    sim_ex = sim_r.clone()
                    sim_ex[same_t] = -1e8
                    ke = sim_ex.argsort(
                        dim=1, descending=True, stable=True
                    )[:, : self.k]
                    knns_ex[name] = ke.cpu().numpy()
            else:
                with np.errstate(all="ignore"):
                    for name in order:
                        f_prim = np.asarray(
                            features_standardized[name][draw_idx],
                            dtype=np.float64,
                        )
                        sim_p = f_prim @ f_prim.T
                        np.fill_diagonal(sim_p, -1e18)
                        kp = np.argsort(
                            -np.round(sim_p, 12), axis=1, kind="stable"
                        )[:, : self.k]
                        knns_prim[name] = kp

                        f_r = raw_normed[name][draw_idx]
                        sim_r = f_r @ f_r.T
                        np.fill_diagonal(sim_r, -1e18)
                        kr = np.argsort(
                            -np.round(sim_r, 12), axis=1, kind="stable"
                        )[:, : self.k]
                        knns_raw[name] = kr

                        sim_ex = sim_r.copy()
                        sim_ex[same_patient] = -1e18
                        ke = np.argsort(
                            -np.round(sim_ex, 12), axis=1, kind="stable"
                        )[:, : self.k]
                        knns_ex[name] = ke

            # Pairwise overlaps via fast 10x10 broadcasting
            pair_vals_prim = []
            pair_vals_raw = []
            pair_vals_ex = []
            denom = float(n_samples * self.k)

            for m1, m2 in pairs:
                k1_p, k2_p = knns_prim[m1], knns_prim[m2]
                ov_p = float((k1_p[:, :, None] == k2_p[:, None, :]).sum()) / denom

                k1_r, k2_r = knns_raw[m1], knns_raw[m2]
                ov_r = float((k1_r[:, :, None] == k2_r[:, None, :]).sum()) / denom

                k1_e, k2_e = knns_ex[m1], knns_ex[m2]
                ov_e = float((k1_e[:, :, None] == k2_e[:, None, :]).sum()) / denom

                pair_vals_prim.append(ov_p)
                pair_vals_raw.append(ov_r)
                pair_vals_ex.append(ov_e)

            draw_scores_primary.append(float(np.mean(pair_vals_prim)))
            draw_scores_raw.append(float(np.mean(pair_vals_raw)))
            draw_scores_excluded.append(float(np.mean(pair_vals_ex)))

            eligible = n_samples - 1 - (same_patient.sum(axis=1) - 1)
            ch_ex = float(np.mean(self.k / np.maximum(eligible, 1)))
            draw_chances_excluded.append(ch_ex)

        # Compile rows
        m_prim = float(np.mean(draw_scores_primary))
        sd_prim = float(np.std(draw_scores_primary, ddof=1))
        row_primary = BenchmarkRow(
            measure="mutual k-NN",
            mean=m_prim,
            sd=sd_prim,
            chance=chance_primary,
            enrichment_over_chance=m_prim / chance_primary,
            k=self.k,
            n=self.n_draw,
            draws=self.n_draws,
            space_method="standardised 150-component space",
            per_draw=draw_scores_primary,
        )

        m_raw = float(np.mean(draw_scores_raw))
        sd_raw = float(np.std(draw_scores_raw, ddof=1))
        row_raw = BenchmarkRow(
            measure="mutual k-NN",
            mean=m_raw,
            sd=sd_raw,
            chance=chance_primary,
            enrichment_over_chance=m_raw / chance_primary,
            k=self.k,
            n=self.n_draw,
            draws=self.n_draws,
            space_method=(
                "raw pooled native features, L2-normalized, cosine distance"
            ),
            per_draw=draw_scores_raw,
        )

        m_ex = float(np.mean(draw_scores_excluded))
        sd_ex = float(np.std(draw_scores_excluded, ddof=1))
        ch_ex_mean = float(np.mean(draw_chances_excluded))
        row_excluded = BenchmarkRow(
            measure="mutual k-NN (excluding same-patient neighbours)",
            mean=m_ex,
            sd=sd_ex,
            chance=ch_ex_mean,
            enrichment_over_chance=m_ex / ch_ex_mean,
            k=self.k,
            n=self.n_draw,
            draws=self.n_draws,
            space_method=(
                "raw pooled features under cosine, excluding same-patient "
                "neighbours"
            ),
            per_draw=draw_scores_excluded,
        )

        return BenchmarkResult(
            cohort=cohort,
            n_encoders=n_models,
            n_pairs=n_pairs,
            encoder_order=order,
            primary_row=row_primary,
            preprocessing_matched_row=row_raw,
            same_patient_excluded_row=row_excluded,
            published_reference=PUBLISHED_BENCHMARKS,
        )
