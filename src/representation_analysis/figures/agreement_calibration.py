# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Visualisation of pairwise agreement, two-step calibration, and audits.

Provides object-oriented visualizers for:
- Two-step calibrated similarity concordance across distinct clinical cohorts.
- Pairwise agreement replication with fixed-neighborhood controls (k=5).
- Calibrated cross-measure concordance across CKA, Procrustes, kNN, CKNNA.
- Downstream clinical competence vs mean partner agreement.
- Downstream clinical competence vs leave-one-out shared subspace proximity.
- Encoder leverage and standardized probe performance audits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


class AgreementCalibrationVisualizer:
    """Visualizes agreement, calibration bounds, and capability audits."""

    def __init__(self, style_font: str = "serif") -> None:
        self.style_font = style_font
        self._configure_matplotlib()

    def _configure_matplotlib(self) -> None:
        plt.rcParams.update({
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "mathtext.rm": "serif",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "figure.dpi": 180,
        })

    def plot_calibrated_cross_cohort_concordance(
        self,
        ucl_record: dict[str, Any],
        african_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot raw vs null floor vs calibrated similarity in cohorts."""
        measure_keys = ["debiased_cka", "procrustes", "mutual_knn"]
        measure_titles = ["Debiased CKA", "Procrustes", "Mutual k-NN"]

        ucl_bars, afr_bars = self._extract_cohort_calibration_bars(
            ucl_record, african_record, measure_keys
        )

        fig, axis = plt.subplots(figsize=(7.8, 5.5))
        self._draw_cohort_calibration_bars(
            axis, measure_titles, ucl_bars, afr_bars
        )

        axis.set_ylim(0, 0.88)
        axis.set_ylabel("120-Pair Mean Similarity")
        axis.set_title(
            "Cross-Cohort Calibrated Agreement (UK vs Sub-Saharan Africa)"
        )
        axis.legend(loc="upper right", frameon=True, ncol=2)
        axis.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _extract_cohort_calibration_bars(
        self,
        ucl_record: dict[str, Any],
        african_record: dict[str, Any],
        measure_keys: list[str],
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        """Extract raw, null floor, and calibrated agreement means."""
        ucl_data = {
            "raw": [
                ucl_record["measures"][m]["mean_raw"] for m in measure_keys
            ],
            "tau": [
                ucl_record["measures"][m]["mean_tau"] for m in measure_keys
            ],
            "cal": [
                ucl_record["measures"][m]["mean_calibrated"]
                for m in measure_keys
            ],
        }
        afr_data = {
            "raw": [
                african_record["measures"][m]["mean_raw"]
                for m in measure_keys
            ],
            "tau": [
                african_record["measures"][m]["mean_tau"]
                for m in measure_keys
            ],
            "cal": [
                african_record["measures"][m]["mean_calibrated"]
                for m in measure_keys
            ],
        }
        return ucl_data, afr_data

    def _draw_cohort_calibration_bars(
        self,
        axis: plt.Axes,
        measure_titles: list[str],
        ucl: dict[str, list[float]],
        afr: dict[str, list[float]],
    ) -> None:
        """Render side-by-side grouped bars for raw, floor, and calibrated."""
        x_positions = np.arange(len(measure_titles))
        bar_width = 0.14

        axis.bar(
            x_positions - 2.5 * bar_width,
            ucl["raw"],
            width=bar_width,
            color="#bfdbfe",
            edgecolor="#1d4ed8",
            label="UCL Raw (n=51)",
        )
        axis.bar(
            x_positions - 1.5 * bar_width,
            ucl["tau"],
            width=bar_width,
            color="#9ca3af",
            edgecolor="#374151",
            label="UCL Null Floor τ̄",
        )
        axis.bar(
            x_positions - 0.5 * bar_width,
            ucl["cal"],
            width=bar_width,
            color="#1d4ed8",
            label="UCL Calibrated",
        )
        axis.bar(
            x_positions + 0.5 * bar_width,
            afr["raw"],
            width=bar_width,
            color="#a7f3d0",
            edgecolor="#047857",
            label="African Raw (n=112)",
        )
        axis.bar(
            x_positions + 1.5 * bar_width,
            afr["tau"],
            width=bar_width,
            color="#d1d5db",
            edgecolor="#4b5563",
            label="African Null Floor τ̄",
        )
        axis.bar(
            x_positions + 2.5 * bar_width,
            afr["cal"],
            width=bar_width,
            color="#047857",
            label="African Calibrated",
        )

        for i in range(len(measure_titles)):
            axis.text(
                x_positions[i] - 0.5 * bar_width,
                ucl["cal"][i] + 0.012,
                f"{ucl['cal'][i]:.2f}",
                ha="center",
                fontsize=8,
                color="#1e3a8a",
                fontweight="bold",
            )
            axis.text(
                x_positions[i] + 2.5 * bar_width,
                afr["cal"][i] + 0.012,
                f"{afr['cal'][i]:.2f}",
                ha="center",
                fontsize=8,
                color="#064e3b",
                fontweight="bold",
            )

        axis.set_xticks(x_positions)
        axis.set_xticklabels(measure_titles)

    def plot_fixed_neighborhood_replication(
        self,
        ucl_k5_record: dict[str, Any],
        hc18_k5_record: dict[str, Any],
        african_k5_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot pairwise mutual k-NN similarity comparison across cohorts."""
        measure_keys = ["debiased_cka", "procrustes", "mutual_knn", "cknna"]
        measure_titles = ["Debiased CKA", "Procrustes", "Mutual k-NN", "CKNNA"]

        fig, axis = plt.subplots(figsize=(7.5, 5.5))
        x_positions = np.arange(len(measure_keys))
        bar_width = 0.24

        ucl_vals = [
            ucl_k5_record["measures"][m]["means"]["without_lineage_117"]["mean"]
            for m in measure_keys
        ]
        hc18_vals = [
            hc18_k5_record["measures"][m]["means"]["without_lineage_117"]["mean"]
            for m in measure_keys
        ]
        afr_vals = [
            african_k5_record["measures"][m]["means"]["without_lineage_117"]["mean"]
            for m in measure_keys
        ]

        axis.bar(
            x_positions - bar_width,
            ucl_vals,
            width=bar_width,
            color="#2563eb",
            label=f"UCL (n={ucl_k5_record['n_rows']}, k=5)",
        )
        axis.bar(
            x_positions,
            hc18_vals,
            width=bar_width,
            color="#d97706",
            label=f"HC18 (n={hc18_k5_record['n_rows']}, k=5)",
        )
        axis.bar(
            x_positions + bar_width,
            afr_vals,
            width=bar_width,
            color="#059669",
            label=f"African (n={african_k5_record['n_rows']}, k=5)",
        )

        for i in range(len(measure_keys)):
            axis.text(
                x_positions[i] - bar_width,
                ucl_vals[i] + 0.01,
                f"{ucl_vals[i]:.2f}",
                ha="center",
                fontsize=8,
            )
            axis.text(
                x_positions[i],
                hc18_vals[i] + 0.01,
                f"{hc18_vals[i]:.2f}",
                ha="center",
                fontsize=8,
            )
            axis.text(
                x_positions[i] + bar_width,
                afr_vals[i] + 0.01,
                f"{afr_vals[i]:.2f}",
                ha="center",
                fontsize=8,
            )

        axis.set_xticks(x_positions)
        axis.set_xticklabels(measure_titles)
        axis.set_ylim(0, 0.72)
        axis.set_ylabel("117 Non-Lineage Pair Mean")
        axis.set_title("Fixed-Neighbourhood (k=5) External Cohort Agreement")
        axis.legend(loc="upper right", frameon=True)
        axis.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def plot_calibrated_agreement_concordance(
        self,
        ucl_record: dict[str, Any],
        african_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot scatter concordance between UCL and African calibrated CKA."""
        matrix_ucl = np.array(
            ucl_record["measures"]["debiased_cka"]["calibrated_matrix_16x16"],
            dtype=float,
        )
        matrix_african = np.array(
            african_record["measures"]["debiased_cka"][
                "calibrated_matrix_16x16"
            ],
            dtype=float,
        )
        upper_triangle = np.triu_indices(16, k=1)

        values_ucl = matrix_ucl[upper_triangle]
        values_african = matrix_african[upper_triangle]
        rank_corr, p_val = spearmanr(values_ucl, values_african)

        fig, axis = plt.subplots(figsize=(7.0, 5.5))
        axis.scatter(
            values_ucl,
            values_african,
            c="#2563eb",
            alpha=0.72,
            s=42,
            edgecolors="k",
            linewidths=0.4,
            label="120 Encoder Pairs",
        )

        min_val = min(values_ucl.min(), values_african.min()) - 0.03
        max_val = max(values_ucl.max(), values_african.max()) + 0.03
        limits = [min_val, max_val]
        axis.plot(
            limits, limits, "k--", linewidth=1.2, alpha=0.6,
            label="Identity Line (y = x)",
        )

        axis.set_xlabel("UCL Calibrated Debiased CKA (n=51)")
        axis.set_ylabel("African Calibrated Debiased CKA (n=112)")
        axis.set_title(
            f"Cross-Cohort Calibrated Agreement Concordance "
            f"(ρ = {rank_corr:.3f}, p = {p_val:.2e})"
        )
        axis.legend(loc="upper left", frameon=True)
        axis.grid(True, alpha=0.25)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def plot_capability_vs_partner_agreement(
        self,
        swept_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot downstream clinical probing accuracy vs mean agreement."""
        encoder_names = swept_record["encoder_order"]
        cap_dict = swept_record["capabilities"]["fewshot_10pct"]
        capabilities_10 = np.array([
            cap_dict["capability_per_encoder"][e] for e in encoder_names
        ])
        cka_dict = cap_dict["measures"]["debiased_cka"]
        agreements_cka = np.array([
            cka_dict["mean_agreement_per_encoder"][e] for e in encoder_names
        ])

        fig, axis = plt.subplots(figsize=(7.5, 5.5))

        for i, encoder in enumerate(encoder_names):
            color = (
                "#dc2626" if encoder == "MOFO"
                else ("#d97706" if encoder == "SD-DIFT" else "#2563eb")
            )
            marker = (
                "D" if encoder == "MOFO"
                else ("*" if encoder == "SD-DIFT" else "o")
            )
            size = 100 if encoder in ("MOFO", "SD-DIFT") else 65
            axis.scatter(
                capabilities_10[i],
                agreements_cka[i],
                c=color,
                marker=marker,
                s=size,
                edgecolors="k",
                linewidths=0.5,
                zorder=4,
            )
            axis.annotate(
                encoder,
                (capabilities_10[i], agreements_cka[i]),
                xytext=(5, 3),
                textcoords="offset points",
                fontsize=8.5,
                fontweight=(
                    "bold" if encoder in ("MOFO", "SD-DIFT") else "normal"
                ),
            )

        spearman_val = cka_dict["spearman"]["value"]
        pearson_val = cka_dict["pearson_secondary"]["value"]

        axis.set_xlabel(
            "Few-Shot Plane Balanced Accuracy (10% Training Patients)"
        )
        axis.set_ylabel("Mean Partner Debiased CKA (Across 15 Partners)")
        axis.set_title(
            f"Clinical Competence vs Model Agreement "
            f"(Spearman ρ = {spearman_val:.3f}, Pearson r = {pearson_val:.3f})"
        )
        axis.grid(True, alpha=0.25)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def plot_capability_rank_vs_linear_correlations(
        self,
        swept_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot rank vs linear correlations and pair-bottleneck capability."""
        measure_keys = ["debiased_cka", "procrustes", "mutual_knn", "cknna"]
        measure_titles = ["Debiased CKA", "Procrustes", "Mutual k-NN", "CKNNA"]

        fig, axis = plt.subplots(figsize=(7.8, 5.5))
        x_positions = np.arange(len(measure_keys))
        bar_width = 0.20

        caps = swept_record["capabilities"]
        spearman_5 = [
            caps["fewshot_5pct"]["measures"][m]["spearman"]["value"]
            for m in measure_keys
        ]
        spearman_10 = [
            caps["fewshot_10pct"]["measures"][m]["spearman"]["value"]
            for m in measure_keys
        ]
        pearson_10 = [
            caps["fewshot_10pct"]["measures"][m]["pearson_secondary"]["value"]
            for m in measure_keys
        ]
        pair_lower_10 = [
            caps["fewshot_10pct"]["measures"][m]["pair_level"]["cap_lower"][
                "spearman"
            ]
            for m in measure_keys
        ]

        axis.bar(
            x_positions - 1.5 * bar_width,
            spearman_5,
            width=bar_width,
            color="#93c5fd",
            label="Encoder Spearman ρ (5% Support)",
        )
        axis.bar(
            x_positions - 0.5 * bar_width,
            spearman_10,
            width=bar_width,
            color="#2563eb",
            label="Encoder Spearman ρ (10% Support)",
        )
        axis.bar(
            x_positions + 0.5 * bar_width,
            pearson_10,
            width=bar_width,
            color="#f59e0b",
            label="Encoder Pearson r (10% Support)",
        )
        axis.bar(
            x_positions + 1.5 * bar_width,
            pair_lower_10,
            width=bar_width,
            color="#059669",
            label="120-Pair min(cap_i, cap_j) Spearman ρ (10%)",
        )

        min_detectable = swept_record["support_values"][
            "min_detectable_abs_rho_16enc_80pc_power_alpha05"
        ]
        axis.axhline(
            min_detectable,
            color="#dc2626",
            linestyle="--",
            linewidth=1.4,
            label=f"80% Power Min Detectable |ρ| ({min_detectable:.2f})",
        )
        axis.axhline(0.0, color="k", linewidth=0.8)

        axis.set_xticks(x_positions)
        axis.set_xticklabels(measure_titles)
        axis.set_ylim(-0.1, 0.80)
        axis.set_ylabel("Correlation Coefficient")
        axis.set_title("Rank vs Linear & Pair-Bottleneck Correlations")
        axis.legend(loc="upper left", frameon=True)
        axis.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def plot_encoder_influence_and_performance_audit(
        self,
        swept_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot leave-one-out leverage and capability z-scores."""
        encoder_names = swept_record["encoder_order"]
        supp = swept_record["support_values"]
        z_cap10 = np.array([
            supp["capability_z_scores_vs_other_15"]["fewshot_10pct"][e]
            for e in encoder_names
        ])
        z_agr_cka = np.array([
            supp["agreement_z_scores_vs_other_15"]["debiased_cka"][e]
            for e in encoder_names
        ])

        fig, axis = plt.subplots(figsize=(7.5, 5.5))

        for i, encoder in enumerate(encoder_names):
            is_outlier = abs(z_cap10[i]) > 2.0 or abs(z_agr_cka[i]) > 2.0
            color = "#dc2626" if is_outlier else "#2563eb"
            axis.scatter(
                z_cap10[i],
                z_agr_cka[i],
                c=color,
                s=68,
                edgecolors="k",
                linewidths=0.5,
                zorder=4,
            )
            axis.annotate(
                encoder,
                (z_cap10[i], z_agr_cka[i]),
                xytext=(5, 3),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold" if is_outlier else "normal",
            )

        axis.axvline(-2.0, color="#dc2626", linestyle=":", linewidth=1.2)
        axis.axvline(2.0, color="#dc2626", linestyle=":", linewidth=1.2)
        axis.axhline(
            -2.0,
            color="#dc2626",
            linestyle=":",
            linewidth=1.2,
            label="±2 SD Outlier Threshold",
        )
        axis.axhline(2.0, color="#dc2626", linestyle=":", linewidth=1.2)

        axis.set_xlabel(
            "Capability Z-Score vs Other 15 Encoders (10% Few-Shot)"
        )
        axis.set_ylabel(
            "Agreement Z-Score vs Other 15 Encoders (Debiased CKA)"
        )
        axis.set_title("Leave-One-Out Influence & Leverage Outlier Audit")
        axis.legend(loc="lower right", frameon=True)
        axis.grid(True, alpha=0.25)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
