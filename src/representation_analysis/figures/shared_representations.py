# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
# <tiago.cortinhal@icloud.com>
"""Visualisation of shared representation audits, invariances, and spectrum properties.

Provides visualizers for:
- Multi-draw latent invariance under batch and sample-order permutations.
- Partner agreement shift across representation variants.
- Participation ratio vs top-component variance spectrum gates.
- Feature normalization sensitivity and cross-node audit checks.
- Representation agreement escalation across granularity hierarchies.
- Compute hours budget for full data augmentation suites.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class SharedRepresentationVisualizer:
    """Visualizes shared representation invariances and spectrum quality gates."""

    def __init__(self, style_font: str = "serif") -> None:
        self.style_font = style_font
        self._configure_matplotlib()

    def _configure_matplotlib(self) -> None:
        """Set uniform publishing typographic and figure defaults."""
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

    def plot_multi_draw_invariance(
        self,
        verification_record: dict[str, Any],
        checks_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot batch-size and sample-order invariance verification on log scale."""
        conditions = ["reversed_order", "half_batch", "double_batch"]
        condition_labels = [
            "Reversed Order\n(batch=16)",
            "Half Batch\n(batch=8)",
            "Double Batch\n(batch=32)",
            "Determinism A vs B\n(n=12,400)",
        ]

        deviations = self._extract_invariance_deviations(
            verification_record, checks_record, conditions
        )
        thresholds = {
            "spread": verification_record.get(
                "independent_ensemble_spread", 0.052
            ),
            "old_scale": verification_record.get("old_mode_scale", 0.0012),
        }

        fig, axis = plt.subplots(figsize=(7.5, 5.5))
        self._draw_invariance_bars_and_thresholds(
            axis, condition_labels, deviations, thresholds
        )

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _extract_invariance_deviations(
        self,
        verification_record: dict[str, Any],
        checks_record: dict[str, Any],
        conditions: list[str],
    ) -> dict[str, list[float]]:
        """Extract numerical error metrics across batch/order permutations."""
        cond_map = verification_record["conditions"]
        det_diff = max(
            checks_record.get("determinism_AB_max_abs_diff", 0.0), 1e-10
        )
        det_cos = max(
            1.0 - checks_record.get("determinism_AB_min_cosine", 1.0), 1e-10
        )

        max_elem = [cond_map[c]["max_abs_element"] for c in conditions] + [det_diff]
        max_cos = [cond_map[c]["max_abs_pair_cosine"] for c in conditions] + [det_cos]
        mean_cos = [cond_map[c]["mean_abs_pair_cosine"] for c in conditions] + [1e-10]

        return {
            "max_element": max_elem,
            "max_pair_cosine": max_cos,
            "mean_pair_cosine": mean_cos,
        }

    def _draw_invariance_bars_and_thresholds(
        self,
        axis: plt.Axes,
        condition_labels: list[str],
        deviations: dict[str, list[float]],
        thresholds: dict[str, float],
    ) -> None:
        """Render clustered deviation bars and baseline markers."""
        x_positions = np.arange(len(condition_labels))
        w = 0.26

        axis.bar(
            x_positions - w, deviations["max_element"],
            width=w, color="#2563eb", label="Max |Δ element|",
        )
        axis.bar(
            x_positions, deviations["max_pair_cosine"],
            width=w, color="#0d9488", label="Max |Δ pair cosine|",
        )
        axis.bar(
            x_positions + w, deviations["mean_pair_cosine"],
            width=w, color="#6366f1", label="Mean |Δ pair cosine|",
        )

        spread = thresholds["spread"]
        old_scale = thresholds["old_scale"]
        axis.axhline(
            spread, color="#f59e0b", linestyle="--", linewidth=1.6,
            label=f"16-Draw Spread ({spread:.3f})",
        )
        axis.axhline(
            old_scale, color="#dc2626", linestyle=":", linewidth=1.6,
            label=f"Single-Draw Scale ({old_scale:.4f})",
        )

        axis.set_yscale("log")
        axis.set_ylim(1e-11, 0.5)
        axis.set_xticks(x_positions)
        axis.set_xticklabels(condition_labels)
        axis.set_ylabel("Numerical Deviation vs Reference (Log Scale)")
        axis.set_title("Multi-Draw Latent Invariance Under Batch & Order Permutations")
        axis.legend(loc="lower left", frameon=True)
        axis.grid(True, axis="y", alpha=0.25)

    def plot_partner_agreement_shift(
        self,
        trial_v1_record: dict[str, Any],
        trial_v2_record: dict[str, Any],
        target_encoder: str,
        output_path: Path,
    ) -> None:
        """Plot change in pairwise similarity when updating representation."""
        encoders = trial_v1_record["measures"]["debiased_cka"]["encoder_order"]
        target_index = encoders.index(target_encoder)
        partner_encoders = [e for i, e in enumerate(encoders) if i != target_index]

        measure_configs = [
            ("debiased_cka", "Debiased CKA", "#1d4ed8"),
            ("procrustes", "Procrustes", "#047857"),
            ("mutual_knn", "Mutual k-NN", "#d97706"),
        ]

        shift_series = self._compute_partner_agreement_shifts(
            trial_v1_record, trial_v2_record, target_index, measure_configs
        )

        fig, axis = plt.subplots(figsize=(7.5, 5.8))
        self._draw_partner_shift_dots(axis, partner_encoders, shift_series)

        axis.set_xlabel("Δ Pairwise Similarity (Ensemble Multi-Draw minus Single-Draw)")
        axis.set_title(f"Partner Agreement Shift for {target_encoder} Across Measures")
        axis.legend(loc="lower right", frameon=True)
        axis.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _compute_partner_agreement_shifts(
        self,
        trial_v1: dict[str, Any],
        trial_v2: dict[str, Any],
        target_index: int,
        measure_configs: list[tuple[str, str, str]],
    ) -> list[tuple[str, str, np.ndarray]]:
        """Compute pairwise change deltas for target against all partners."""
        series = []
        for measure_key, measure_label, marker_color in measure_configs:
            m1 = np.array(
                trial_v1["measures"][measure_key]["matrix_16x16"], dtype=float
            )
            m2 = np.array(
                trial_v2["measures"][measure_key]["matrix_16x16"], dtype=float
            )
            row_v1 = np.delete(m1[target_index], target_index)
            row_v2 = np.delete(m2[target_index], target_index)
            series.append((measure_label, marker_color, row_v2 - row_v1))
        return series

    def _draw_partner_shift_dots(
        self,
        axis: plt.Axes,
        partner_encoders: list[str],
        shift_series: list[tuple[str, str, np.ndarray]],
    ) -> None:
        """Render horizontal scatter dots showing agreement deltas per partner."""
        y_positions = np.arange(len(partner_encoders))
        for measure_idx, (label, color, deltas) in enumerate(shift_series):
            axis.plot(
                deltas,
                y_positions + (measure_idx - 1) * 0.22,
                "o",
                color=color,
                markersize=6,
                label=f"{label} (Mean Δ = {deltas.mean():+.4f})",
            )
        axis.axvline(0.0, color="#374151", linewidth=1.1, linestyle="--")
        axis.set_yticks(y_positions)
        axis.set_yticklabels(partner_encoders)

    def plot_primary_space_spectrum_gate(
        self,
        space_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot participation ratio vs top-component variance share with QC boundary."""
        fig, axis = plt.subplots(figsize=(7.5, 5.5))
        self._draw_gate_scatter_points(axis, space_record["per_encoder"])

        top_share_limit = space_record.get("top_share_limit", 0.50) * 100.0
        pr_floor = space_record.get("participation_floor", 5.0)
        self._draw_gate_boundary_lines(axis, top_share_limit, pr_floor)

        axis.set_xlabel("Top-1 Principal Component Variance Share (%)")
        axis.set_ylabel("Participation Ratio (Effective Dimensionality)")
        axis.set_title("Primary Space Dimensionality & Spectrum Quality Gate")
        axis.legend(loc="upper right", frameon=True)
        axis.grid(True, alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _draw_gate_scatter_points(
        self,
        axis: plt.Axes,
        per_encoder: dict[str, Any],
    ) -> None:
        """Render model scatter points and name tags on the spectrum plane."""
        for encoder_name, info in per_encoder.items():
            pr = info["participation_ratio"]
            top1_share = info["top_component_variance_share"] * 100.0
            passes = info["passes"]

            if encoder_name == "SD-DIFT":
                color, marker, size = "#dc2626", "*", 180
            elif passes:
                color, marker, size = "#2563eb", "o", 65
            else:
                color, marker, size = "#9ca3af", "X", 75

            axis.scatter(
                top1_share, pr, c=color, marker=marker,
                s=size, zorder=4, edgecolors="k", linewidths=0.5,
            )
            axis.annotate(
                encoder_name,
                (top1_share, pr),
                xytext=(5, 3),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold" if encoder_name == "SD-DIFT" else "normal",
            )

    def _draw_gate_boundary_lines(
        self,
        axis: plt.Axes,
        top_share_limit: float,
        pr_floor: float,
    ) -> None:
        """Plot the horizontal and vertical quality control acceptance cutoffs."""
        axis.axvline(
            top_share_limit, color="#dc2626", linestyle="--",
            linewidth=1.3, label=f"Max Top-1 Share ({top_share_limit:.0f}%)",
        )
        axis.axhline(
            pr_floor, color="#059669", linestyle="--",
            linewidth=1.3, label=f"Min PR Floor ({pr_floor:.1f})",
        )

    def plot_normalization_and_cross_node_audit(
        self,
        norm_l2_record: dict[str, Any],
        norm_none_record: dict[str, Any],
        fat1_record: dict[str, Any],
        node8_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot agreement before/after L2 feature norm and cross-node check."""
        measure_keys = ["debiased_cka", "procrustes", "mutual_knn", "cknna"]
        measure_titles = ["Debiased CKA", "Procrustes", "Mutual k-NN", "CKNNA"]

        audit_data = self._compute_normalization_deltas(
            norm_l2_record, norm_none_record, fat1_record, node8_record, measure_keys
        )

        fig, axis = plt.subplots(figsize=(7.5, 5.5))
        self._draw_normalization_bars(axis, measure_titles, audit_data)

        axis.set_ylabel("120-Pair Mean Similarity")
        axis.set_title("Feature Normalisation Sensitivity & Cross-Node Reproducibility")
        axis.legend(loc="upper right", frameon=True)
        axis.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _compute_normalization_deltas(
        self,
        norm_l2: dict[str, Any],
        norm_none: dict[str, Any],
        fat1: dict[str, Any],
        node8: dict[str, Any],
        measure_keys: list[str],
    ) -> dict[str, Any]:
        """Compute mean metric values for unnormalized vs L2 normalized."""
        vals_l2 = [
            float(norm_l2["measures"][m]["means"]["all_120"]["mean"] or 0.0)
            for m in measure_keys
        ]
        vals_none = [
            float(norm_none["measures"][m]["means"]["all_120"]["mean"] or 0.0)
            for m in measure_keys
        ]
        xnode_diffs = [
            abs(
                float(fat1["measures"][m]["means"]["all_120"]["mean"] or 0.0) -
                float(node8["measures"][m]["means"]["all_120"]["mean"] or 0.0)
            )
            for m in measure_keys
        ]
        return {"l2": vals_l2, "none": vals_none, "xnode": xnode_diffs}

    def _draw_normalization_bars(
        self,
        axis: plt.Axes,
        measure_titles: list[str],
        data: dict[str, Any],
    ) -> None:
        """Render clustered comparative bars and delta percentage labels."""
        x_positions = np.arange(len(measure_titles))
        bar_width = 0.25

        axis.bar(
            x_positions - bar_width / 2.0, data["none"],
            width=bar_width, color="#93c5fd", edgecolor="#1d4ed8",
            label="Unnormalised Features",
        )
        axis.bar(
            x_positions + bar_width / 2.0, data["l2"],
            width=bar_width, color="#1d4ed8",
            label="L2 Row-Normalised Features",
        )

        for i in range(len(measure_titles)):
            diff = data["l2"][i] - data["none"][i]
            delta_pct = diff / max(data["none"][i], 1e-9) * 100.0
            label_text = f"Δ={delta_pct:+.1f}%\n(xnode Δ={data['xnode'][i]:.0e})"
            axis.text(
                x_positions[i],
                max(data["l2"][i], data["none"][i]) + 0.015,
                label_text,
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
        axis.set_xticks(x_positions)
        axis.set_xticklabels(measure_titles)
        axis.set_ylim(0, 0.65)

    def plot_granularity_hierarchy_ladder(
        self,
        granularity_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot representation agreement escalation across granularity levels."""
        levels = ["patient", "scanner x plane", "plane"]
        ladder_data = self._extract_granularity_ladder_data(
            granularity_record, levels
        )

        fig, axis = plt.subplots(figsize=(7.5, 5.5))
        self._draw_granularity_errorbars(axis, ladder_data["labels"], ladder_data)

        axis.set_ylim(0.35, 1.02)
        axis.set_ylabel("120-Pair Mean RSA (Spearman RDM Correlation)")
        axis.set_title("Representation Agreement Escalation Across Granularity Levels")
        axis.legend(loc="lower right", frameon=True)
        axis.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _extract_granularity_ladder_data(
        self,
        granularity_record: dict[str, Any],
        levels: list[str],
    ) -> dict[str, Any]:
        """Extract mean RSA values and confidence intervals across levels."""
        lev_map = granularity_record["levels"]
        labels = [
            f"Patient\n(n={lev_map['patient']['n_items']})",
            f"Scanner × Plane\n(n={lev_map['scanner x plane']['n_items']})",
            f"Plane\n(n={lev_map['plane']['n_items']})",
        ]
        rsa_vals = [lev_map[lv]["rsa"] for lv in levels]

        pair_ci = [
            [
                rsa_vals[i] - lev_map[levels[i]]["ci95_pair_bootstrap"][0]
                for i in range(3)
            ],
            [
                lev_map[levels[i]]["ci95_pair_bootstrap"][1] - rsa_vals[i]
                for i in range(3)
            ],
        ]
        enc_ci = [
            [
                rsa_vals[i] - lev_map[levels[i]]["rsa_ci95_encoder_bootstrap"][0]
                for i in range(3)
            ],
            [
                lev_map[levels[i]]["rsa_ci95_encoder_bootstrap"][1] - rsa_vals[i]
                for i in range(3)
            ],
        ]
        return {
            "labels": labels,
            "rsa": rsa_vals,
            "pair_ci": pair_ci,
            "enc_ci": enc_ci,
        }

    def _draw_granularity_errorbars(
        self,
        axis: plt.Axes,
        level_labels: list[str],
        data: dict[str, Any],
    ) -> None:
        """Render errorbars for pair bootstrap and encoder bootstrap."""
        x_positions = np.arange(len(level_labels))
        axis.errorbar(
            x_positions - 0.08, data["rsa"], yerr=data["pair_ci"],
            fmt="o-", color="#2563eb", linewidth=1.9, capsize=5,
            label="RSA Mean ± Pair Bootstrap 95% CI (Naive)",
        )
        axis.errorbar(
            x_positions + 0.08, data["rsa"], yerr=data["enc_ci"],
            fmt="s--", color="#dc2626", linewidth=1.9, capsize=5,
            label="RSA Mean ± Encoder Bootstrap 95% CI (Honest)",
        )
        for i, val in enumerate(data["rsa"]):
            axis.text(
                x_positions[i], val + 0.03, f"{val:.3f}",
                ha="center", fontsize=9, fontweight="bold",
            )
        axis.set_xticks(x_positions)
        axis.set_xticklabels(level_labels)

    def plot_augmentation_ceiling_and_compute_budget(
        self,
        cost_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot model training compute hours required for data augmentations."""
        per_enc = cost_record["per_encoder"]
        sorted_encoders = sorted(
            per_enc.keys(),
            key=lambda e: per_enc[e]["hours_for_all_augmentations"],
            reverse=True,
        )
        hours = [
            per_enc[e]["hours_for_all_augmentations"]
            for e in sorted_encoders
        ]
        colors = ["#dc2626" if e == "SD-DIFT" else "#2563eb" for e in sorted_encoders]

        fig, axis = plt.subplots(figsize=(7.5, 5.8))
        y_positions = np.arange(len(sorted_encoders))
        axis.barh(y_positions, hours, color=colors, alpha=0.88)
        axis.set_yticks(y_positions)
        axis.set_yticklabels(sorted_encoders)
        axis.invert_yaxis()
        axis.set_xlabel("GPU Hours for Full Augmentation Suite")
        axis.set_title("Augmentation Scaling & Compute Budget per Architecture")
        axis.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
