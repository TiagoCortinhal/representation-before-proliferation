# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
# <tiago.cortinhal@icloud.com>
"""Visualisation of model representation geometry, MDS, and topology.

Provides object-oriented visualizers for:
- 2D Metric MDS model maps with bootstrap confidence contours.
- Classical MDS eigenvalue scree and variance share curves.
- Bootstrap nearest-neighbor topological stability curves.
- PRIMER-e rank-monotonic uncrowded 2D MDS with MST and clusters.
- Shepard diagram diagnostics (Ratio, Interval, and Monotonic).
- Stress vs dimensionality scree curves across 1D to 5D.
- Higher-dimensional (5D) minimum spanning trees on 2D layouts.
- Cophenetic correlation and distance preservation comparisons.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.manifold import MDS

from representation_analysis.figures.model_agreement import (
    ModelAgreementMixin,
)
from representation_analysis.figures.model_annotation import (
    ModelAnnotationMixin,
)
from representation_analysis.figures.model_topology import (
    ModelTopologyMixin,
)

# Dual encoding styling: Color = Training Objective, Marker = Domain & Architecture
TASK_PALETTE = {
    "DINOv2": "#2563eb",
    "DINOv2-B": "#2563eb",
    "MAE-B": "#2563eb",
    "RAD-DINO": "#2563eb",
    "USFM": "#2563eb",
    "MOFO": "#2563eb",
    "CLIP-LAION-B": "#7c3aed",
    "BiomedCLIP": "#7c3aed",
    "FetalCLIP": "#7c3aed",
    "SAM": "#d97706",
    "MedSAM": "#d97706",
    "UltraSAM": "#d97706",
    "Sup-ViT-B": "#dc2626",
    "ResNet50": "#dc2626",
    "ConvNeXt-B": "#dc2626",
    "SD-DIFT": "#0d9488",
}

DOMAIN_ARCH_MARKERS = {
    "DINOv2": "o",
    "DINOv2-B": "o",
    "MAE-B": "o",
    "CLIP-LAION-B": "o",
    "SAM": "o",
    "Sup-ViT-B": "o",
    "ResNet50": "s",
    "ConvNeXt-B": "s",
    "BiomedCLIP": "D",
    "RAD-DINO": "D",
    "MedSAM": "D",
    "FetalCLIP": "^",
    "USFM": "^",
    "UltraSAM": "^",
    "MOFO": "^",
    "SD-DIFT": "P",
}

FAMILY_COLORS_CLASSICAL = {
    "DINOv2": "#1d4ed8",
    "DINOv2-B": "#1d4ed8",
    "RAD-DINO": "#1d4ed8",
    "MOFO": "#1d4ed8",
    "MAE-B": "#059669",
    "USFM": "#059669",
    "CLIP-LAION-B": "#7c3aed",
    "BiomedCLIP": "#7c3aed",
    "FetalCLIP": "#7c3aed",
    "SAM": "#d97706",
    "MedSAM": "#d97706",
    "UltraSAM": "#d97706",
    "Sup-ViT-B": "#dc2626",
    "ResNet50": "#dc2626",
    "ConvNeXt-B": "#dc2626",
    "SD-DIFT": "#0d9488",
}

# Label offsets fine-tuned to guarantee zero label collisions
LABEL_OFFSETS_OPTIMAL = {
    "FetalCLIP":    (14, 8),
    "BiomedCLIP":   (0, 15),
    "CLIP-LAION-B": (-14, 12),
    "DINOv2-B":     (-12, 18),
    "DINOv2":       (14, 10),
    "ConvNeXt-B":   (-18, 12),
    "ResNet50":     (-12, -18),
    "Sup-ViT-B":    (12, -16),
    "MAE-B":        (16, 12),
    "SD-DIFT":      (-18, -22),
    "USFM":         (16, 10),
    "SAM":          (-22, -16),
    "MedSAM":       (-16, -16),
    "UltraSAM":     (-10, -18),
    "RAD-DINO":     (14, 10),
    "MOFO":         (-16, 12),
}

LABEL_OFFSETS_METRIC = {
    "FetalCLIP":    (-14, 14),
    "BiomedCLIP":   (0, 15),
    "CLIP-LAION-B": (-16, 12),
    "DINOv2-B":     (-16, 14),
    "DINOv2":       (14, -14),
    "ConvNeXt-B":   (-18, 10),
    "ResNet50":     (-14, -16),
    "Sup-ViT-B":    (-12, -16),
    "MAE-B":        (16, 12),
    "SD-DIFT":      (-20, -18),
    "USFM":         (16, 10),
    "SAM":          (16, -12),
    "MedSAM":       (14, -14),
    "UltraSAM":     (14, -12),
    "RAD-DINO":     (14, 10),
    "MOFO":         (-16, 12),
}


class ModelGeometryVisualizer(
    ModelTopologyMixin, ModelAnnotationMixin, ModelAgreementMixin
):
    """Visualizes geometric layouts, stress diagnostics, and model trees."""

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

    def plot_metric_multidimensional_scaling_map(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot 2D Metric MDS configuration with 95% bootstrap ellipses."""
        encoder_names = bootstrap_record["encoder_order"]
        coordinates = np.array(bootstrap_record["embedding_2d"], dtype=float)
        stress_val = bootstrap_record.get("stress1_observed", 0.0)

        fig, axis = plt.subplots(figsize=(8.5, 6.2))
        ellipses = bootstrap_record.get("ellipses_95", {})
        self._draw_metric_bootstrap_ellipses(axis, ellipses)
        self._draw_model_nodes(axis, coordinates, encoder_names)
        self._draw_model_labels(
            axis, coordinates, encoder_names, LABEL_OFFSETS_METRIC
        )

        axis.axhline(0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1)
        axis.axvline(0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1)
        axis.set_xlabel("MDS Dimension 1")
        axis.set_ylabel("MDS Dimension 2")
        title_metric = (
            r"2D Metric MDS Model Map ($\mathrm{Stress}\text{-}1 = "
            f"{stress_val:.3f}"
            r"$)"
        )
        axis.set_title(title_metric)
        axis.grid(True, alpha=0.2)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _draw_metric_bootstrap_ellipses(
        self,
        axis: plt.Axes,
        ellipses_data: dict[str, Any],
    ) -> None:
        """Draw 95% bootstrap confidence ellipses for each model."""
        for encoder, params in ellipses_data.items():
            color = TASK_PALETTE.get(encoder, "#6b7280")
            ellipse = Ellipse(
                (params["center_x"], params["center_y"]),
                width=params["width"],
                height=params["height"],
                angle=params["angle_deg"],
                facecolor=color,
                alpha=0.14,
                edgecolor=color,
                linewidth=1.2,
                linestyle="--",
                zorder=2,
            )
            axis.add_patch(ellipse)

    def _draw_model_nodes(
        self,
        axis: plt.Axes,
        coordinates: np.ndarray,
        encoder_names: list[str],
    ) -> None:
        """Draw scatter nodes with task colors and domain shapes."""
        for i, encoder in enumerate(encoder_names):
            coord_x, coord_y = coordinates[i]
            color = TASK_PALETTE[encoder]
            marker = DOMAIN_ARCH_MARKERS[encoder]
            size = 140 if marker in ("P", "^") else 120

            axis.scatter(
                coord_x, coord_y, c=color, marker=marker,
                s=size, edgecolors="white", linewidths=1.2, zorder=4,
            )
            axis.scatter(
                coord_x, coord_y, c="none", marker=marker,
                s=size, edgecolors="#111827", linewidths=0.75, zorder=4.1,
            )

    def _draw_model_labels(
        self,
        axis: plt.Axes,
        coordinates: np.ndarray,
        encoder_names: list[str],
        label_offsets: dict[str, tuple[int, int]],
    ) -> None:
        """Annotate model nodes with collision-free text tags."""
        for i, encoder in enumerate(encoder_names):
            coord_x, coord_y = coordinates[i]
            off_x, off_y = label_offsets.get(encoder, (12, 10))
            h_align = "left" if off_x > 6 else ("right" if off_x < -6 else "center")
            v_align = "bottom" if off_y > 6 else ("top" if off_y < -6 else "center")

            bbox_opts = dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
            )
            arrow_opts = dict(
                arrowstyle="-",
                color="#6b7280",
                linewidth=0.85,
                shrinkA=0,
                shrinkB=5,
            )
            axis.annotate(
                encoder,
                xy=(coord_x, coord_y),
                xytext=(off_x, off_y),
                textcoords="offset points",
                ha=h_align,
                va=v_align,
                fontsize=9.2,
                fontweight="bold",
                color="#111827",
                bbox=bbox_opts,
                arrowprops=arrow_opts,
                zorder=5,
            )

    def plot_classical_multidimensional_scaling_spectrum(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot Classical MDS eigenvalue scree and variance shares."""
        eigenvalues = np.array(
            bootstrap_record.get("classical_mds_eigenvalues", [])
        )
        share = bootstrap_record.get("classical_mds_2d_variance_share", 0.0)
        top2_share = share * 100.0
        null_stress = bootstrap_record.get("null_stress1_mean", 0.0)
        p_val = bootstrap_record.get("null_p_observed_le_null", 0.0)

        fig, axis = plt.subplots(figsize=(7.5, 5.2))
        x_indices = np.arange(1, len(eigenvalues) + 1)
        axis.bar(
            x_indices, eigenvalues,
            color="#3b82f6", edgecolor="#1d4ed8", width=0.65, alpha=0.85,
        )
        axis.axvline(
            2.5, color="#dc2626", linestyle="--",
            linewidth=1.4, label="2D Truncation Cutoff",
        )

        axis.set_xlabel(r"MDS Coordinate Axis $k$")
        axis.set_ylabel(r"Classical MDS Eigenvalue $\lambda_k$")
        spectrum_title = (
            r"Classical MDS Spectrum \& 2D Variance Share" + "\n"
            f"(Top-2 = {top2_share:.1f}%; "
            r"$\mathrm{Null\ Stress}\text{-}1 = "
            f"{null_stress:.3f}"
            r"$, "
            f"p = {p_val:.2f})"
        )
        axis.set_title(spectrum_title)
        axis.legend(loc="upper right", frameon=True)
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def plot_bootstrap_nearest_neighbor_stability(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot 1-NN stability and co-ranking honesty bars."""
        pe = bootstrap_record.get(
            "per_point_bootstrap", {}
        ).get("per_encoder", {})
        if pe:
            fractions = [
                float(info["modal_nearest_neighbour_fraction"])
                for info in pe.values()
                if "modal_nearest_neighbour_fraction" in info
            ]
            nn_stability = float(np.mean(fractions)) if fractions else 0.0
        else:
            nn_stability = float(
                bootstrap_record.get("bootstrap_1nn_jaccard_mean", 0.0)
            )

        procrustes_alignment = float(
            bootstrap_record.get("procrustes_alignment_mean")
            or (
                1.0 - bootstrap_record.get(
                    "per_point_bootstrap", {}
                ).get("no_resample_disparity", 0.0)
            )
        )

        k3_data = (
            bootstrap_record.get("k3")
            or bootstrap_record.get("neighbourhood_diagnostics", {}).get(
                "k3", {}
            )
        )
        k5_data = (
            bootstrap_record.get("k5")
            or bootstrap_record.get("neighbourhood_diagnostics", {}).get(
                "k5", {}
            )
        )
        k3_trust = float(k3_data.get("trustworthiness", 0.0))
        k5_trust = float(k5_data.get("trustworthiness", 0.0))

        has_dissim = "dissimilarity_16x16" in bootstrap_record
        has_emb = "embedding_2d" in bootstrap_record
        if (k3_trust == 0.0 or k5_trust == 0.0) and has_dissim and has_emb:
            raw_d = np.array(
                bootstrap_record["dissimilarity_16x16"], dtype=float
            )
            emb_2d = np.array(
                bootstrap_record["embedding_2d"], dtype=float
            )
            dist_2d = squareform(pdist(emb_2d, metric="euclidean"))
            k3_trust, _ = self._compute_neighborhood_preservation(
                raw_d, dist_2d, k=3
            )
            k5_trust, _ = self._compute_neighborhood_preservation(
                raw_d, dist_2d, k=5
            )

        metric_labels = [
            "1-NN Jaccard Stability",
            "Procrustes Alignment",
            "k=3 Trustworthiness",
            "k=5 Trustworthiness",
        ]
        metric_values = [
            nn_stability,
            procrustes_alignment,
            k3_trust,
            k5_trust,
        ]

        fig, axis = plt.subplots(figsize=(7.5, 4.8))
        bar_colors = ["#2563eb", "#059669", "#7c3aed", "#d97706"]
        axis.barh(
            np.arange(len(metric_labels)), metric_values,
            color=bar_colors, alpha=0.85, height=0.55,
        )
        axis.set_yticks(np.arange(len(metric_labels)))
        axis.set_yticklabels(metric_labels)
        axis.set_xlim(0, 1.05)
        axis.set_xlabel("Honesty / Stability Score")
        axis.set_title(
            "Bootstrap Nearest-Neighbor Stability & Co-Ranking Honesty"
        )
        axis.grid(axis="x", alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def plot_rank_monotonic_uncrowded_model_map(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot PRIMER-e remedy: rank-monotonic uncrowded 2D MDS + MST + clusters."""
        encoder_names = bootstrap_record["encoder_order"]
        raw_dissim = np.array(
            bootstrap_record["dissimilarity_16x16"], dtype=float
        )
        metric_coords = np.array(
            bootstrap_record["embedding_2d"], dtype=float
        )

        rank_coords, monotonic_stress = self._compute_rank_monotonic_embedding(
            raw_dissim, metric_coords
        )
        tree_adj = minimum_spanning_tree(raw_dissim).toarray()
        link_mat = linkage(
            squareform(raw_dissim, checks=False), method="average"
        )
        clusters = fcluster(link_mat, t=0.88, criterion="distance")

        fig, axis = plt.subplots(figsize=(11.2, 6.8))
        self._draw_cluster_contours(axis, clusters, rank_coords)
        self._draw_mst_branches(axis, tree_adj, rank_coords)
        self._draw_model_nodes(axis, rank_coords, encoder_names)
        self._draw_model_labels(
            axis, rank_coords, encoder_names, LABEL_OFFSETS_OPTIMAL
        )

        axis.axhline(0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1)
        axis.axvline(0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1)
        axis.set_xlim(-0.56, 0.68)
        axis.set_ylim(-0.46, 0.84)
        axis.set_xlabel("MDS Dimension 1")
        axis.set_ylabel("MDS Dimension 2")
        axis.set_title("Rank-Monotonic Uncrowded 2D Model Map & MST")

        self._attach_model_map_legends(axis)
        self._attach_model_map_statistics(
            axis, raw_dissim, rank_coords, monotonic_stress, bootstrap_record
        )

        axis.grid(True, alpha=0.18)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def _compute_rank_monotonic_embedding(
        self,
        raw_dissimilarities: np.ndarray,
        metric_coordinates: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Fit rank-order MDS and Procrustes-align it to the metric plane."""
        triu = np.triu_indices(16, k=1)
        orig_dist = raw_dissimilarities[triu]
        order = np.argsort(np.argsort(orig_dist)) + 1
        norm_ranks = order / float(len(orig_dist))

        rank_matrix = np.zeros_like(raw_dissimilarities)
        rank_matrix[triu] = norm_ranks
        rank_matrix += rank_matrix.T

        fitted_rank = MDS(
            n_components=2,
            metric=True,
            dissimilarity="precomputed",
            n_init=100,
            max_iter=1000,
            random_state=0,
            normalized_stress="auto",
        ).fit_transform(rank_matrix)

        # Procrustes alignment to match coordinate orientation
        c_metric = metric_coordinates - metric_coordinates.mean(axis=0, keepdims=True)
        c_rank = fitted_rank - fitted_rank.mean(axis=0, keepdims=True)
        u_svd, _, vt_svd = np.linalg.svd(c_rank.T @ c_metric, full_matrices=False)
        rank_coords = c_rank @ (u_svd @ vt_svd)

        dist_2d = squareform(pdist(rank_coords, metric="euclidean"))[triu]
        iso = IsotonicRegression(increasing=True).fit_transform(norm_ranks, dist_2d)
        stress = float(
            np.sqrt(np.sum((dist_2d - iso) ** 2) / np.sum(dist_2d ** 2))
        )
        return rank_coords, stress

    def plot_agreement_measure_model_map(
        self,
        agreement_record: dict[str, Any],
        measure_key: str,
        output_path: Path,
        measure_title: str | None = None,
        reference_coordinates: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Plot rank-monotonic 2D MDS map for a specific agreement measure."""
        meas = agreement_record["measures"][measure_key]
        encoder_names = meas["encoder_order"]
        sim_mat = np.array(meas["matrix_16x16"], dtype=float)
        raw_dissim = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - sim_mat)))
        np.fill_diagonal(raw_dissim, 0.0)

        mds_init = MDS(
            n_components=2,
            metric=True,
            dissimilarity="precomputed",
            random_state=0,
            n_init=16,
            normalized_stress="auto",
        )
        init_coords = mds_init.fit_transform(raw_dissim)
        rank_coords, monotonic_stress = self._compute_rank_monotonic_embedding(
            raw_dissim, init_coords
        )

        if reference_coordinates is not None:
            c_ref = reference_coordinates - reference_coordinates.mean(axis=0)
            c_cur = rank_coords - rank_coords.mean(axis=0)
            u_s, _, vt_s = np.linalg.svd(c_cur.T @ c_ref, full_matrices=False)
            rank_coords = c_cur @ (u_s @ vt_s)
            scale = np.std(c_ref) / np.std(rank_coords)
            rank_coords = rank_coords * scale

        tree_adj = minimum_spanning_tree(raw_dissim).toarray()
        link_mat = linkage(
            squareform(raw_dissim, checks=False), method="average"
        )
        clusters = fcluster(link_mat, t=0.88, criterion="distance")

        fig, axis = plt.subplots(figsize=(11.2, 6.8))
        self._draw_cluster_contours(axis, clusters, rank_coords)
        self._draw_mst_branches(axis, tree_adj, rank_coords)
        self._draw_model_nodes(axis, rank_coords, encoder_names)
        self._draw_model_labels(
            axis, rank_coords, encoder_names, LABEL_OFFSETS_OPTIMAL
        )

        axis.axhline(0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1)
        axis.axvline(0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1)
        axis.set_xlabel("MDS Dimension 1")
        axis.set_ylabel("MDS Dimension 2")
        title_str = (
            measure_title
            or f"Rank-Monotonic 2D Model Map & MST ({measure_key})"
        )
        axis.set_title(title_str)

        self._attach_model_map_legends(axis)
        self._attach_model_map_statistics(
            axis, raw_dissim, rank_coords, monotonic_stress, None
        )

        axis.grid(True, alpha=0.18)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return rank_coords, monotonic_stress


__all__ = [
    "TASK_PALETTE",
    "DOMAIN_ARCH_MARKERS",
    "FAMILY_COLORS_CLASSICAL",
    "LABEL_OFFSETS_OPTIMAL",
    "LABEL_OFFSETS_METRIC",
    "ModelGeometryVisualizer",
]
