# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Topology, Shepard diagnostics, and multi-scale distortion figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.manifold import MDS


class ModelTopologyMixin:
    """Methods for Shepard diagnostics, scree analysis, and tree topology."""

    def plot_shepard_diagram_diagnostics(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot Shepard diagram of dissimilarities vs low-D distances."""
        raw_dissim = np.array(
            bootstrap_record["dissimilarity_16x16"], dtype=float
        )
        metric_coords = np.array(
            bootstrap_record["embedding_2d"], dtype=float
        )
        rank_coords, _ = self._compute_rank_monotonic_embedding(
            raw_dissim, metric_coords
        )
        triu = np.triu_indices(16, k=1)
        orig_dist = raw_dissim[triu]

        curve_data, stress_values = self._compute_shepard_curves(
            raw_dissim, rank_coords, orig_dist
        )
        dist_2d = squareform(pdist(rank_coords, metric="euclidean"))[triu]

        fig, axis = plt.subplots(figsize=(7.8, 5.6))
        self._render_shepard_curves(
            axis, orig_dist, dist_2d, curve_data, stress_values
        )

        axis.set_xlabel(
            r"High-Dimensional Dissimilarity $D_{ij} = \sqrt{2(1 - s_{ij})}$"
        )
        axis.set_ylabel(
            r"2D MDS Euclidean Distance $d_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|_2$"
        )
        axis.set_title(
            r"Shepard Diagram: Distance Distortion & Monotonic Fit"
        )
        axis.legend(loc="upper left", frameon=True, fontsize=7.6)

        formula_box = (
            r"$\mathrm{Stress}\text{-}1 = "
            r"\sqrt{\frac{\sum_{i<j} (d_{ij} - \hat{d}_{ij})^2}"
            r"{\sum_{i<j} d_{ij}^2}}$"
            f"\n"
            r"$\mathrm{Monotonic\ Stress}\text{-}1 = "
            f"{stress_values['kruskal']:.3f}$"
        )
        axis.text(
            0.97,
            0.05,
            formula_box,
            transform=axis.transAxes,
            fontsize=8.5,
            va="bottom",
            ha="right",
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="white",
                edgecolor="#d1d5db",
                linewidth=0.8,
                alpha=0.92,
            ),
            zorder=6,
        )
        axis.grid(True, alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def plot_agreement_measure_shepard(
        self,
        agreement_record: dict[str, Any],
        measure_key: str,
        output_path: Path,
        measure_title: str | None = None,
        rank_coordinates: np.ndarray | None = None,
    ) -> float:
        """Plot Shepard diagram for a specific agreement measure."""
        meas = agreement_record["measures"][measure_key]
        sim_mat = np.array(meas["matrix_16x16"], dtype=float)
        raw_dissim = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - sim_mat)))
        np.fill_diagonal(raw_dissim, 0.0)

        if rank_coordinates is None:
            mds_init = MDS(
                n_components=2,
                metric=True,
                dissimilarity="precomputed",
                random_state=0,
                n_init=16,
                normalized_stress="auto",
            )
            init_coords = mds_init.fit_transform(raw_dissim)
            rank_coords, _ = self._compute_rank_monotonic_embedding(
                raw_dissim, init_coords
            )
        else:
            rank_coords = rank_coordinates

        triu = np.triu_indices(16, k=1)
        orig_dist = raw_dissim[triu]
        curve_data, stress_values = self._compute_shepard_curves(
            raw_dissim, rank_coords, orig_dist
        )
        dist_2d = squareform(pdist(rank_coords, metric="euclidean"))[triu]

        fig, axis = plt.subplots(figsize=(7.8, 5.6))
        self._render_shepard_curves(
            axis, orig_dist, dist_2d, curve_data, stress_values
        )

        axis.set_xlabel(
            r"High-Dimensional Dissimilarity $D_{ij} = \sqrt{2(1 - s_{ij})}$"
        )
        axis.set_ylabel(
            r"2D MDS Euclidean Distance $d_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|_2$"
        )
        title_str = (
            measure_title
            or f"Shepard Diagram: Rank-Monotonic Fit ({measure_key})"
        )
        axis.set_title(title_str)
        axis.legend(loc="upper left", frameon=True, fontsize=7.6)

        formula_box = (
            r"$\mathrm{Stress}\text{-}1 = "
            r"\sqrt{\frac{\sum_{i<j} (d_{ij} - \hat{d}_{ij})^2}"
            r"{\sum_{i<j} d_{ij}^2}}$"
            f"\n"
            r"$\mathrm{Monotonic\ Stress}\text{-}1 = "
            f"{stress_values['kruskal']:.3f}$"
        )
        axis.text(
            0.97,
            0.05,
            formula_box,
            transform=axis.transAxes,
            fontsize=8.5,
            va="bottom",
            ha="right",
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="white",
                edgecolor="#d1d5db",
                linewidth=0.8,
                alpha=0.92,
            ),
            zorder=6,
        )
        axis.grid(True, alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
        return stress_values["kruskal"]

    def _compute_shepard_curves(
        self,
        raw_dissimilarities: np.ndarray,
        metric_coordinates: np.ndarray,
        original_distances: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Compute isotonic regression, affine fit, and disparities."""
        triu = np.triu_indices(16, k=1)
        dist_2d = squareform(
            pdist(metric_coordinates, metric="euclidean")
        )[triu]

        iso = IsotonicRegression(increasing=True).fit_transform(
            original_distances, dist_2d
        )
        k_stress = float(
            np.sqrt(np.sum((dist_2d - iso) ** 2) / np.sum(dist_2d ** 2))
        )

        design = np.vstack(
            [np.ones_like(original_distances), original_distances]
        ).T
        coeffs, _, _, _ = np.linalg.lstsq(design, dist_2d, rcond=None)
        affine = design @ coeffs
        i_stress = float(
            np.sqrt(np.sum((dist_2d - affine) ** 2) / np.sum(dist_2d ** 2))
        )

        curves = {"isotonic": iso, "affine": affine}
        stresses = {"kruskal": k_stress, "interval": i_stress}
        return curves, stresses

    def _render_shepard_curves(
        self,
        axis: plt.Axes,
        original_distances: np.ndarray,
        distances_2d: np.ndarray,
        curve_data: dict[str, np.ndarray],
        stress_values: dict[str, float],
    ) -> None:
        """Render scattered points and fitted lines on Shepard axes."""
        order_idx = np.argsort(original_distances)
        axis.scatter(
            original_distances, distances_2d,
            c="#2563eb", edgecolors="k", linewidths=0.4,
            s=40, alpha=0.68, label=r"Raw 2D Pairs $(D_{ij},\, d_{ij})$",
        )
        axis.plot(
            original_distances[order_idx],
            curve_data["affine"][order_idx],
            "-.", color="#d97706", linewidth=2.0,
            label=(
                r"Linear Fit ($\hat{d}_{ij} = \alpha D_{ij} + \beta$, "
                rf"$\mathrm{{Stress}}\text{{-}}1 = {stress_values['interval']:.3f}$)"
            ),
        )
        axis.plot(
            original_distances[order_idx],
            curve_data["isotonic"][order_idx],
            "-", color="#dc2626", linewidth=2.2,
            label=(
                r"Monotonic Step ($\hat{d}_{ij} = \hat{f}(D_{ij})$, "
                rf"$\mathrm{{Stress}}\text{{-}}1 = {stress_values['kruskal']:.3f}$)"
            ),
        )

    def plot_stress_vs_dimension_scree(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot Stress-1 scree curve across 1D to 5D dimensions."""
        raw_dissim = np.array(
            bootstrap_record["dissimilarity_16x16"], dtype=float
        )
        orig_dist = raw_dissim[np.triu_indices(16, k=1)]

        metric_stresses, nonmetric_stresses = self._compute_scree_dimensions(
            raw_dissim, orig_dist
        )

        fig, axis = plt.subplots(figsize=(7.4, 5.0))
        self._draw_scree_curves(axis, metric_stresses, nonmetric_stresses)
        self._draw_scree_benchmarks(axis)

        axis.set_xlabel(r"Target Dimension $d$")
        axis.set_ylabel(r"Kruskal $\mathrm{Stress}\text{-}1$")
        axis.set_title(r"PRIMER-e Scree Plot: Dimensionality vs Stress-1")
        axis.set_xticks(range(1, 6))
        axis.legend(loc="upper right", frameon=True, fontsize=8.2)
        axis.grid(True, alpha=0.3)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _compute_scree_dimensions(
        self,
        raw_dissimilarity: np.ndarray,
        original_distances: np.ndarray,
    ) -> tuple[list[float], list[float]]:
        """Fit MDS across target dimensions 1 to 5."""
        triu = np.triu_indices(16, k=1)
        metric_stresses, nonmetric_stresses = [], []
        norm_ranks = (
            np.argsort(np.argsort(original_distances)) + 1
        ) / float(len(original_distances))

        for dim in range(1, 6):
            mds_m = MDS(
                n_components=dim, metric=True, dissimilarity="precomputed",
                n_init=20, random_state=0, normalized_stress="auto",
            )
            emb_m = mds_m.fit_transform(raw_dissimilarity)
            dist_m = squareform(pdist(emb_m, metric="euclidean"))[triu]
            s_metric = float(
                np.sqrt(
                    np.sum((original_distances - dist_m) ** 2) /
                    np.sum(original_distances ** 2)
                )
            )
            metric_stresses.append(s_metric)

            mds_nm = MDS(
                n_components=dim, metric=False, dissimilarity="precomputed",
                n_init=20, random_state=0, normalized_stress="auto",
            )
            emb_nm = mds_nm.fit_transform(raw_dissimilarity)
            dist_nm = squareform(pdist(emb_nm, metric="euclidean"))[triu]
            iso_fit = IsotonicRegression(increasing=True).fit_transform(
                norm_ranks, dist_nm
            )
            s_nm = float(
                np.sqrt(
                    np.sum((dist_nm - iso_fit) ** 2) /
                    np.sum(dist_nm ** 2)
                )
            )
            nonmetric_stresses.append(s_nm)
        return metric_stresses, nonmetric_stresses

    def _draw_scree_curves(
        self,
        axis: plt.Axes,
        metric_stresses: list[float],
        nonmetric_stresses: list[float],
    ) -> None:
        """Plot metric and nonmetric curves across dimensions."""
        dims = range(1, 6)
        axis.plot(
            dims, metric_stresses, "o-",
            color="#2563eb", linewidth=2.0, markersize=6,
            label=r"Metric MDS (Ratio Distance, $\hat{d}=D$)",
        )
        axis.plot(
            dims, nonmetric_stresses, "s--",
            color="#dc2626", linewidth=2.0, markersize=6,
            label=r"Rank-Monotonic MDS (Isotonic, $\hat{d}=\hat{f}(D)$)",
        )

    def _draw_scree_benchmarks(self, axis: plt.Axes) -> None:
        """Add benchmark reference lines for stress evaluation."""
        axis.axhline(
            0.20, color="#f97316", linestyle=":", linewidth=1.2,
            label=r"Poor Fit Threshold ($\mathrm{Stress}\text{-}1 = 0.20$)",
        )
        axis.axhline(
            0.10, color="#10b981", linestyle=":", linewidth=1.2,
            label=r"Fair Fit Threshold ($\mathrm{Stress}\text{-}1 = 0.10$)",
        )
        axis.axhline(
            0.05, color="#059669", linestyle=":", linewidth=1.2,
            label=r"Good Fit Threshold ($\mathrm{Stress}\text{-}1 = 0.05$)",
        )

    def _render_5d_mst_edges(
        self,
        coordinates_2d: np.ndarray,
        encoder_names: list[str],
        edges_5d: list[tuple[int, int, float]],
        label_offsets: dict[str, tuple[float, float]],
        title_text: str,
        stats_text: str,
        output_path: Path,
    ) -> None:
        """Render 2D planar projection of 5D minimum spanning tree."""
        cross_edges, crossings = self._find_crossing_intersections(
            coordinates_2d, edges_5d
        )

        fig, axis = plt.subplots(figsize=(11.2, 6.8))
        self._draw_mst_branches_with_crossings(
            axis, coordinates_2d, edges_5d, cross_edges, crossings
        )
        self._draw_model_nodes(axis, coordinates_2d, encoder_names)
        self._draw_model_labels(
            axis, coordinates_2d, encoder_names, label_offsets
        )

        axis.axhline(
            0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1
        )
        axis.axvline(
            0, color="#d1d5db", linewidth=0.7, linestyle=":", zorder=1
        )
        axis.set_xlabel("Dimension 1")
        axis.set_ylabel("Dimension 2")
        axis.set_title(title_text)
        self._draw_topology_legends(axis, stats_text)

        axis.grid(True, alpha=0.18)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def _find_crossing_intersections(
        self,
        coordinates: np.ndarray,
        edges: list[tuple[int, int, float]],
    ) -> tuple[set[tuple[int, int]], list[np.ndarray]]:
        """Identify edge crossings when projecting 5D MST onto 2D."""
        def segment_intersection(p1, p2, p3, p4):
            denom = (
                (p4[1] - p3[1]) * (p2[0] - p1[0]) -
                (p4[0] - p3[0]) * (p2[1] - p1[1])
            )
            if abs(denom) < 1e-12:
                return None
            num_a = (
                (p4[0] - p3[0]) * (p1[1] - p3[1]) -
                (p4[1] - p3[1]) * (p1[0] - p3[0])
            )
            num_b = (
                (p2[0] - p1[0]) * (p1[1] - p3[1]) -
                (p2[1] - p1[1]) * (p1[0] - p3[0])
            )
            ua = num_a / denom
            ub = num_b / denom
            if 0.02 < ua < 0.98 and 0.02 < ub < 0.98:
                return p1 + ua * (p2 - p1)
            return None

        crossing_edges = set()
        intersection_points = []
        for i in range(len(edges)):
            u1, v1, _ = edges[i]
            for j in range(i + 1, len(edges)):
                u2, v2, _ = edges[j]
                if len({u1, v1, u2, v2}) < 4:
                    continue
                pt = segment_intersection(
                    coordinates[u1], coordinates[v1],
                    coordinates[u2], coordinates[v2],
                )
                if pt is not None:
                    crossing_edges.add((u1, v1))
                    crossing_edges.add((u2, v2))
                    intersection_points.append(pt)
        return crossing_edges, intersection_points

    def _draw_mst_branches_with_crossings(
        self,
        axis: plt.Axes,
        coordinates: np.ndarray,
        edges: list[tuple[int, int, float]],
        crossing_edges: set[tuple[int, int]],
        intersection_points: list[np.ndarray],
    ) -> None:
        """Render MST branches with highlighted crossing artifacts."""
        for u, v, _ in edges:
            is_crossing = (u, v) in crossing_edges
            line_color = "#dc2626" if is_crossing else "#6b7280"
            line_style = "--" if is_crossing else "-"
            line_width = 1.9 if is_crossing else 1.6
            axis.plot(
                [coordinates[u, 0], coordinates[v, 0]],
                [coordinates[u, 1], coordinates[v, 1]],
                linestyle=line_style,
                color=line_color,
                linewidth=line_width,
                alpha=0.78,
                zorder=2,
            )
        if intersection_points:
            ix = [pt[0] for pt in intersection_points]
            iy = [pt[1] for pt in intersection_points]
            axis.scatter(
                ix, iy, marker="X", c="#f59e0b",
                edgecolors="#7c2d12", s=115, zorder=5,
            )

    def _draw_topology_legends(self, axis: plt.Axes, stats_text: str) -> None:
        """Attach topological legends and statistics overlay."""
        mst_handles = [
            Line2D(
                [0], [0], color="#6b7280", linewidth=1.6,
                label="Planar MST Branch",
            ),
            Line2D(
                [0], [0], color="#dc2626", linewidth=1.9, linestyle="--",
                label="Crossing Branch (Artifact)",
            ),
            Line2D(
                [0], [0], marker="X", color="w", markerfacecolor="#f59e0b",
                markeredgecolor="#7c2d12", markersize=9,
                label="Branch Crossing",
            ),
        ]
        axis.legend(
            handles=mst_handles,
            title="5D Minimum Spanning Tree",
            loc="upper left",
            frameon=True,
            facecolor="white",
            edgecolor="#d1d5db",
            fontsize=8.4,
            title_fontsize=8.8,
        )
        box_style = dict(
            boxstyle="round,pad=0.45",
            facecolor="#f9fafb",
            edgecolor="#d1d5db",
            alpha=0.96,
        )
        axis.text(
            0.02, 0.76, stats_text,
            transform=axis.transAxes,
            ha="left", va="bottom",
            fontsize=8.5,
            bbox=box_style,
        )

    def plot_tree_topology_on_metric_plane(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot true 5D MST branches projected onto 2D metric MDS layout."""
        encoder_names = bootstrap_record["encoder_order"]
        raw_dissim = np.array(
            bootstrap_record["dissimilarity_16x16"], dtype=float
        )
        coords_2d = np.array(
            bootstrap_record["embedding_2d"], dtype=float
        )

        mds_5d = MDS(
            n_components=5, metric=True, dissimilarity="precomputed",
            n_init=32, random_state=0, normalized_stress="auto",
        )
        coords_5d = mds_5d.fit_transform(raw_dissim)
        dist_5d_mat = squareform(pdist(coords_5d, metric="euclidean"))
        mst_csr = minimum_spanning_tree(dist_5d_mat).toarray()

        edges_5d = []
        for i in range(16):
            for j in range(16):
                if mst_csr[i, j] > 0:
                    edges_5d.append(
                        (min(i, j), max(i, j), float(dist_5d_mat[i, j]))
                    )
        edges_5d = sorted(list(set(edges_5d)))

        triu = np.triu_indices(16, k=1)
        orig_dist = raw_dissim[triu]
        dist_2d_triu = squareform(pdist(coords_2d, metric="euclidean"))[triu]
        diff_5d = np.sum((orig_dist - dist_5d_mat[triu]) ** 2)
        stress_5d = float(np.sqrt(diff_5d / np.sum(orig_dist ** 2)))

        iso_2d = IsotonicRegression(increasing=True).fit_transform(
            orig_dist, dist_2d_triu
        )
        diff_2d = np.sum((dist_2d_triu - iso_2d) ** 2)
        stress_2d_mono = float(np.sqrt(diff_2d / np.sum(dist_2d_triu ** 2)))
        _, crossings_list_2d = self._find_crossing_intersections(
            coords_2d, edges_5d
        )
        crossings_2d = len(crossings_list_2d)

        stats_text = (
            f"5D Stress-1 = {stress_5d:.3f}\n"
            f"2D Monotonic Stress-1 = {stress_2d_mono:.3f}\n"
            f"2D Branch Crossings = {crossings_2d}"
        )
        from representation_analysis.figures.model_geometry import (
            LABEL_OFFSETS_METRIC,
        )
        self._render_5d_mst_edges(
            coords_2d,
            encoder_names,
            edges_5d,
            LABEL_OFFSETS_METRIC,
            "5D Minimum Spanning Tree on 2D Metric MDS Map",
            stats_text,
            output_path,
        )

    def plot_tree_topology_on_rank_monotonic_plane(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot true 5D MST branches projected onto 2D rank-monotonic MDS."""
        encoder_names = bootstrap_record["encoder_order"]
        raw_dissim = np.array(
            bootstrap_record["dissimilarity_16x16"], dtype=float
        )
        metric_coords = np.array(
            bootstrap_record["embedding_2d"], dtype=float
        )

        rank_coords, _ = self._compute_rank_monotonic_embedding(
            raw_dissim, metric_coords
        )
        mds_5d = MDS(
            n_components=5, metric=True, dissimilarity="precomputed",
            n_init=32, random_state=0, normalized_stress="auto",
        )
        coords_5d = mds_5d.fit_transform(raw_dissim)
        dist_5d_mat = squareform(pdist(coords_5d, metric="euclidean"))
        mst_csr = minimum_spanning_tree(dist_5d_mat).toarray()

        edges_5d = []
        for i in range(16):
            for j in range(16):
                if mst_csr[i, j] > 0:
                    edges_5d.append(
                        (min(i, j), max(i, j), float(dist_5d_mat[i, j]))
                    )
        edges_5d = sorted(list(set(edges_5d)))

        triu = np.triu_indices(16, k=1)
        orig_dist = raw_dissim[triu]
        norm_ranks = (
            np.argsort(np.argsort(orig_dist)) + 1
        ) / float(len(orig_dist))
        dist_rank_triu = squareform(
            pdist(rank_coords, metric="euclidean")
        )[triu]
        diff_5d = np.sum((orig_dist - dist_5d_mat[triu]) ** 2)
        stress_5d = float(np.sqrt(diff_5d / np.sum(orig_dist ** 2)))

        iso_rank = IsotonicRegression(increasing=True).fit_transform(
            norm_ranks, dist_rank_triu
        )
        diff_rank = np.sum((dist_rank_triu - iso_rank) ** 2)
        stress_rank_mono = float(
            np.sqrt(diff_rank / np.sum(dist_rank_triu ** 2))
        )
        _, crossings_list_rank = self._find_crossing_intersections(
            rank_coords, edges_5d
        )
        crossings_rank = len(crossings_list_rank)

        stats_text = (
            f"5D Stress-1 = {stress_5d:.3f}\n"
            f"2D Monotonic Stress-1 = {stress_rank_mono:.3f}\n"
            f"2D Branch Crossings = {crossings_rank}"
        )
        from representation_analysis.figures.model_geometry import (
            LABEL_OFFSETS_OPTIMAL,
        )
        self._render_5d_mst_edges(
            rank_coords,
            encoder_names,
            edges_5d,
            LABEL_OFFSETS_OPTIMAL,
            "5D Minimum Spanning Tree on 2D Rank-Monotonic MDS Map",
            stats_text,
            output_path,
        )

    def plot_cophenetic_distortion_comparison(
        self,
        bootstrap_record: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Plot cophenetic distance preservation: true space vs 5D vs 2D."""
        raw_dissim = np.array(
            bootstrap_record["dissimilarity_16x16"], dtype=float
        )
        metric_coords = np.array(
            bootstrap_record["embedding_2d"], dtype=float
        )
        triu = np.triu_indices(16, k=1)
        orig_dist = raw_dissim[triu]

        data = self._compute_multiscale_distortions(raw_dissim, metric_coords)

        fig, axis = plt.subplots(figsize=(7.8, 5.6))
        self._render_distortion_comparison_scatter(axis, orig_dist, data)

        axis.set_xlabel(r"High-Dimensional Dissimilarity $D_{ij}$")
        axis.set_ylabel(r"Low-Dimensional Euclidean Distance $d_{ij}$")
        axis.set_title(r"Cophenetic Distance Preservation: 5D vs 2D MDS")
        axis.legend(loc="upper left", frameon=True, fontsize=7.8)
        axis.grid(True, alpha=0.25)
        fig.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _compute_multiscale_distortions(
        self,
        raw_dissimilarities: np.ndarray,
        metric_coordinates: np.ndarray,
    ) -> dict[str, Any]:
        """Compute distances in 5D vs 2D and extract broken MST edges."""
        triu = np.triu_indices(16, k=1)
        mds_5d = MDS(
            n_components=5, metric=True, dissimilarity="precomputed",
            n_init=32, random_state=0, normalized_stress="auto",
        )
        coords_5d = mds_5d.fit_transform(raw_dissimilarities)
        d_5d = squareform(pdist(coords_5d, metric="euclidean"))
        d_2d = squareform(pdist(metric_coordinates, metric="euclidean"))

        mst_5d = minimum_spanning_tree(d_5d).toarray()
        mst_2d = minimum_spanning_tree(d_2d).toarray()
        set_2d = {
            (min(i, j), max(i, j))
            for i in range(16) for j in range(16)
            if mst_2d[i, j] > 0
        }

        missed_x: list[float] = []
        missed_y: list[float] = []
        for i in range(16):
            for j in range(16):
                if mst_5d[i, j] > 0:
                    pair = (min(i, j), max(i, j))
                    if pair not in set_2d:
                        missed_x.append(raw_dissimilarities[i, j])
                        missed_y.append(d_2d[i, j])

        return {
            "dist_5d": d_5d[triu],
            "dist_2d": d_2d[triu],
            "missed_x": missed_x,
            "missed_y": missed_y,
        }

    def _render_distortion_comparison_scatter(
        self,
        axis: plt.Axes,
        original_distances: np.ndarray,
        data: dict[str, Any],
    ) -> None:
        """Render scatter comparisons of 5D and 2D distances."""
        corr_5d, _ = pearsonr(original_distances, data["dist_5d"])
        corr_2d, _ = pearsonr(original_distances, data["dist_2d"])

        diff_5d = np.sum((original_distances - data["dist_5d"]) ** 2)
        stress_5d = float(np.sqrt(diff_5d / np.sum(original_distances ** 2)))
        diff_2d = np.sum((original_distances - data["dist_2d"]) ** 2)
        stress_2d = float(np.sqrt(diff_2d / np.sum(original_distances ** 2)))

        axis.scatter(
            original_distances, data["dist_5d"],
            c="#059669", edgecolors="k", linewidths=0.4,
            s=42, alpha=0.78,
            label=(
                r"5D MDS vs True 16D ($r = "
                f"{corr_5d:.3f}"
                r"$; $\mathrm{Stress} = "
                f"{stress_5d:.3f}"
                r"$)"
            ),
        )
        axis.scatter(
            original_distances, data["dist_2d"],
            c="#2563eb", marker="s", edgecolors="k", linewidths=0.4,
            s=36, alpha=0.68,
            label=(
                r"2D MDS vs True 16D ($r = "
                f"{corr_2d:.3f}"
                r"$; $\mathrm{Stress} = "
                f"{stress_2d:.3f}"
                r"$)"
            ),
        )
        if data["missed_x"]:
            axis.scatter(
                data["missed_x"], data["missed_y"],
                c="#dc2626", marker="X", s=80,
                edgecolors="k", linewidths=0.6,
                label=r"5D MST Edges Broken in 2D", zorder=5,
            )
        axis.plot(
            [0, original_distances.max() * 1.05],
            [0, original_distances.max() * 1.05],
            "--", color="#6b7280", linewidth=1.5,
            label=r"Isometric Reference ($d = D$)",
        )
