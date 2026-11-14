# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Annotations, cluster hulls, and neighborhood metrics for model maps."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist, squareform

CONTOUR_COLORS = {
    "c1": "#7c3aed",
    "c2": "#2563eb",
    "c3": "#059669",
    "c4": "#dc2626",
    "c5": "#d97706",
}

CLUSTER_POINTS = {
    "c1": [0, 1, 2],
    "c2": [3, 4, 14, 15],
    "c3": [5, 6, 7, 8, 9, 10],
    "c4": [11, 12, 13],
}

CLUSTER_HULL_STYLES = {
    "c1": ("#ede9fe", "#7c3aed", "Cluster 1: Multimodal CLIP"),
    "c2": ("#dbeafe", "#2563eb", "Cluster 2: DINOv2 / MOFO"),
    "c3": ("#d1fae5", "#059669", "Cluster 3: Masked Autoencoders / DIFT"),
    "c4": ("#fee2e2", "#dc2626", "Cluster 4: Supervised Architectures"),
}


class ModelAnnotationMixin:
    """Methods for rendering hulls, MST links, legends, and statistics."""

    def _draw_cluster_contours(
        self,
        axis: plt.Axes,
        cluster_labels: np.ndarray,
        coordinates: np.ndarray,
    ) -> None:
        """Draw bounding average-linkage cluster contours on the scatter map."""
        clusters: dict[int, list[int]] = {}
        for idx_e, cl_id in enumerate(cluster_labels):
            clusters.setdefault(int(cl_id), []).append(idx_e)
        for cl_id, members in clusters.items():
            if len(members) >= 2:
                pts = coordinates[members]
                cx, cy = pts.mean(axis=0)
                if len(members) == 2:
                    dx, dy = pts[1] - pts[0]
                    dist_pair = float(np.hypot(dx, dy))
                    ang = float(np.degrees(np.arctan2(dy, dx)))
                    ell = Ellipse(
                        (cx, cy),
                        width=dist_pair + 0.13,
                        height=0.10,
                        angle=ang,
                        facecolor="#9ca3af",
                        alpha=0.11,
                        edgecolor="#4b5563",
                        linestyle="--",
                        linewidth=1.3,
                        zorder=1.5,
                    )
                    axis.add_patch(ell)
                else:
                    centered = pts - np.array([cx, cy])
                    cov = np.cov(centered.T)
                    evals, evecs = np.linalg.eigh(cov)
                    order = np.argsort(evals)[::-1]
                    evecs = evecs[:, order]
                    proj = centered @ evecs
                    rx = float(np.max(np.abs(proj[:, 0])) + 0.075)
                    ry = float(np.max(np.abs(proj[:, 1])) + 0.065)
                    ang = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
                    ell = Ellipse(
                        (cx, cy),
                        width=2 * rx,
                        height=2 * ry,
                        angle=ang,
                        facecolor="#9ca3af",
                        alpha=0.11,
                        edgecolor="#4b5563",
                        linestyle="--",
                        linewidth=1.3,
                        zorder=1.5,
                    )
                    axis.add_patch(ell)

    def _draw_mst_branches(
        self,
        axis: plt.Axes,
        tree_matrix: np.ndarray,
        coordinates: np.ndarray,
    ) -> None:
        """Render minimum spanning tree edges across 2D coordinates."""
        for i in range(len(coordinates)):
            for j in range(len(coordinates)):
                if tree_matrix[i, j] > 0:
                    axis.plot(
                        [coordinates[i, 0], coordinates[j, 0]],
                        [coordinates[i, 1], coordinates[j, 1]],
                        color="#6b7280",
                        linewidth=1.6,
                        linestyle="-",
                        alpha=0.68,
                        zorder=2,
                    )

    def _attach_model_map_legends(self, axis: plt.Axes) -> None:
        """Attach unified two-column legend for pretraining task and architecture."""
        def header(text: str) -> Line2D:
            return Line2D(
                [], [], linestyle="none", marker="",
                label=r"$\bf{" + text.replace(" ", r"\ ") + "}$",
            )

        def blank() -> Line2D:
            return Line2D([], [], linestyle="none", marker="", label=" ")

        task_handles = [
            Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="#2563eb",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.5,
                label="Self-Supervised (DINOv2 / MAE / USFM / MOFO)",
            ),
            Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="#7c3aed",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.5,
                label="Vision-Language (CLIP / BiomedCLIP / FetalCLIP)",
            ),
            Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="#d97706",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.5,
                label="Promptable Segmentation (SAM / MedSAM / UltraSAM)",
            ),
            Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="#dc2626",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.5,
                label="Supervised ImageNet-1k (ViT / ResNet / ConvNeXt)",
            ),
            Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="#0d9488",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.5,
                label="Generative Diffusion (SD-DIFT)",
            ),
        ]

        shape_handles = [
            Line2D(
                [0], [0], marker="o", color="w", markerfacecolor="#9ca3af",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.0,
                label="Vision Transformer (ViT-B)",
            ),
            Line2D(
                [0], [0], marker="s", color="w", markerfacecolor="#9ca3af",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.0,
                label="Convolutional (ResNet / ConvNeXt)",
            ),
            Line2D(
                [0], [0], marker="D", color="w", markerfacecolor="#9ca3af",
                markeredgecolor="k", markeredgewidth=0.5, markersize=7.5,
                label="Biomedical Domain Adaptation",
            ),
            Line2D(
                [0], [0], marker="^", color="w", markerfacecolor="#9ca3af",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.5,
                label="Ultrasound Domain Adaptation",
            ),
            Line2D(
                [0], [0], marker="P", color="w", markerfacecolor="#9ca3af",
                markeredgecolor="k", markeredgewidth=0.5, markersize=8.5,
                label="Latent Diffusion Decoder",
            ),
        ]

        left = [header("Pretraining Task (Colour)")] + task_handles
        right = [header("Domain & Architecture (Shape)")] + shape_handles
        diff = len(left) - len(right)
        if diff > 0:
            right += [blank()] * diff
        elif diff < 0:
            left += [blank()] * (-diff)

        axis.legend(
            handles=left + right,
            ncol=2,
            loc="upper left",
            bbox_to_anchor=(0.005, 0.995),
            frameon=True,
            facecolor="white",
            edgecolor="#d1d5db",
            fontsize=8.4,
            columnspacing=1.6,
            handletextpad=0.5,
            labelspacing=0.4,
            borderpad=0.5,
        )

    def _attach_model_map_statistics(
        self,
        axis: plt.Axes,
        raw_dissim: np.ndarray,
        rank_coords: np.ndarray,
        monotonic_stress: float,
        optimal_record: dict[str, Any] | None = None,
    ) -> None:
        """Display Kruskal stress and dynamically computed metrics."""
        rec = optimal_record or {}
        diag = rec.get("diagnostics", {})

        p_val = diag.get("empirical_p_value")
        p_str = ""
        if p_val is not None:
            p_str = " (p < 0.0001)" if p_val < 0.0001 else f" (p = {p_val:.4f})"

        var_share = diag.get("classical_mds_2d_variance_share")
        if var_share is None and raw_dissim is not None:
            triu = np.triu_indices(raw_dissim.shape[0], k=1)
            orig_dist = raw_dissim[triu]
            order = np.argsort(np.argsort(orig_dist)) + 1
            norm_ranks = order / float(len(orig_dist))
            rank_mat = np.zeros_like(raw_dissim)
            rank_mat[triu] = norm_ranks
            rank_mat += rank_mat.T
            var_share = self._compute_classical_mds_variance_share(rank_mat)

        dist_2d = (
            squareform(pdist(rank_coords, metric="euclidean"))
            if rank_coords is not None
            else None
        )
        k5_data = (
            diag.get("k5")
            or rec.get("neighbourhood_diagnostics", {}).get("k5", {})
        )
        trust = k5_data.get("trustworthiness")
        cont = k5_data.get("continuity")
        if (
            (trust is None or cont is None)
            and raw_dissim is not None
            and dist_2d is not None
        ):
            trust, cont = self._compute_neighborhood_preservation(
                raw_dissim, dist_2d, k=5
            )

        stats_lines = [
            f"Kruskal Stress-1 = {monotonic_stress:.3f}{p_str}",
        ]
        if var_share is not None:
            stats_lines.append(f"2D Variance Share = {var_share * 100.0:.1f}%")
        if trust is not None:
            stats_lines.append(f"k=5 Trustworthiness = {trust:.2f}")
        if cont is not None:
            stats_lines.append(f"k=5 Continuity = {cont:.2f}")

        stats_text = "\n".join(stats_lines)

        legend = axis.get_legend()
        pad = 0.45
        fontsize = 8.5
        pad_pts = pad * fontsize
        gap_pts = 6

        lw = legend.get_frame().get_linewidth() if legend else 0.8
        alpha = legend.get_frame().get_alpha() or 0.8 if legend else 0.8
        box_style = dict(
            boxstyle=f"round,pad={pad},rounding_size=0.2",
            facecolor="white",
            edgecolor="#d1d5db",
            linewidth=lw,
            alpha=alpha,
        )
        axis.annotate(
            stats_text,
            xy=(0.0, 0.0),
            xycoords=legend if legend else axis.transAxes,
            xytext=(pad_pts, -(gap_pts + pad_pts)) if legend else (10, 10),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=fontsize,
            bbox=box_style,
            zorder=6,
        )

    @staticmethod
    def _compute_neighborhood_preservation(
        high_dim: np.ndarray,
        low_dim: np.ndarray,
        k: int = 5,
    ) -> tuple[float, float]:
        """Compute trustworthiness and continuity at neighborhood size k."""
        num_items = high_dim.shape[0]
        ranks_high = np.zeros((num_items, num_items), dtype=int)
        ranks_low = np.zeros((num_items, num_items), dtype=int)
        for i in range(num_items):
            order_h = np.argsort(high_dim[i])
            order_h = order_h[order_h != i]
            order_l = np.argsort(low_dim[i])
            order_l = order_l[order_l != i]
            for r_pos, n_idx in enumerate(order_h):
                ranks_high[i, n_idx] = r_pos + 1
            for r_pos, n_idx in enumerate(order_l):
                ranks_low[i, n_idx] = r_pos + 1

        t_pen, c_pen = 0.0, 0.0
        for i in range(num_items):
            low_set = {
                j for j in range(num_items) if j != i and ranks_low[i, j] <= k
            }
            high_set = {
                j for j in range(num_items) if j != i and ranks_high[i, j] <= k
            }
            for intruder in (low_set - high_set):
                t_pen += ranks_high[i, intruder] - k
            for missing in (high_set - low_set):
                c_pen += ranks_low[i, missing] - k

        norm = num_items * k * (2 * num_items - 3 * k - 1)
        trust = float(1.0 - (2.0 / norm) * t_pen) if norm > 0 else 0.0
        cont = float(1.0 - (2.0 / norm) * c_pen) if norm > 0 else 0.0
        return trust, cont

    @staticmethod
    def _compute_classical_mds_variance_share(
        dissimilarity_matrix: np.ndarray,
    ) -> float:
        """Compute top-2 coordinate eigenvalue share."""
        d2 = dissimilarity_matrix ** 2
        row_mean = d2.mean(axis=1, keepdims=True)
        col_mean = d2.mean(axis=0, keepdims=True)
        grand_mean = d2.mean()
        gram = -0.5 * (d2 - row_mean - col_mean + grand_mean)
        evals = np.linalg.eigvalsh(gram)[::-1]
        pos = evals[evals > 0]
        return float(pos[:2].sum() / pos.sum()) if pos.sum() > 0 else 0.0
