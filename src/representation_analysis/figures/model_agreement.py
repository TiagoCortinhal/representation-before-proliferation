# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>
"""Cross-measure geometric, monotonic, and topological agreement plots.

Generates standalone publication figures evaluating concordance across:
- Debiased Linear CKA
- Procrustes distance
- CKNNA
- Mutual k-NN
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import pearsonr, spearmanr
from sklearn.manifold import MDS


class ModelAgreementMixin:
    """Methods for evaluating and visualizing cross-measure agreement."""

    MEASURE_KEYS = ["procrustes", "debiased_cka", "cknna", "mutual_knn"]
    MEASURE_LABELS = [
        "Procrustes",
        "Debiased CKA",
        "CKNNA",
        r"Mutual $k$-NN",
    ]

    def _apply_latex_font_defaults(self) -> None:
        """Configure matplotlib with Computer Modern LaTeX typography."""
        plt.rcParams.update({
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "mathtext.rm": "serif",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "figure.dpi": 200,
        })

    def plot_cross_measure_agreement_suite(
        self,
        agreement_record: dict[str, Any],
        output_path: Path,
    ) -> list[Path]:
        """Generate all four standalone cross-measure agreement figures."""
        self._apply_latex_font_defaults()
        dissims, coords, stresses, lin_r2 = self._prepare_cross_measure_data(
            agreement_record
        )
        if not dissims:
            return []

        out1 = output_path / "cross_measure_input_dissimilarity_concordance.png"
        self._plot_input_concordance(dissims, out1)

        out2 = output_path / "cross_measure_2d_mds_spatial_congruence.png"
        self._plot_spatial_congruence(coords, out2)

        out3 = output_path / "cross_measure_shepard_diagnostics_fidelity.png"
        self._plot_shepard_fidelity(stresses, lin_r2, out3)

        out4 = (
            output_path
            / "cross_measure_discrete_topology_neighborhood_overlap.png"
        )
        self._plot_topology_overlap(dissims, coords, out4)

        return [out1, out2, out3, out4]

    def _prepare_cross_measure_data(
        self, agreement_record: dict[str, Any]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, float],
    ]:
        """Compute dissimilarities, 2D MDS, stress, and linear R^2."""
        meas_dict = agreement_record.get("measures", {})
        if not all(m in meas_dict for m in self.MEASURE_KEYS):
            return {}, {}, {}, {}

        dissims: dict[str, np.ndarray] = {}
        coords: dict[str, np.ndarray] = {}
        stresses: dict[str, float] = {}
        lin_r2: dict[str, float] = {}

        n_enc = len(meas_dict["procrustes"]["encoder_order"])
        triu_idx = np.triu_indices(n_enc, k=1)

        for m_key in self.MEASURE_KEYS:
            sim_mat = np.array(meas_dict[m_key]["matrix_16x16"], dtype=float)
            raw_d = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - sim_mat)))
            np.fill_diagonal(raw_d, 0.0)
            dissims[m_key] = raw_d

            mds_init = MDS(
                n_components=2,
                metric=True,
                dissimilarity="precomputed",
                random_state=0,
                n_init=16,
                normalized_stress="auto",
            )
            init_c = mds_init.fit_transform(raw_d)
            c_rank, s_val = self._compute_rank_monotonic_embedding(  # type: ignore
                raw_d, init_c
            )
            coords[m_key] = c_rank
            stresses[m_key] = s_val

            d2d = pdist(c_rank)
            r_val, _ = pearsonr(raw_d[triu_idx], d2d)
            lin_r2[m_key] = float(r_val**2)

        return dissims, coords, stresses, lin_r2

    def _plot_input_concordance(
        self, dissims: dict[str, np.ndarray], output_path: Path
    ) -> None:
        """Plot pairwise input dissimilarity Spearman rank correlation."""
        n_m = len(self.MEASURE_KEYS)
        mat = np.ones((n_m, n_m))
        triu = np.triu_indices(len(next(iter(dissims.values()))), k=1)

        for i in range(n_m):
            for j in range(n_m):
                if i != j:
                    v1 = dissims[self.MEASURE_KEYS[i]][triu]
                    v2 = dissims[self.MEASURE_KEYS[j]][triu]
                    mat[i, j], _ = spearmanr(v1, v2)

        fig, axis = plt.subplots(figsize=(6.8, 5.8))
        im = axis.imshow(mat, cmap="Blues", vmin=0.6, vmax=1.0)
        axis.set_title(
            r"Input Dissimilarity Concordance (Spearman $\rho$)" + "\n"
            r"(120 Pairwise Model Representation Distances)",
            pad=12,
        )
        axis.set_xticks(range(n_m))
        axis.set_yticks(range(n_m))
        axis.set_xticklabels(
            self.MEASURE_LABELS, rotation=20, ha="right"
        )
        axis.set_yticklabels(self.MEASURE_LABELS)
        cbar = fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04)
        cbar.set_label(r"Spearman Rank Correlation ($\rho$)")

        for i in range(n_m):
            for j in range(n_m):
                val = mat[i, j]
                col = "white" if val > 0.82 else "black"
                axis.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    color=col,
                    weight="bold",
                )

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def _plot_spatial_congruence(
        self, coords: dict[str, np.ndarray], output_path: Path
    ) -> None:
        """Plot Orthogonal Procrustes correlation between 2D MDS planes."""
        n_m = len(self.MEASURE_KEYS)
        mat = np.ones((n_m, n_m))

        for i in range(n_m):
            for j in range(n_m):
                if i != j:
                    c1 = coords[self.MEASURE_KEYS[i]]
                    c2 = coords[self.MEASURE_KEYS[j]]
                    _, _, disp = procrustes(c1, c2)
                    mat[i, j] = np.sqrt(max(0.0, 1.0 - disp))

        fig, axis = plt.subplots(figsize=(6.8, 5.8))
        im = axis.imshow(mat, cmap="YlGnBu", vmin=0.35, vmax=1.0)
        axis.set_title(
            r"2D MDS Spatial Geometry Congruence ($R_{\mathrm{proc}}$)" + "\n"
            r"(Orthogonal Superimposition on 2D Embeddings)",
            pad=12,
        )
        axis.set_xticks(range(n_m))
        axis.set_yticks(range(n_m))
        axis.set_xticklabels(
            self.MEASURE_LABELS, rotation=20, ha="right"
        )
        axis.set_yticklabels(self.MEASURE_LABELS)
        cbar = fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04)
        cbar.set_label(
            r"Procrustes Correlation $R_{\mathrm{proc}} = \sqrt{1 - M^2}$"
        )

        for i in range(n_m):
            for j in range(n_m):
                val = mat[i, j]
                col = "white" if val > 0.75 else "black"
                axis.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    color=col,
                    weight="bold",
                )

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def _plot_shepard_fidelity(
        self,
        stresses: dict[str, float],
        lin_r2: dict[str, float],
        output_path: Path,
    ) -> None:
        """Plot Kruskal stress-1, linear R^2, and non-metric R^2."""
        fig, axis = plt.subplots(figsize=(7.4, 5.3))
        x_pos = np.arange(len(self.MEASURE_KEYS))
        width = 0.25

        s_vals = [stresses[m] for m in self.MEASURE_KEYS]
        lin_vals = [lin_r2[m] for m in self.MEASURE_KEYS]
        nonm_vals = [1.0 - (stresses[m] ** 2) for m in self.MEASURE_KEYS]

        r1 = axis.bar(
            x_pos - width,
            s_vals,
            width,
            label=r"Kruskal Stress-1 ($S_1$)",
            color="#e11d48",
            alpha=0.88,
        )
        r2 = axis.bar(
            x_pos,
            lin_vals,
            width,
            label=r"Linear Fit $R^2$",
            color="#f59e0b",
            alpha=0.88,
        )
        r3 = axis.bar(
            x_pos + width,
            nonm_vals,
            width,
            label=r"Non-metric $R^2$ ($1 - S_1^2$)",
            color="#10b981",
            alpha=0.88,
        )

        axis.set_title(
            r"Shepard Diagnostics & Ordination Fidelity" + "\n"
            r"(Non-metric vs Linear Fit across Measures)",
            pad=12,
        )
        axis.set_xticks(x_pos)
        axis.set_xticklabels(self.MEASURE_LABELS)
        axis.set_ylim(0.0, 1.12)
        axis.set_ylabel(r"Metric Value / Proportion ($R^2$, $S_1$)")
        axis.legend(
            frameon=True,
            facecolor="white",
            edgecolor="#d1d5db",
            fontsize=9.0,
            loc="upper right",
        )
        axis.grid(axis="y", linestyle="--", alpha=0.35)

        for rect in r1:
            h = rect.get_height()
            axis.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#be123c",
            )
        for rect in r2:
            h = rect.get_height()
            axis.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#b45309",
            )
        for rect in r3:
            h = rect.get_height()
            axis.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#047857",
                weight="bold",
            )

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def _plot_topology_overlap(
        self,
        dissims: dict[str, np.ndarray],
        coords: dict[str, np.ndarray],
        output_path: Path,
    ) -> None:
        """Plot MST edge overlap and k-NN Jaccard similarity across pairs."""
        n_enc = len(next(iter(dissims.values())))
        pairs = [
            ("procrustes", "debiased_cka"),
            ("procrustes", "mutual_knn"),
            ("debiased_cka", "mutual_knn"),
            ("procrustes", "cknna"),
            ("cknna", "mutual_knn"),
        ]
        pair_labels = [
            "Proc-CKA",
            r"Proc-$k$NN",
            r"CKA-$k$NN",
            "Proc-CKNNA",
            r"CKNNA-$k$NN",
        ]

        mst_overlaps = []
        for m1, m2 in pairs:
            mst1 = minimum_spanning_tree(dissims[m1]).toarray() > 0
            mst2 = minimum_spanning_tree(dissims[m2]).toarray() > 0
            e1 = {
                (r, c)
                for r in range(n_enc)
                for c in range(r + 1, n_enc)
                if mst1[r, c] or mst1[c, r]
            }
            e2 = {
                (r, c)
                for r in range(n_enc)
                for c in range(r + 1, n_enc)
                if mst2[r, c] or mst2[c, r]
            }
            mst_overlaps.append(len(e1 & e2) / float(len(e1)))

        knn_jacc: dict[int, list[float]] = {1: [], 3: [], 5: []}
        for k_val in [1, 3, 5]:
            for m1, m2 in pairs:
                d1 = squareform(pdist(coords[m1]))
                d2 = squareform(pdist(coords[m2]))
                np.fill_diagonal(d1, np.inf)
                np.fill_diagonal(d2, np.inf)
                jaccs = []
                for i in range(n_enc):
                    nn1 = set(np.argsort(d1[i])[:k_val])
                    nn2 = set(np.argsort(d2[i])[:k_val])
                    jaccs.append(len(nn1 & nn2) / float(len(nn1 | nn2)))
                knn_jacc[k_val].append(float(np.mean(jaccs)))

        fig, axis = plt.subplots(figsize=(7.6, 5.3))
        xp = np.arange(len(pairs))
        b_width = 0.18

        axis.bar(
            xp - 1.5 * b_width,
            mst_overlaps,
            b_width,
            label="MST Edges Overlap",
            color="#6366f1",
            alpha=0.9,
        )
        axis.bar(
            xp - 0.5 * b_width,
            knn_jacc[1],
            b_width,
            label=r"$k=1$ NN Jaccard",
            color="#0ea5e9",
            alpha=0.9,
        )
        axis.bar(
            xp + 0.5 * b_width,
            knn_jacc[3],
            b_width,
            label=r"$k=3$ NN Jaccard",
            color="#14b8a6",
            alpha=0.9,
        )
        axis.bar(
            xp + 1.5 * b_width,
            knn_jacc[5],
            b_width,
            label=r"$k=5$ NN Jaccard",
            color="#84cc16",
            alpha=0.9,
        )

        axis.set_title(
            r"Discrete Topology & Neighborhood Overlap" + "\n"
            r"(Minimum Spanning Tree Edges \& $k$-NN Jaccard)",
            pad=12,
        )
        axis.set_xticks(xp)
        axis.set_xticklabels(pair_labels)
        axis.set_ylim(0.0, 1.10)
        axis.set_ylabel("Overlap Proportion")
        axis.legend(
            frameon=True,
            facecolor="white",
            edgecolor="#d1d5db",
            fontsize=9.0,
            loc="upper right",
        )
        axis.grid(axis="y", linestyle="--", alpha=0.35)

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
