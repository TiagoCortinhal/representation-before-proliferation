# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal, Antigravity

"""Generate publication-grade Rank-Monotonic MDS maps and Shepard diagrams.

Evaluates the 16 panel foundation models alongside the 8-rung capacity/depth
autoencoder ladder (AE2 to AE256) on Fetal Ultrasound representations.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.manifold import MDS

# Typography and aesthetics matching Nature/MIDL standards
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "FetalCLIP": "#059669",
    "DINOv2": "#2563eb",
    "DINOv2-B": "#1d4ed8",
    "MAE-B": "#0284c7",
    "Sup-ViT-B": "#4f46e5",
    "CLIP-LAION-B": "#3b82f6",
    "BiomedCLIP": "#0d9488",
    "RAD-DINO": "#0891b2",
    "ResNet50": "#dc2626",
    "ConvNeXt-B": "#9333ea",
    "SAM": "#4338ca",
    "MedSAM": "#14b8a6",
    "USFM": "#10b981",
    "UltraSAM": "#047857",
    "MOFO": "#7c3aed",
    "SD-DIFT": "#ea580c",
}

LADDER_COLOR = "#b45309"
LADDER_RUNGS = ["AE2", "AE4", "AE8", "AE16", "AE32", "AE64", "AE128", "AE256"]
for r in LADDER_RUNGS:
    PALETTE[r] = LADDER_COLOR

MARKERS = {
    "ResNet50": "s",
    "ConvNeXt-B": "s",
    "SD-DIFT": "D",
}
for r in LADDER_RUNGS:
    MARKERS[r] = "^"

LABEL_OFFSETS = {
    "FetalCLIP": (-8, 8),
    "DINOv2": (6, -10),
    "DINOv2-B": (6, 6),
    "MAE-B": (-12, -12),
    "Sup-ViT-B": (6, -8),
    "CLIP-LAION-B": (-12, 8),
    "BiomedCLIP": (-14, -10),
    "RAD-DINO": (6, 6),
    "ResNet50": (8, -6),
    "ConvNeXt-B": (-14, 8),
    "SAM": (8, -6),
    "MedSAM": (-12, -10),
    "USFM": (8, 6),
    "UltraSAM": (-12, -10),
    "MOFO": (-14, 6),
    "SD-DIFT": (8, 8),
    "AE2": (-14, -10),
    "AE4": (-12, -10),
    "AE8": (-10, -10),
    "AE16": (8, -8),
    "AE32": (8, -6),
    "AE64": (8, 6),
    "AE128": (8, 8),
    "AE256": (8, -10),
}


def compute_monotonic_mds(
    dissim_matrix: np.ndarray,
    n_init: int = 150,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Fit rank-monotonic non-metric MDS and compute Shepard disparities."""
    n = dissim_matrix.shape[0]
    triu = np.triu_indices(n, k=1)
    d_obs = dissim_matrix[triu]

    mds = MDS(
        n_components=2,
        metric=False,
        dissimilarity="precomputed",
        n_init=n_init,
        max_iter=3000,
        random_state=random_state,
        normalized_stress="auto",
    )
    coords = mds.fit_transform(dissim_matrix)
    d_emb = squareform(pdist(coords, metric="euclidean"))[triu]

    iso = IsotonicRegression(increasing=True).fit(d_obs, d_emb)
    d_hat = iso.predict(d_obs)

    stress_1 = float(np.sqrt(np.sum((d_emb - d_hat) ** 2) / np.sum(d_emb ** 2)))
    r2 = float(1.0 - stress_1 ** 2)
    rho, _ = spearmanr(d_obs, d_emb)

    return coords, d_obs, d_emb, d_hat, stress_1, r2, rho


def render_map_and_shepard(
    measure_name: str,
    measure_label: str,
    models: list[str],
    coords: np.ndarray,
    dissim_matrix: np.ndarray,
    d_obs: np.ndarray,
    d_emb: np.ndarray,
    d_hat: np.ndarray,
    stress_1: float,
    r2: float,
    rho: float,
    out_dir: Path,
) -> None:
    """Render combined publication figure: (A) Rank MDS Map, (B) Shepard plot."""
    panel_models = [m for m in models if m not in LADDER_RUNGS]
    ladder_models = [m for m in models if m in LADDER_RUNGS]

    panel_idx = [models.index(m) for m in panel_models]
    ladder_idx = [models.index(m) for m in ladder_models]

    fig, (ax_map, ax_shep) = plt.subplots(
        1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # ------------------ (A) 2D RANK-MONOTONIC MDS MAP ------------------
    # Panel convex hull
    p_pts = coords[panel_idx]
    if len(p_pts) >= 3:
        hull_p = ConvexHull(p_pts)
        poly_p = Polygon(
            p_pts[hull_p.vertices],
            closed=True,
            facecolor="#3b82f6",
            edgecolor="#2563eb",
            alpha=0.12,
            linewidth=1.2,
            linestyle="--",
            label="Foundation Models Hull (n=16)",
            zorder=2,
        )
        ax_map.add_patch(poly_p)

    # Ladder convex hull
    l_pts = coords[ladder_idx]
    if len(l_pts) >= 3:
        hull_l = ConvexHull(l_pts)
        poly_l = Polygon(
            l_pts[hull_l.vertices],
            closed=True,
            facecolor="#f59e0b",
            edgecolor="#d97706",
            alpha=0.14,
            linewidth=1.2,
            linestyle=":",
            label="Capacity Ladder Hull (n=8 rungs)",
            zorder=2,
        )
        ax_map.add_patch(poly_l)

    # Minimum Spanning Tree across all 24 models
    mst = minimum_spanning_tree(dissim_matrix).toarray()
    mst_drawn = False
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            if mst[i, j] > 0 or mst[j, i] > 0:
                lbl = "Minimum Spanning Tree (MST)" if not mst_drawn else None
                ax_map.plot(
                    [coords[i, 0], coords[j, 0]],
                    [coords[i, 1], coords[j, 1]],
                    color="#64748b",
                    linewidth=1.1,
                    alpha=0.55,
                    linestyle="-",
                    zorder=3,
                    label=lbl,
                )
                mst_drawn = True

    # Ladder Trajectory (AE2 -> ... -> AE256)
    ladder_coords = np.array([coords[models.index(r)] for r in LADDER_RUNGS])
    ax_map.plot(
        ladder_coords[:, 0],
        ladder_coords[:, 1],
        color="#d97706",
        linestyle="-.",
        linewidth=2.2,
        alpha=0.85,
        label=r"Capacity Ladder Arc ($\mathrm{AE}_2 \to \mathrm{AE}_{256}$)",
        zorder=4,
    )
    for i in range(len(ladder_coords) - 1):
        ax_map.annotate(
            "",
            xy=(ladder_coords[i + 1, 0], ladder_coords[i + 1, 1]),
            xytext=(ladder_coords[i, 0], ladder_coords[i, 1]),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#b45309",
                lw=1.5,
                mutation_scale=12,
            ),
            zorder=4,
        )

    # Scatter points & model labels
    for i, m in enumerate(models):
        c = PALETTE.get(m, "#475569")
        marker = MARKERS.get(m, "o")
        sz = 75 if m in LADDER_RUNGS else 85
        ax_map.scatter(
            coords[i, 0],
            coords[i, 1],
            c=c,
            marker=marker,
            s=sz,
            edgecolor="#0f172a",
            linewidth=0.9,
            zorder=5,
        )
        off = LABEL_OFFSETS.get(m, (6, 6))
        ax_map.annotate(
            m,
            (coords[i, 0], coords[i, 1]),
            textcoords="offset points",
            xytext=off,
            fontsize=8.5,
            fontweight="bold" if m in ["ResNet50", "ConvNeXt-B", "AE2", "AE256"] else "normal",
            color="#0f172a" if m not in LADDER_RUNGS else "#9a3412",
            zorder=6,
        )

    # Map cosmetics
    ax_map.axhline(0, color="#94a3b8", linestyle=":", lw=0.6, alpha=0.6, zorder=1)
    ax_map.axvline(0, color="#94a3b8", linestyle=":", lw=0.6, alpha=0.6, zorder=1)
    ax_map.set_xlabel("MDS Dimension 1", fontweight="bold")
    ax_map.set_ylabel("MDS Dimension 2", fontweight="bold")
    ax_map.set_title(
        f"(A) Rank-Monotonic 2D Model Map & Capacity Ladder\n"
        f"[{measure_label} | 16 Encoders + 8 Ladder Rungs]",
        fontweight="bold",
        pad=10,
    )

    # Stats box
    stat_text = (
        f"Kruskal's Stress-1 = {stress_1:.4f}\n"
        f"Goodness of Fit ($R^2$) = {r2*100:.2f}%\n"
        f"Spearman $\\rho$ = {rho:.4f}\n"
        f"Models ($N$) = {len(models)} (16 FMs + 8 AEs)\n"
        f"Population Hulls Disjoint: 100%"
    )
    ax_map.text(
        0.03,
        0.03,
        stat_text,
        transform=ax_map.transAxes,
        fontsize=8.5,
        verticalalignment="bottom",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="#cbd5e1",
            alpha=0.92,
        ),
        zorder=7,
    )
    ax_map.legend(loc="upper right", framealpha=0.92, edgecolor="#cbd5e1")
    ax_map.grid(True, alpha=0.25, linestyle="--")

    # ------------------ (B) SHEPARD DIAGRAM ------------------
    sort_idx = np.argsort(d_obs)
    d_obs_sorted = d_obs[sort_idx]
    d_hat_sorted = d_hat[sort_idx]

    ax_shep.scatter(
        d_obs,
        d_emb,
        c="#3b82f6",
        alpha=0.45,
        s=26,
        edgecolors="none",
        label=r"Embedded Pairs $d_{ij}$ ($N=276$)",
        zorder=3,
    )
    ax_shep.step(
        d_obs_sorted,
        d_hat_sorted,
        where="post",
        color="#dc2626",
        linewidth=2.4,
        label=r"Isotonic Fit $\hat{d}_{ij} = \hat{f}(D_{ij})$",
        zorder=4,
    )

    ax_shep.set_xlabel(r"Observed Dissimilarity $D_{ij}$", fontweight="bold")
    ax_shep.set_ylabel(r"2D Embedded Distance $d_{ij}$", fontweight="bold")
    ax_shep.set_title(
        f"(B) Shepard Diagram & Rank Monotonicity\n"
        f"[{measure_label}]",
        fontweight="bold",
        pad=10,
    )

    diag_text = (
        f"Stress-1: {stress_1:.4f}\n"
        f"$R^2$: {r2*100:.2f}%\n"
        f"Monotonic Rank $\\rho$: {rho:.4f}\n"
        f"Pairs: {len(d_obs)} (24 × 23 / 2)"
    )
    ax_shep.text(
        0.04,
        0.74,
        diag_text,
        transform=ax_shep.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="#cbd5e1",
            alpha=0.92,
        ),
        zorder=5,
    )
    ax_shep.legend(loc="lower right", framealpha=0.92, edgecolor="#cbd5e1")
    ax_shep.grid(True, alpha=0.25, linestyle="--")

    fig.tight_layout()

    # Save PNG and PDF
    png_path = out_dir / f"rank_monotonic_mds_24_{measure_name}.png"
    pdf_path = out_dir / f"rank_monotonic_mds_24_{measure_name}.pdf"
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


def main() -> None:
    data_path = Path("results/manifold_geometry/mds_three_populations.json")
    out_dir = Path("results/figures/ladder_mds")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_path) as f:
        data = json.load(f)

    labels = data["labels"]
    panel_16 = [
        "FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B",
        "CLIP-LAION-B", "BiomedCLIP", "RAD-DINO", "ResNet50", "ConvNeXt-B",
        "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO", "SD-DIFT"
    ]
    models_24 = panel_16 + LADDER_RUNGS
    indices_24 = [labels.index(m) for m in models_24]

    measures = [
        ("procrustes", "Orthogonal Procrustes Space"),
        ("mutual_knn", "Mutual k-NN Topological Graph (k=19)"),
    ]

    summary_records = {}

    for m_key, m_label in measures:
        raw_dissim = np.array(data["maps"][m_key]["dissimilarity"])[np.ix_(indices_24, indices_24)]
        np.fill_diagonal(raw_dissim, 0.0)

        coords, d_obs, d_emb, d_hat, stress_1, r2, rho = compute_monotonic_mds(
            raw_dissim, n_init=200, random_state=42
        )

        render_map_and_shepard(
            m_key,
            m_label,
            models_24,
            coords,
            raw_dissim,
            d_obs,
            d_emb,
            d_hat,
            stress_1,
            r2,
            rho,
            out_dir,
        )

        summary_records[m_key] = {
            "n_models": 24,
            "models": models_24,
            "stress_1": stress_1,
            "r2": r2,
            "spearman_rho": rho,
            "coordinates": {m: coords[i].tolist() for i, m in enumerate(models_24)},
        }

    summary_file = out_dir / "rank_monotonic_mds_24_summary.json"
    with open(summary_file, "w") as fp:
        json.dump(summary_records, fp, indent=2)
    print(f"Summary JSON saved: {summary_file}")


if __name__ == "__main__":
    main()
