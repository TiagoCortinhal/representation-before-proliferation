# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal, Antigravity

"""Generate publication-grade Rank-Monotonic MDS maps for the timm ResNet Depth Ladder.

Evaluates the 16 foundation models alongside the timm pretrained ResNet depth series:
resnet18a1 -> resnet34a1 -> ResNet50 (resnet50.a1_in1k) -> resnet101a1 -> resnet152a1
on Fetal Ultrasound representations (N = 20 models).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.manifold import MDS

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
    "ConvNeXt-B": "#9333ea",
    "SAM": "#4338ca",
    "MedSAM": "#14b8a6",
    "USFM": "#10b981",
    "UltraSAM": "#047857",
    "MOFO": "#7c3aed",
    "SD-DIFT": "#ea580c",
    # ResNet depth ladder palette (shades of deep red/crimson)
    "resnet18a1": "#f87171",
    "resnet34a1": "#ef4444",
    "ResNet50": "#dc2626",
    "resnet101a1": "#b91c1c",
    "resnet152a1": "#991b1b",
}

RESNET_LADDER = ["resnet18a1", "resnet34a1", "ResNet50", "resnet101a1", "resnet152a1"]

MARKERS = {
    "ConvNeXt-B": "D",
    "SD-DIFT": "p",
    "resnet18a1": "s",
    "resnet34a1": "s",
    "ResNet50": "s",
    "resnet101a1": "s",
    "resnet152a1": "s",
}

LABEL_OFFSETS = {
    "FetalCLIP": (-8, 8),
    "DINOv2": (6, -10),
    "DINOv2-B": (6, 6),
    "MAE-B": (-12, -12),
    "Sup-ViT-B": (6, -8),
    "CLIP-LAION-B": (-12, 8),
    "BiomedCLIP": (-14, -10),
    "RAD-DINO": (6, 6),
    "ConvNeXt-B": (-14, 8),
    "SAM": (8, -6),
    "MedSAM": (-12, -10),
    "USFM": (8, 6),
    "UltraSAM": (-12, -10),
    "MOFO": (-14, 6),
    "SD-DIFT": (8, 8),
    "resnet18a1": (-14, 8),
    "resnet34a1": (-14, -12),
    "ResNet50": (8, -10),
    "resnet101a1": (8, 6),
    "resnet152a1": (8, 8),
}


def fit_rank_monotonic_mds(
    dissim_matrix: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Fit rank-monotonic non-metric MDS initialized with classical MDS."""
    n = dissim_matrix.shape[0]
    triu = np.triu_indices(n, k=1)
    d_obs = dissim_matrix[triu]

    mds = MDS(
        n_components=2,
        metric=False,
        dissimilarity="precomputed",
        init="classical_mds",
        n_init=1,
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


def render_resnet_ladder_figure(
    measure_key: str,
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
    """Render combined 2-panel figure: (A) 2D Model Map, (B) Shepard diagram."""
    fig, (ax_map, ax_shep) = plt.subplots(
        1, 2, figsize=(14.2, 6.4), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # 1. Foundation Models Hull (excluding non-ResNet50 ladder variants)
    fm_models = [m for m in models if m not in ["resnet18a1", "resnet34a1", "resnet101a1", "resnet152a1"]]
    fm_idx = [models.index(m) for m in fm_models]
    pts_fm = coords[fm_idx]
    if len(pts_fm) >= 3:
        hull_fm = ConvexHull(pts_fm)
        poly_fm = Polygon(
            pts_fm[hull_fm.vertices],
            closed=True,
            facecolor="#3b82f6",
            edgecolor="#2563eb",
            alpha=0.10,
            linewidth=1.2,
            linestyle="--",
            label="16 Foundation Encoders Hull",
            zorder=2,
        )
        ax_map.add_patch(poly_fm)

    # 2. ResNet Depth Ladder Hull
    ladder_idx = [models.index(m) for m in RESNET_LADDER]
    pts_ladder = coords[ladder_idx]
    if len(pts_ladder) >= 3:
        hull_ladder = ConvexHull(pts_ladder)
        poly_ladder = Polygon(
            pts_ladder[hull_ladder.vertices],
            closed=True,
            facecolor="#ef4444",
            edgecolor="#dc2626",
            alpha=0.15,
            linewidth=1.2,
            linestyle=":",
            label="timm ResNet Depth Ladder Hull",
            zorder=2,
        )
        ax_map.add_patch(poly_ladder)

    # 3. Minimum Spanning Tree across all 20 models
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

    # 4. ResNet Depth Scaling Trajectory
    r_coords = np.array([coords[models.index(m)] for m in RESNET_LADDER])
    ax_map.plot(
        r_coords[:, 0],
        r_coords[:, 1],
        color="#dc2626",
        linestyle="-.",
        linewidth=2.4,
        alpha=0.9,
        label=r"ResNet Depth Trajectory ($18 \to 34 \to 50 \to 101 \to 152$)",
        zorder=4,
    )
    for i in range(len(r_coords) - 1):
        ax_map.annotate(
            "",
            xy=(r_coords[i + 1, 0], r_coords[i + 1, 1]),
            xytext=(r_coords[i, 0], r_coords[i, 1]),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#b91c1c",
                lw=1.6,
                mutation_scale=14,
            ),
            zorder=4,
        )

    # 5. Model Scatter & Labels
    for i, m in enumerate(models):
        c = PALETTE.get(m, "#475569")
        marker = MARKERS.get(m, "o")
        is_resnet = m in RESNET_LADDER
        sz = 95 if is_resnet else 75
        ax_map.scatter(
            coords[i, 0],
            coords[i, 1],
            c=c,
            marker=marker,
            s=sz,
            edgecolor="#0f172a",
            linewidth=1.0,
            zorder=5,
        )
        off = LABEL_OFFSETS.get(m, (6, 6))
        disp_name = "ResNet-50 (Panel)" if m == "ResNet50" else m
        ax_map.annotate(
            disp_name,
            (coords[i, 0], coords[i, 1]),
            textcoords="offset points",
            xytext=off,
            fontsize=8.5,
            fontweight="bold" if is_resnet or m in ["ConvNeXt-B", "DINOv2", "FetalCLIP"] else "normal",
            color="#991b1b" if is_resnet else "#0f172a",
            zorder=6,
        )

    ax_map.axhline(0, color="#94a3b8", linestyle=":", lw=0.6, alpha=0.6, zorder=1)
    ax_map.axvline(0, color="#94a3b8", linestyle=":", lw=0.6, alpha=0.6, zorder=1)
    ax_map.set_xlabel("MDS Dimension 1", fontweight="bold")
    ax_map.set_ylabel("MDS Dimension 2", fontweight="bold")
    ax_map.set_title(
        f"(A) Rank-Monotonic MDS: timm ResNet Depth Ladder & 16 Foundation Models\n"
        f"[{measure_label} | N = 20 Encoders]",
        fontweight="bold",
        pad=10,
    )

    stat_text = (
        f"Kruskal's Stress-1 = {stress_1:.4f}\n"
        f"Goodness of Fit ($R^2$) = {r2*100:.2f}%\n"
        f"Spearman $\\rho$ = {rho:.4f}\n"
        f"Depth Ladder: ResNet-18 -> 34 -> 50 -> 101 -> 152\n"
        f"Recipe: timm a1_in1k (Modern RandAugment/Mixup)"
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
        alpha=0.50,
        s=28,
        edgecolors="none",
        label=r"Embedded Pairs $d_{ij}$ ($N=190$)",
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
        f"(B) Shepard Diagram & Monotonicity\n"
        f"[{measure_label}]",
        fontweight="bold",
        pad=10,
    )

    diag_text = (
        f"Stress-1: {stress_1:.4f}\n"
        f"Linear $R^2$: {r2*100:.2f}%\n"
        f"Monotonic Rank $\\rho$: {rho:.4f}\n"
        f"Pairs: {len(d_obs)} (20 × 19 / 2)"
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

    png_path = out_dir / f"resnet_depth_ladder_mds_{measure_key}.png"
    pdf_path = out_dir / f"resnet_depth_ladder_mds_{measure_key}.pdf"
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


def main() -> None:
    data_path = Path("results/resnet_depth_ladder/item16b_encoder_map_20.json")
    out_dir = Path("results/figures/resnet_depth_ladder")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_path) as f:
        data = json.load(f)

    models_20 = data["model_order"]

    measures = [
        ("procrustes", "Orthogonal Procrustes Space"),
        ("debiased_cka", "Debiased Linear CKA Space"),
    ]

    summary_records = {}

    for m_key, m_label in measures:
        raw_dissim = np.array(data["measures"][m_key]["dissimilarity"])
        np.fill_diagonal(raw_dissim, 0.0)

        coords, d_obs, d_emb, d_hat, stress_1, r2, rho = fit_rank_monotonic_mds(
            raw_dissim, random_state=42
        )

        render_resnet_ladder_figure(
            m_key,
            m_label,
            models_20,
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
            "n_models": 20,
            "models": models_20,
            "stress_1": stress_1,
            "r2": r2,
            "spearman_rho": rho,
            "coordinates": {m: coords[i].tolist() for i, m in enumerate(models_20)},
        }

    summary_file = out_dir / "resnet_depth_ladder_mds_summary.json"
    with open(summary_file, "w") as fp:
        json.dump(summary_records, fp, indent=2)
    print(f"Summary saved: {summary_file}")


if __name__ == "__main__":
    main()
