# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Plotting utilities for per-cohort rank-monotonic 2D model maps, Shepard
diagrams, and multi-cohort DISTATIS consensus maps.

Input-agnostic: accepts any list of cohorts and any similarity/dissimilarity
measure supported by :class:`ModelManifoldAnalyzer`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Polygon
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression

from representation_analysis.biometrics.geometry.manifold import (
    ModelManifoldAnalyzer,
)
from representation_analysis.encoders import PAPER_ENCODERS

TASK_COLORS: dict[str, str] = {
    "ssl": "#2563eb",
    "vlm": "#7c3aed",
    "seg": "#d97706",
    "sup": "#dc2626",
    "gen": "#0d9488",
}

DEFAULT_ENCODER_META: dict[str, tuple[str, str]] = {
    "DINOv2": ("ssl", "o"),
    "DINOv2-B": ("ssl", "o"),
    "MAE-B": ("ssl", "o"),
    "RAD-DINO": ("ssl", "D"),
    "USFM": ("ssl", "^"),
    "MOFO": ("ssl", "^"),
    "CLIP-LAION-B": ("vlm", "o"),
    "BiomedCLIP": ("vlm", "D"),
    "FetalCLIP": ("vlm", "^"),
    "SAM": ("seg", "o"),
    "MedSAM": ("seg", "D"),
    "UltraSAM": ("seg", "^"),
    "Sup-ViT-B": ("sup", "o"),
    "ResNet50": ("sup", "s"),
    "ConvNeXt-B": ("sup", "s"),
    "SD-DIFT": ("gen", "P"),
}

MEASURE_DISPLAY_LABELS: dict[str, str] = {
    "procrustes": "Procrustes",
    "debiased_cka": "Debiased CKA",
    "mutual_knn": "Mutual k-NN",
    "cknna": "CKNNA",
}


@dataclass(frozen=True)
class CohortSpec:
    """Specification for a single cohort input record."""

    slug: str
    title: str
    path: Path


@dataclass
class CohortManifoldResult:
    """Computed 2D embedding, dissimilarity matrix, and diagnostics for one cohort."""

    spec: CohortSpec
    coords_2d: np.ndarray
    dissim_matrix: np.ndarray
    stress_1: float
    variance_share_2d: float
    trustworthiness_k5: float
    continuity_k5: float
    clusters: dict[str, int]


def apply_serif_publication_style() -> None:
    """Configure Matplotlib rcParams for serif publication figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def build_unified_legend_handles() -> list[Line2D]:
    """Build the two-column Pretraining Task + Domain & Architecture legend."""
    col1 = [
        Line2D(
            [],
            [],
            linestyle="none",
            label=r"$\mathbf{Pretraining\ Task\ (Colour)}$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=TASK_COLORS["ssl"],
            markeredgecolor="#334155",
            markersize=7,
            label="Self-Supervised (DINOv2 / MAE / USFM / MOFO)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=TASK_COLORS["vlm"],
            markeredgecolor="#334155",
            markersize=7,
            label="Vision-Language (CLIP / BiomedCLIP / FetalCLIP)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=TASK_COLORS["seg"],
            markeredgecolor="#334155",
            markersize=7,
            label="Promptable Segmentation (SAM / MedSAM / UltraSAM)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=TASK_COLORS["sup"],
            markeredgecolor="#334155",
            markersize=7,
            label="Supervised ImageNet-1k (ViT / ResNet / ConvNeXt)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=TASK_COLORS["gen"],
            markeredgecolor="#334155",
            markersize=7,
            label="Generative Diffusion (SD-DIFT)",
        ),
    ]
    col2 = [
        Line2D(
            [],
            [],
            linestyle="none",
            label=r"$\mathbf{Domain\ &\ Architecture\ (Shape)}$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#94a3b8",
            markeredgecolor="#334155",
            markersize=7,
            label="Vision Transformer (ViT-B)",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor="#94a3b8",
            markeredgecolor="#334155",
            markersize=7,
            label="Convolutional (ResNet / ConvNeXt)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor="#94a3b8",
            markeredgecolor="#334155",
            markersize=7,
            label="Biomedical Domain Adaptation",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            markerfacecolor="#94a3b8",
            markeredgecolor="#334155",
            markersize=7,
            label="Ultrasound Domain Adaptation",
        ),
        Line2D(
            [0],
            [0],
            marker="P",
            color="w",
            markerfacecolor="#94a3b8",
            markeredgecolor="#334155",
            markersize=7,
            label="Latent Diffusion Decoder",
        ),
    ]
    return col1 + col2


def load_pairwise_record(
    path: Path,
    measure: str,
    encoders: Sequence[str],
) -> dict[str, Any]:
    """Normalize supported JSON schemas into ``{"pairs": {measure: {"A__B": v}}}``."""
    raw = json.loads(path.read_text())
    if "pairs" in raw and measure in raw["pairs"]:
        return raw

    measures_blk = raw.get("measures", {})
    if measure not in measures_blk:
        raise KeyError(
            f"Measure {measure!r} not found in {path} (available: {list(measures_blk.keys())})"
        )
    m_data = measures_blk[measure]
    if "cells" in m_data:
        pairs = {
            k.replace("|", "__"): float(v["value"])
            for k, v in m_data["cells"].items()
        }
        return {"pairs": {measure: pairs}}

    if "per_pair" in m_data:
        pairs = {
            k.replace("|", "__"): float(v)
            for k, v in m_data["per_pair"].items()
        }
        return {"pairs": {measure: pairs}}

    if "similarity" in m_data:
        mat = np.asarray(m_data["similarity"], dtype=np.float64)
        enc_order = list(raw.get("encoder_order", encoders))
        pairs = {}
        for i, ei in enumerate(enc_order):
            for j in range(i + 1, len(enc_order)):
                ej = enc_order[j]
                pairs[f"{ei}__{ej}"] = float(mat[i, j])
        return {"pairs": {measure: pairs}}

    raise ValueError(f"Unrecognized measure payload structure in {path} for {measure!r}")


def analyze_cohort_manifold(
    spec: CohortSpec,
    measure: str = "procrustes",
    encoders: Sequence[str] = PAPER_ENCODERS,
    seed: int = 0,
) -> CohortManifoldResult:
    """Run :class:`ModelManifoldAnalyzer` on one cohort record."""
    enc_list = list(encoders)
    wrapped = load_pairwise_record(spec.path, measure, enc_list)
    analyzer = ModelManifoldAnalyzer(
        wrapped,
        measure=measure,
        null_draws=0,
        seed=seed,
    )
    res = analyzer.analyze()
    d_mat = analyzer._build_dissimilarity_matrix()
    idx_map = [analyzer.panel_encoders.index(e) for e in enc_list]
    d_mat = d_mat[np.ix_(idx_map, idx_map)]

    c_dict = res["coords_2d_rank_monotonic"]
    coords = np.array(
        [
            [c_dict[e][0], c_dict[e][1]]
            if isinstance(c_dict[e], (list, tuple))
            else [c_dict[e]["x"], c_dict[e]["y"]]
            for e in enc_list
        ],
        dtype=np.float64,
    )
    sd = res["shepard_diagnostics"]["rank_monotonic_uncrowded_mds"]
    clusters = {
        str(k): int(v)
        for k, v in res["group_average_clusters"]["cluster_id_per_encoder"].items()
    }
    return CohortManifoldResult(
        spec=spec,
        coords_2d=coords,
        dissim_matrix=d_mat,
        stress_1=float(sd["monotonic_stress1"]),
        variance_share_2d=float(sd["classical_mds_2d_variance_share"]),
        trustworthiness_k5=float(sd["k5"]["trustworthiness"]),
        continuity_k5=float(sd["k5"]["continuity"]),
        clusters=clusters,
    )


def compute_distatis(
    dissim_matrices: Sequence[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Compute DISTATIS 2D compromise and per-cohort partial factor scores."""
    n = dissim_matrices[0].shape[0]
    j_mat = np.eye(n) - np.ones((n, n)) / n
    triu = np.triu_indices(n, k=1)

    s_mats: list[np.ndarray] = []
    for d in dissim_matrices:
        r = np.zeros_like(d, dtype=np.float64)
        r[triu] = rankdata(d[triu]) / len(triu[0])
        r = r + r.T
        s = -0.5 * j_mat @ (r ** 2) @ j_mat
        s = 0.5 * (s + s.T)
        norm = float(np.linalg.norm(s, "fro"))
        s_mats.append(s / (norm if norm > 0 else 1.0))

    k = len(s_mats)
    rv = np.array(
        [[float(np.sum(s_mats[a] * s_mats[b])) for b in range(k)] for a in range(k)]
    )
    _, eigvecs = np.linalg.eigh(rv)
    alpha = np.abs(eigvecs[:, -1])
    alpha = alpha / alpha.sum()

    s_plus = sum(alpha[c] * s_mats[c] for c in range(k))
    s_plus = 0.5 * (s_plus + s_plus.T)
    lam, vecs = np.linalg.eigh(s_plus)
    idx = np.argsort(lam)[::-1]
    lam2 = np.maximum(lam[idx][:2], 1e-12)
    vecs2 = vecs[:, idx][:, :2]

    consensus = vecs2 * np.sqrt(lam2)[None, :]
    partial = [s @ vecs2 / np.sqrt(lam2)[None, :] for s in s_mats]
    return consensus, partial, alpha


def align_to_reference(coords: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes alignment preserving all pairwise Euclidean distances."""
    c = coords - coords.mean(axis=0, keepdims=True)
    r = ref - ref.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(c.T @ r, full_matrices=False)
    return c @ (u @ vt)


def _orient_canonical(
    consensus: np.ndarray,
    partial: list[np.ndarray],
    encoders: Sequence[str],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Orient consensus so MOFO is upper-right and ResNet50 is left, freeing upper-left for legend."""
    sx = -1.0 if ("ResNet50" in encoders and consensus[encoders.index("ResNet50"), 0] > 0) else 1.0
    sy = -1.0 if ("MOFO" in encoders and consensus[encoders.index("MOFO"), 1] < 0) else 1.0
    flip = np.array([[sx, 0.0], [0.0, sy]])
    return consensus @ flip, [p @ flip for p in partial]


def _place_labels_repelled(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: Sequence[str],
    initial_radius: float = 0.055,
) -> None:
    """Place non-overlapping bold labels with short leader lines, avoiding legend/stats."""
    n = len(labels)
    x_span = float(np.ptp(coords[:, 0])) or 1.0
    y_span = float(np.ptp(coords[:, 1])) or 1.0
    rx = initial_radius * x_span
    ry = initial_radius * y_span

    cen = coords.mean(axis=0)
    pos = np.zeros_like(coords)
    for i in range(n):
        v = coords[i] - cen
        norm = float(np.hypot(v[0], v[1]))
        if norm < 1e-9:
            v = np.array([1.0, 1.0])
            norm = float(np.sqrt(2.0))
        pos[i, 0] = coords[i, 0] + rx * (v[0] / norm)
        pos[i, 1] = coords[i, 1] + ry * (v[1] / norm)

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    for _ in range(280):
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dx = (pos[i, 0] - pos[j, 0]) / x_span
                dy = (pos[i, 1] - pos[j, 1]) / y_span
                if abs(dx) < 0.17 and abs(dy) < 0.072:
                    pos[i, 0] += (0.17 - abs(dx)) * (1.0 if dx >= 0 else -1.0) * x_span * 0.25
                    pos[i, 1] += (0.072 - abs(dy)) * (1.0 if dy >= 0 else -1.0) * y_span * 0.35
            for j in range(n):
                dx = (pos[i, 0] - coords[j, 0]) / x_span
                dy = (pos[i, 1] - coords[j, 1]) / y_span
                if abs(dx) < 0.10 and abs(dy) < 0.052:
                    pos[i, 0] += (0.10 - abs(dx)) * (1.0 if dx >= 0 else -1.0) * x_span * 0.2
                    pos[i, 1] += (0.052 - abs(dy)) * (1.0 if dy >= 0 else -1.0) * y_span * 0.3
            xn = (pos[i, 0] - x_min) / (x_max - x_min or 1.0)
            yn = (pos[i, 1] - y_min) / (y_max - y_min or 1.0)
            if xn < 0.62 and yn > 0.56:
                pos[i, 1] -= 0.05 * y_span
            pos[i, 0] += 0.06 * (coords[i, 0] + rx * np.sign(pos[i, 0] - coords[i, 0]) - pos[i, 0])
            pos[i, 1] += 0.06 * (coords[i, 1] + ry * np.sign(pos[i, 1] - coords[i, 1]) - pos[i, 1])

    for i, name in enumerate(labels):
        ha = "left" if pos[i, 0] >= coords[i, 0] else "right"
        va = "bottom" if pos[i, 1] >= coords[i, 1] else "top"
        ax.annotate(
            name,
            xy=(coords[i, 0], coords[i, 1]),
            xytext=(pos[i, 0], pos[i, 1]),
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
            ha=ha,
            va=va,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.72),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.75, shrinkA=0, shrinkB=4),
            zorder=7,
        )


def _group_cluster_points(
    coords: np.ndarray,
    encoders: Sequence[str],
    clusters: dict[str, int],
) -> list[np.ndarray]:
    by_cid: dict[int, list[np.ndarray]] = {}
    for i, enc in enumerate(encoders):
        cid = clusters.get(enc)
        if cid is not None:
            by_cid.setdefault(int(cid), []).append(coords[i])
    return [np.array(pts) for pts in by_cid.values() if len(pts) >= 2]


def _draw_cluster_ellipses(
    ax: plt.Axes,
    coords: np.ndarray,
    encoders: Sequence[str],
    clusters: dict[str, int],
) -> None:
    groups = _group_cluster_points(coords, encoders, clusters)
    span = float(max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]), 1.0))
    for pts in groups:
        if len(pts) == 2:
            diff = pts[1] - pts[0]
            dist = float(np.linalg.norm(diff))
            angle = float(np.degrees(np.arctan2(diff[1], diff[0])))
            w = dist + 0.14 * span
            h = 0.11 * span
            center = pts.mean(axis=0)
        else:
            cov = np.cov(pts, rowvar=False)
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            vals = np.maximum(vals[order], 1e-6)
            vecs = vecs[:, order]
            angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
            w = float(2.0 * 1.9 * np.sqrt(vals[0]) + 0.05 * span)
            h = float(max(2.0 * 1.9 * np.sqrt(vals[1]), 0.09 * span) + 0.04 * span)
            center = pts.mean(axis=0)
        ax.add_patch(
            Ellipse(
                xy=center,
                width=w,
                height=h,
                angle=angle,
                facecolor="#e2e8f0",
                edgecolor="#cbd5e1",
                linestyle="--",
                linewidth=1.0,
                alpha=0.42,
                zorder=1,
            )
        )


def _draw_cluster_convex_hulls(
    ax: plt.Axes,
    coords: np.ndarray,
    encoders: Sequence[str],
    clusters: dict[str, int],
    pad_frac: float = 0.042,
) -> None:
    groups = _group_cluster_points(coords, encoders, clusters)
    span = float(max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]), 1.0))
    pad = pad_frac * span
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ring = np.column_stack([np.cos(angles) * pad, np.sin(angles) * pad])
    for pts in groups:
        buffered = (pts[:, None, :] + ring[None, :, :]).reshape(-1, 2)
        hull = ConvexHull(buffered)
        ax.add_patch(
            Polygon(
                buffered[hull.vertices],
                closed=True,
                facecolor="#e2e8f0",
                edgecolor="#94a3b8",
                linestyle="--",
                linewidth=1.0,
                alpha=0.35,
                zorder=1,
            )
        )


def _draw_model_points(
    ax: plt.Axes,
    coords: np.ndarray,
    encoders: Sequence[str],
    encoder_meta: dict[str, tuple[str, str]],
    size: float = 95.0,
) -> None:
    for i, enc in enumerate(encoders):
        task, marker = encoder_meta.get(enc, ("ssl", "o"))
        ax.scatter(
            coords[i, 0],
            coords[i, 1],
            c=TASK_COLORS.get(task, "#64748b"),
            marker=marker,
            s=size,
            edgecolors="#1e293b",
            linewidths=0.85,
            zorder=5,
        )


def _set_padded_bounds(ax: plt.Axes, coords: np.ndarray) -> None:
    x_span = float(np.ptp(coords[:, 0])) or 1.0
    y_span = float(np.ptp(coords[:, 1])) or 1.0
    ax.set_xlim(coords[:, 0].min() - 0.25 * x_span, coords[:, 0].max() + 0.16 * x_span)
    ax.set_ylim(coords[:, 1].min() - 0.14 * y_span, coords[:, 1].max() + 0.44 * y_span)


def plot_cohort_manifold(
    result: CohortManifoldResult,
    encoders: Sequence[str],
    measure_label: str,
    out_dir: Path,
    measure_slug: str,
    formats: Sequence[str] = ("png", "pdf"),
    encoder_meta: dict[str, tuple[str, str]] = DEFAULT_ENCODER_META,
    show_title: bool = True,
) -> list[Path]:
    """Plot Rank-Monotonic 2D Model Map & MST for one cohort as a standalone figure."""
    coords = result.coords_2d
    fig, ax_map = plt.subplots(figsize=(10.2, 6.8))

    _draw_cluster_ellipses(ax_map, coords, encoders, result.clusters)
    d2_mat = squareform(pdist(coords, metric="euclidean"))
    mst = minimum_spanning_tree(d2_mat).toarray()
    rows_e, cols_e = np.where(mst > 0)
    for r, c in zip(rows_e, cols_e):
        ax_map.plot(
            [coords[r, 0], coords[c, 0]],
            [coords[r, 1], coords[c, 1]],
            color="#64748b",
            linewidth=1.35,
            alpha=0.78,
            zorder=2,
        )

    _set_padded_bounds(ax_map, coords)
    _draw_model_points(ax_map, coords, encoders, encoder_meta, size=95.0)
    _place_labels_repelled(ax_map, coords, encoders)

    ax_map.axhline(0, color="#94a3b8", linestyle=":", lw=0.7, alpha=0.7, zorder=0)
    ax_map.axvline(0, color="#94a3b8", linestyle=":", lw=0.7, alpha=0.7, zorder=0)
    ax_map.grid(True, color="#e2e8f0", linestyle="-", linewidth=0.5, alpha=0.7, zorder=0)
    ax_map.set_xlabel("MDS Dimension 1")
    ax_map.set_ylabel("MDS Dimension 2")
    if show_title:
        ax_map.set_title(f"{measure_label} (MDS) — {result.spec.title}", fontweight="bold", pad=10)

    leg = ax_map.legend(
        handles=build_unified_legend_handles(),
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=0.94,
        columnspacing=1.0,
        handletextpad=0.45,
        borderpad=0.5,
    )
    leg.set_zorder(8)

    stats_txt = (
        f"Kruskal Stress-1 = {result.stress_1:.3f}\n"
        f"2D Variance Share = {result.variance_share_2d * 100:.1f}%\n"
        f"k=5 Trustworthiness = {result.trustworthiness_k5:.2f}\n"
        f"k=5 Continuity = {result.continuity_k5:.2f}"
    )
    ax_map.text(
        0.015,
        0.69,
        stats_txt,
        transform=ax_map.transAxes,
        fontsize=8.0,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
        zorder=8,
    )

    fig.tight_layout()
    saved: list[Path] = []
    for ext in formats:
        p = out_dir / f"cohort_{result.spec.slug}_{measure_slug}_map.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def plot_cohort_shepard(
    result: CohortManifoldResult,
    encoders: Sequence[str],
    measure_label: str,
    out_dir: Path,
    measure_slug: str,
    formats: Sequence[str] = ("png", "pdf"),
    show_title: bool = True,
) -> list[Path]:
    """Plot Shepard diagram for one cohort as a standalone figure."""
    coords = result.coords_2d
    d_mat = result.dissim_matrix
    d2_mat = squareform(pdist(coords, metric="euclidean"))
    fig, ax_shep = plt.subplots(figsize=(8.4, 6.2))

    triu = np.triu_indices(len(encoders), k=1)
    d_obs = d_mat[triu]
    d_emb = d2_mat[triu]
    d_hat = IsotonicRegression(increasing=True).fit(d_obs, d_emb).predict(d_obs)
    order = np.argsort(d_obs)

    slope, intercept = np.polyfit(d_obs, d_emb, 1)
    d_lin = slope * d_obs + intercept
    denom_stress = float(np.sum(d_emb ** 2))
    stress_lin = float(np.sqrt(np.sum((d_emb - d_lin) ** 2) / denom_stress)) if denom_stress > 0 else 0.0

    ax_shep.scatter(
        d_obs,
        d_emb,
        c="#5b8def",
        alpha=0.85,
        s=40,
        edgecolors="#1e293b",
        linewidths=0.45,
        label=r"Raw 2D Pairs $(D_{ij}, d_{ij})$",
        zorder=3,
    )
    ax_shep.plot(
        d_obs[order],
        d_lin[order],
        color="#d97706",
        linestyle="-.",
        linewidth=2.0,
        label=rf"Linear Fit ($\hat{{d}}_{{ij}} = \alpha D_{{ij}} + \beta$, Stress-1$={stress_lin:.3f}$)",
        zorder=4,
    )
    ax_shep.plot(
        d_obs[order],
        d_hat[order],
        color="#dc2626",
        linewidth=2.2,
        label=rf"Monotonic Step ($\hat{{d}}_{{ij}} = \hat{{f}}(D_{{ij}})$, Stress-1$={result.stress_1:.3f}$)",
        zorder=5,
    )
    ax_shep.grid(True, color="#e2e8f0", linestyle="-", linewidth=0.5, alpha=0.7, zorder=0)
    ax_shep.set_xlabel(r"High-Dimensional Dissimilarity $D_{ij} = \sqrt{2(1 - s_{ij})}$")
    ax_shep.set_ylabel(r"2D MDS Euclidean Distance $d_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|_2$")
    if show_title:
        ax_shep.set_title(f"{measure_label} (MDS) — {result.spec.title}", fontweight="bold", pad=10)
    ax_shep.legend(
        loc="upper left",
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=0.94,
    )
    formula_txt = (
        r"$\mathrm{Stress\text{-}1} = \sqrt{\frac{\sum_{i<j}(d_{ij} - \hat{d}_{ij})^2}{\sum_{i<j} d_{ij}^2}}$"
        "\n"
        f"Monotonic Stress-1 $= {result.stress_1:.3f}$"
    )
    ax_shep.text(
        0.97,
        0.04,
        formula_txt,
        transform=ax_shep.transAxes,
        fontsize=8.2,
        horizontalalignment="right",
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
        zorder=6,
    )

    fig.tight_layout()
    saved: list[Path] = []
    for ext in formats:
        p = out_dir / f"cohort_{result.spec.slug}_{measure_slug}_shepard.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def plot_consensus_manifold(
    consensus: np.ndarray,
    partial: list[np.ndarray],
    alpha: np.ndarray,
    cohorts: Sequence[CohortSpec],
    encoders: Sequence[str],
    measure_label: str,
    out_dir: Path,
    measure_slug: str,
    formats: Sequence[str] = ("png", "pdf"),
    encoder_meta: dict[str, tuple[str, str]] = DEFAULT_ENCODER_META,
    consensus_clusters: dict[str, int] | None = None,
    show_title: bool = True,
) -> list[Path]:
    """Plot DISTATIS consensus map with per-encoder cohort dots, ellipses, and unified legend."""
    fig, ax = plt.subplots(figsize=(10.5, 7.2))

    if consensus_clusters:
        _draw_cluster_convex_hulls(ax, consensus, encoders, consensus_clusters)

    for i, enc in enumerate(encoders):
        task, _ = encoder_meta.get(enc, ("ssl", "o"))
        color = TASK_COLORS.get(task, "#64748b")
        pts = np.array([p[i] for p in partial])
        ax.scatter(pts[:, 0], pts[:, 1], color=color, s=14, alpha=0.45, edgecolors="none", zorder=3)
        if len(pts) >= 2:
            cov = np.cov(pts, rowvar=False)
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            vals = np.maximum(vals[order], 1e-6)
            vecs = vecs[:, order]
            angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
            w, h = 2.0 * 1.5 * np.sqrt(vals)
            ax.add_patch(
                Ellipse(
                    xy=pts.mean(axis=0),
                    width=w,
                    height=h,
                    angle=angle,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.14,
                    linewidth=0.6,
                    zorder=2,
                )
            )

    _set_padded_bounds(ax, consensus)
    _draw_model_points(ax, consensus, encoders, encoder_meta, size=105.0)
    _place_labels_repelled(ax, consensus, encoders, initial_radius=0.055)

    ax.axhline(0, color="#94a3b8", linestyle=":", lw=0.7, alpha=0.7, zorder=0)
    ax.axvline(0, color="#94a3b8", linestyle=":", lw=0.7, alpha=0.7, zorder=0)
    ax.grid(True, color="#e2e8f0", linestyle="-", linewidth=0.5, alpha=0.7, zorder=0)
    ax.set_xlabel("Consensus Dimension 1")
    ax.set_ylabel("Consensus Dimension 2")
    if show_title:
        ax.set_title(f"{measure_label} (DISTATIS) — Consensus", fontweight="bold", pad=10)

    leg = ax.legend(
        handles=build_unified_legend_handles(),
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=0.94,
        columnspacing=1.0,
        handletextpad=0.45,
        borderpad=0.5,
    )
    leg.set_zorder(8)

    weights_str = ", ".join(f"{c.slug.upper()}={w:.2f}" for c, w in zip(cohorts, alpha))
    note_lines = [
        f"DISTATIS Cohort Weights:\n{weights_str}",
        f"Ellipses: {len(cohorts)}-cohort spread per encoder",
    ]
    if consensus_clusters:
        note_lines.append("Dashed hulls: consensus clusters")
    ax.text(
        0.015,
        0.69,
        "\n".join(note_lines),
        transform=ax.transAxes,
        fontsize=8.0,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
        zorder=8,
    )

    fig.tight_layout()
    saved: list[Path] = []
    for ext in formats:
        p = out_dir / f"consensus_distatis_{measure_slug}.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def generate_manifold_suite(
    cohorts: Sequence[CohortSpec],
    out_dir: Path,
    *,
    measure: str = "procrustes",
    encoders: Sequence[str] = PAPER_ENCODERS,
    formats: Sequence[str] = ("png", "pdf"),
    seed: int = 0,
    consensus_cluster_threshold: float = 0.85,
    show_title: bool = True,
) -> dict[str, Any]:
    """Generate per-cohort Map+MST and Shepard figures (1 plot per file) and DISTATIS consensus map."""
    apply_serif_publication_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_list = list(encoders)
    measure_label = MEASURE_DISPLAY_LABELS.get(measure, measure)

    cohort_results = [
        analyze_cohort_manifold(spec, measure=measure, encoders=enc_list, seed=seed)
        for spec in cohorts
    ]
    consensus, partial, alpha = compute_distatis([r.dissim_matrix for r in cohort_results])
    consensus, partial = _orient_canonical(consensus, partial, enc_list)

    d_comp = sum(alpha[i] * cohort_results[i].dissim_matrix for i in range(len(cohort_results)))
    z_comp = linkage(squareform(d_comp, checks=False), method="average")
    comp_cids = fcluster(z_comp, t=consensus_cluster_threshold, criterion="distance")
    consensus_clusters = {enc: int(cid) for enc, cid in zip(enc_list, comp_cids)}

    outputs: list[str] = []
    for res in cohort_results:
        res.coords_2d = align_to_reference(res.coords_2d, consensus)
        map_paths = plot_cohort_manifold(
            res,
            enc_list,
            measure_label,
            out_dir,
            measure,
            formats=formats,
            show_title=show_title,
        )
        shep_paths = plot_cohort_shepard(
            res,
            enc_list,
            measure_label,
            out_dir,
            measure,
            formats=formats,
            show_title=show_title,
        )
        outputs.extend(str(p) for p in (*map_paths, *shep_paths))

    consensus_paths = plot_consensus_manifold(
        consensus,
        partial,
        alpha,
        cohorts,
        enc_list,
        measure_label,
        out_dir,
        measure,
        formats=formats,
        consensus_clusters=consensus_clusters,
        show_title=show_title,
    )
    outputs.extend(str(p) for p in consensus_paths)

    summary = {
        "measure": measure,
        "encoders": enc_list,
        "distatis_weights": {c.slug: float(w) for c, w in zip(cohorts, alpha)},
        "cohorts": [
            {
                "slug": r.spec.slug,
                "title": r.spec.title,
                "input": str(r.spec.path),
                "stress_1": r.stress_1,
                "variance_share_2d": r.variance_share_2d,
                "trustworthiness_k5": r.trustworthiness_k5,
                "continuity_k5": r.continuity_k5,
            }
            for r in cohort_results
        ],
        "files": outputs,
    }
    (out_dir / f"manifold_suite_{measure}_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    return summary
