# SPDX-License-Identifier: CC-BY-4.0
"""Publication-ready, input-agnostic plotting for cross-cohort model manifolds.

Generates:
  1. Stand-alone DISTATIS consensus map (``consensus_distatis_<measure>.{pdf,png}``)
     with per-model cohort spread ellipses and dashed hulls for clades present in
     all four cohort average-linkage trees.
  2. Four-panel appendix figure of per-cohort rank-monotonic 2D model maps & MSTs
     (``cohort_maps_4panel_<measure>.{pdf,png}``) with one shared legend.
  3. Four-panel appendix figure of per-cohort Shepard diagrams
     (``cohort_shepard_4panel_<measure>.{pdf,png}``) showing points, monotone fit,
     and Stress-1.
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
from matplotlib.ticker import MaxNLocator
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

from representation_analysis.biometrics.geometry.manifold import (
    ModelManifoldAnalyzer,
)
from representation_analysis.encoders import PAPER_ENCODERS

# Single canonical table mapping each model to (pretraining_task, domain_architecture).
# Editing an entry here updates every figure.
MODEL_TASK_AND_DOMAIN: dict[str, tuple[str, str]] = {
    "DINOv2": ("ssl", "o"),
    "DINOv2-B": ("ssl", "o"),
    "MAE-B": ("ssl", "o"),
    "USFM": ("ssl", "^"),
    "MOFO": ("ssl", "^"),
    "RAD-DINO": ("ssl", "D"),
    "CLIP-LAION-B": ("vlm", "o"),
    "BiomedCLIP": ("vlm", "D"),
    "FetalCLIP": ("vlm", "^"),
    "SAM": ("seg", "o"),
    "MedSAM": ("seg", "D"),
    "UltraSAM": ("seg", "^"),
    "Sup-ViT-B": ("sup", "o"),
    "ResNet50": ("sup", "s"),
    "ConvNeXt-B": ("sup", "s"),
    "SD-DIFT": ("diff", "P"),
}

TASK_COLORS: dict[str, str] = {
    "ssl": "#2563eb",
    "vlm": "#7c3aed",
    "seg": "#ea580c",
    "sup": "#dc2626",
    "diff": "#0d9488",
}

TASK_LEGEND_ITEMS: list[tuple[str, str]] = [
    ("ssl", "Self-supervised"),
    ("vlm", "Vision-language"),
    ("seg", "Promptable segmentation"),
    ("sup", "Supervised (ImageNet-1k)"),
    ("diff", "Generative diffusion"),
]

SHAPE_LEGEND_ITEMS: list[tuple[str, str]] = [
    ("o", "Vision transformer"),
    ("s", "Convolutional"),
    ("D", "Pretrained on biomedical images"),
    ("^", "Pretrained on ultrasound"),
    ("P", "Latent diffusion"),
]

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
    trustworthiness_k5: float
    continuity_k5: float
    n_rows: int | None
    n_patients: int | None
    cache: str | None
    frame_list_sha256: str | None


def apply_paper_style() -> None:
    """Configure Matplotlib rcParams for 6.6-inch Computer Modern paper figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "legend.title_fontsize": 7.4,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#334155",
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


apply_serif_publication_style = apply_paper_style


def build_unified_legend_handles() -> list[Line2D]:
    """Build two-column legend handles (one line per category, no model lists)."""
    handles: list[Line2D] = [
        Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Pretraining\ task\ (colour)}$")
    ]
    for key, label in TASK_LEGEND_ITEMS:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=TASK_COLORS[key],
                markeredgecolor="#0f172a",
                markeredgewidth=0.55,
                markersize=5.8,
                label=label,
            )
        )
    handles.append(
        Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Architecture\ &\ data\ (shape)}$")
    )
    for marker, label in SHAPE_LEGEND_ITEMS:
        handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                markerfacecolor="#94a3b8",
                markeredgecolor="#0f172a",
                markeredgewidth=0.55,
                markersize=5.8,
                label=label,
            )
        )
    return handles


def _add_compact_shared_legend(
    fig: plt.Figure,
    y_bottom: float = 0.02,
) -> None:
    """Place a compact 3-row two-block legend (task left, architecture/data right)."""
    task_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=TASK_COLORS[key],
            markeredgecolor="#0f172a",
            markeredgewidth=0.55,
            markersize=5.4,
            label=label,
        )
        for key, label in TASK_LEGEND_ITEMS
    ]
    shape_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor="#94a3b8",
            markeredgecolor="#0f172a",
            markeredgewidth=0.55,
            markersize=5.4,
            label=label,
        )
        for marker, label in SHAPE_LEGEND_ITEMS
    ]
    fig.legend(
        handles=task_handles,
        title="Pretraining task (colour)",
        title_fontsize=7.2,
        loc="lower right",
        bbox_to_anchor=(0.485, y_bottom),
        ncol=2,
        frameon=False,
        fontsize=7.0,
        labelspacing=0.22,
        columnspacing=0.85,
        handletextpad=0.32,
        borderpad=0.15,
    )
    fig.legend(
        handles=shape_handles,
        title="Architecture & data (shape)",
        title_fontsize=7.2,
        loc="lower left",
        bbox_to_anchor=(0.515, y_bottom),
        ncol=2,
        frameon=False,
        fontsize=7.0,
        labelspacing=0.22,
        columnspacing=0.85,
        handletextpad=0.32,
        borderpad=0.15,
    )


def load_pairwise_record(
    path: Path,
    measure: str,
    encoders: Sequence[str],
) -> dict[str, Any]:
    """Load any supported pairwise agreement JSON and normalize to ``pairs`` schema."""
    raw = json.loads(path.read_text())
    if "measures" in raw:
        m_block = raw["measures"]
        if measure not in m_block:
            raise KeyError(
                f"Measure {measure!r} not found in {path} (available: {list(m_block)})"
            )
        entry = m_block[measure]
        if "cells" in entry and all(
            isinstance(v, (int, float)) for v in entry["cells"].values()
        ):
            return {"pairs": {measure: {k: float(v) for k, v in entry["cells"].items()}}}
        mat = np.asarray(entry["matrix_16x16"], dtype=float)
        enc_list = list(entry.get("encoder_order", encoders))
        pairs: dict[str, float] = {}
        for i in range(len(enc_list)):
            for j in range(i + 1, len(enc_list)):
                pairs[f"{enc_list[i]}__{enc_list[j]}"] = float(mat[i, j])
        return {"pairs": {measure: pairs}}

    if "pairs" in raw:
        if measure not in raw["pairs"]:
            raise KeyError(
                f"Measure {measure!r} not found in {path} (available: {list(raw['pairs'])})"
            )
        norm_pairs: dict[str, float] = {}
        for k, v in raw["pairs"][measure].items():
            key = k.replace("__vs__", "__")
            norm_pairs[key] = float(v["mean"]) if isinstance(v, dict) else float(v)
        return {"pairs": {measure: norm_pairs}}

    if "similarity" in raw or "similarity_matrix" in raw:
        mat = np.asarray(raw.get("similarity", raw.get("similarity_matrix")), dtype=float)
        enc_list = list(raw.get("encoders", encoders))
        pairs = {}
        for i in range(len(enc_list)):
            for j in range(i + 1, len(enc_list)):
                pairs[f"{enc_list[i]}__{enc_list[j]}"] = float(mat[i, j])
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
    raw = json.loads(spec.path.read_text())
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
    realised = raw.get("realised", {})
    return CohortManifoldResult(
        spec=spec,
        coords_2d=coords,
        dissim_matrix=d_mat,
        stress_1=float(sd["monotonic_stress1"]),
        trustworthiness_k5=float(sd["k5"]["trustworthiness"]),
        continuity_k5=float(sd["k5"]["continuity"]),
        n_rows=raw.get("n_rows", realised.get("rows_loaded")),
        n_patients=raw.get("n_patients"),
        cache=realised.get("cache"),
        frame_list_sha256=realised.get("frame_list_sha256"),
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


def find_common_cohort_clades(
    cohort_results: Sequence[CohortManifoldResult],
    encoders: Sequence[str],
) -> list[list[str]]:
    """Return maximal non-trivial clades present in every cohort's average-linkage tree."""

    def _clades(node: Any) -> tuple[set[frozenset[str]], frozenset[str]]:
        if node.is_leaf():
            leaf = frozenset([encoders[node.id]])
            return {leaf}, leaf
        lc, ls = _clades(node.left)
        rc, rs = _clades(node.right)
        merged = ls | rs
        return lc | rc | {merged}, merged

    per_cohort: list[set[frozenset[str]]] = []
    for res in cohort_results:
        z_link = linkage(squareform(res.dissim_matrix, checks=False), method="average")
        all_c, _ = _clades(to_tree(z_link))
        per_cohort.append({c for c in all_c if 2 <= len(c) <= len(encoders) // 2})

    common = set.intersection(*per_cohort)
    maximal = [
        c for c in common if not any(c < other for other in common)
    ]
    return sorted((sorted(c) for c in maximal), key=lambda g: (-len(g), g[0]))


def align_to_reference(coords: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes alignment preserving all pairwise Euclidean distances."""
    c = coords - coords.mean(axis=0, keepdims=True)
    r = ref - ref.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(c.T @ r)
    rot = u @ vt
    aligned = c @ rot
    scale = float(np.sqrt(np.sum(r ** 2) / max(np.sum(aligned ** 2), 1e-12)))
    return aligned * scale + ref.mean(axis=0, keepdims=True)


def _orient_canonical(
    consensus: np.ndarray,
    partial: list[np.ndarray],
    encoders: Sequence[str],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Rotate consensus to its widest landscape orientation (ResNet50 left, MOFO upper-right)."""
    mean = consensus.mean(axis=0, keepdims=True)
    c0 = consensus - mean
    p0_list = [p - mean for p in partial]

    best_rot = np.eye(2)
    best_score = np.inf
    for theta in np.linspace(0.0, np.pi, 180, endpoint=False):
        r = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        cand = c0 @ r
        x_span = float(np.ptp(cand[:, 0]))
        y_span = float(np.ptp(cand[:, 1]))
        score = y_span / max(x_span, 1e-9)
        if score < best_score:
            best_score = score
            best_rot = r

    c = c0 @ best_rot
    p_list = [p @ best_rot for p in p0_list]

    if "ResNet50" in encoders and "MOFO" in encoders:
        r_idx = encoders.index("ResNet50")
        m_idx = encoders.index("MOFO")
        if c[r_idx, 0] > c[m_idx, 0]:
            c[:, 0] *= -1
            for p in p_list:
                p[:, 0] *= -1
        if c[m_idx, 1] < 0:
            c[:, 1] *= -1
            for p in p_list:
                p[:, 1] *= -1
    elif "MOFO" in encoders:
        m_idx = encoders.index("MOFO")
        if c[m_idx, 0] < 0:
            c[:, 0] *= -1
            for p in p_list:
                p[:, 0] *= -1
        if c[m_idx, 1] < 0:
            c[:, 1] *= -1
            for p in p_list:
                p[:, 1] *= -1
    return c, p_list


def _set_equal_bounds(
    ax: plt.Axes,
    coords: np.ndarray,
    pad_frac: float = 0.08,
) -> tuple[float, float]:
    """Set tight equal-aspect bounds around ``coords`` and return (x_span, y_span)."""
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    x_span = float(max(xmax - xmin, 1e-3))
    y_span = float(max(ymax - ymin, 1e-3))
    pad = pad_frac * max(x_span, y_span)
    ax.set_xlim(float(xmin) - pad, float(xmax) + pad)
    ax.set_ylim(float(ymin) - pad, float(ymax) + pad)
    ax.set_aspect("equal", adjustable="box")
    return x_span + 2.0 * pad, y_span + 2.0 * pad


def _segments_intersect(
    a0: tuple[float, float],
    a1: tuple[float, float],
    b0: tuple[float, float],
    b1: tuple[float, float],
) -> bool:
    """Return True if closed line segments a0-a1 and b0-b1 intersect."""
    def _ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = _ccw(b0, b1, a0)
    d2 = _ccw(b0, b1, a1)
    d3 = _ccw(a0, a1, b0)
    d4 = _ccw(a0, a1, b1)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def _segment_hits_box(
    p0: tuple[float, float],
    p1: tuple[float, float],
    box: tuple[float, float, float, float],
) -> bool:
    """Return True if segment p0-p1 intersects axis-aligned box (x0, y0, x1, y1)."""
    bx0, by0, bx1, by1 = box
    if (bx0 <= p0[0] <= bx1 and by0 <= p0[1] <= by1) or (bx0 <= p1[0] <= bx1 and by0 <= p1[1] <= by1):
        return True
    edges = (
        ((bx0, by0), (bx1, by0)),
        ((bx1, by0), (bx1, by1)),
        ((bx1, by1), (bx0, by1)),
        ((bx0, by1), (bx0, by0)),
    )
    return any(_segments_intersect(p0, p1, e0, e1) for e0, e1 in edges)


def _place_labels_repelled(
    ax: plt.Axes,
    coords: np.ndarray,
    encoders: Sequence[str],
    fontsize: float = 7.2,
    marker_size: float = 42.0,
    init_frac: float = 0.085,
    edge_pairs: Sequence[tuple[int, int]] = (),
) -> None:
    """Place labels at minimum distance first, then resolve one overlap at a time."""
    del init_frac
    fig = ax.get_figure()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_span = x1 - x0
    y_span = y1 - y0

    pos_fig = ax.get_position()
    ax_w_pt = fig.get_figwidth() * pos_fig.width * 72.0
    ax_h_pt = fig.get_figheight() * pos_fig.height * 72.0
    pt_per_dx = max(ax_w_pt / x_span, 1e-6)
    pt_per_dy = max(ax_h_pt / y_span, 1e-6)

    pts_pt = np.column_stack([(coords[:, 0] - x0) * pt_per_dx, (coords[:, 1] - y0) * pt_per_dy])
    w_pt = np.array([len(e) * 0.78 * fontsize + 6.0 for e in encoders])
    h_pt = 1.55 * fontsize + 4.5
    mr_pt = 0.50 * float(np.sqrt(marker_size)) + 2.0

    mst_segs_pt = [
        ((float(pts_pt[u, 0]), float(pts_pt[u, 1])), (float(pts_pt[v, 0]), float(pts_pt[v, 1])))
        for u, v in edge_pairs
    ]

    def _box_for(cx: float, cy: float, w: float, ha: str, va: str) -> tuple[float, float, float, float]:
        if ha == "left":
            bx0, bx1 = cx, cx + w
        elif ha == "right":
            bx0, bx1 = cx - w, cx
        else:
            bx0, bx1 = cx - 0.5 * w, cx + 0.5 * w
        if va == "bottom":
            by0, by1 = cy, cy + h_pt
        elif va == "top":
            by0, by1 = cy - h_pt, cy
        else:
            by0, by1 = cy - 0.5 * h_pt, cy + 0.5 * h_pt
        return (bx0, by0, bx1, by1)

    def _rect_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ox * oy

    radii_pt = (7.5, 10.0, 13.0, 16.5, 20.5, 25.0, 30.0, 36.0)
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)

    # Step 1: Build distance-sorted, marker-clear candidates for every model
    candidates: list[list[tuple[float, float, float, float, float, str, str, tuple[float, float, float, float]]]] = []
    for idx in range(len(encoders)):
        mx, my = float(pts_pt[idx, 0]), float(pts_pt[idx, 1])
        w = float(w_pt[idx])
        valid: list[tuple[float, float, float, float, float, str, str, tuple[float, float, float, float]]] = []
        for r in radii_pt:
            for ang in angles:
                ca, sa = float(np.cos(ang)), float(np.sin(ang))
                cx = mx + r * ca
                cy = my + r * sa
                if ca > 0.2:
                    ha = "left"
                elif ca < -0.2:
                    ha = "right"
                else:
                    ha = "left" if cx < 0.5 * w + 3.0 else ("right" if cx > ax_w_pt - 0.5 * w - 3.0 else "center")
                if sa > 0.45:
                    va = "bottom"
                elif sa < -0.45:
                    va = "top"
                else:
                    va = "center"

                box = _box_for(cx, cy, w, ha, va)
                if box[0] < 2.0 or box[2] > ax_w_pt - 2.0 or box[1] < 2.0 or box[3] > ax_h_pt - 2.0:
                    continue

                marker_ov = 0.0
                for j in range(len(pts_pt)):
                    mbox = (
                        pts_pt[j, 0] - mr_pt,
                        pts_pt[j, 1] - mr_pt,
                        pts_pt[j, 0] + mr_pt,
                        pts_pt[j, 1] + mr_pt,
                    )
                    marker_ov += _rect_overlap(box, mbox)
                if marker_ov > 0.0:
                    continue

                # Hard static overlap: leader line passing through another marker
                hard_static_ov = 0.0
                seg = np.array([cx - mx, cy - my])
                seg_len2 = float(np.dot(seg, seg))
                if seg_len2 > 1e-6:
                    for j in range(len(pts_pt)):
                        if j == idx:
                            continue
                        t = float(np.clip(np.dot(pts_pt[j] - pts_pt[idx], seg) / seg_len2, 0.0, 1.0))
                        proj = pts_pt[idx] + t * seg
                        d_line = float(np.linalg.norm(pts_pt[j] - proj))
                        if d_line < mr_pt:
                            hard_static_ov += 50.0 * (mr_pt - d_line)

                # Wrong-marker proximity: penalize placing a label closer to another marker than its own
                for j in range(len(pts_pt)):
                    if j == idx:
                        continue
                    dx_b = max(0.0, max(box[0] - float(pts_pt[j, 0]), float(pts_pt[j, 0]) - box[2]))
                    dy_b = max(0.0, max(box[1] - float(pts_pt[j, 1]), float(pts_pt[j, 1]) - box[3]))
                    d_box_j = float(np.hypot(dx_b, dy_b))
                    thresh = min(r, 14.0)
                    if d_box_j < thresh:
                        hard_static_ov += 200.0 * (thresh - d_box_j)

                # Soft static overlap: label box or leader line touching an MST edge
                soft_static_ov = 0.0
                for e0, e1 in mst_segs_pt:
                    if _segment_hits_box(e0, e1, box):
                        soft_static_ov += 15.0
                    if _segments_intersect((mx, my), (cx, cy), e0, e1):
                        soft_static_ov += 10.0

                # Static crowding: proximity of label box center to other markers
                bx_mid = 0.5 * (box[0] + box[2])
                by_mid = 0.5 * (box[1] + box[3])
                static_crowd = 0.0
                for j in range(len(pts_pt)):
                    if j == idx:
                        continue
                    d_mj = float(np.hypot(bx_mid - pts_pt[j, 0], by_mid - pts_pt[j, 1]))
                    if d_mj < 30.0:
                        static_crowd += ((30.0 - d_mj) / 30.0) ** 2

                valid.append((r, hard_static_ov, soft_static_ov, cx, cy, ha, va, box, static_crowd))

        valid.sort(key=lambda item: (item[0], item[1] > 0.0, item[2], item[8], item[1]))
        if not valid:
            fb_cx = float(np.clip(mx + 9.0, 2.0, ax_w_pt - w - 2.0))
            fb_cy = float(np.clip(my, 2.0 + 0.5 * h_pt, ax_h_pt - 2.0 - 0.5 * h_pt))
            valid.append((9.0, 0.0, 0.0, fb_cx, fb_cy, "left", "center", _box_for(fb_cx, fb_cy, w, "left", "center"), 0.0))
        candidates.append(valid)

    # Initialize every label at its minimum-distance candidate
    cand_idx = [0] * len(encoders)

    def _pair_overlap(i: int, ci: int, j: int, cj: int) -> float:
        _, _, _, cxi, cyi, _, _, box_i, _ = candidates[i][ci]
        _, _, _, cxj, cyj, _, _, box_j, _ = candidates[j][cj]
        ov = 1000.0 * _rect_overlap(box_i, box_j)
        seg_i = ((float(pts_pt[i, 0]), float(pts_pt[i, 1])), (cxi, cyi))
        seg_j = ((float(pts_pt[j, 0]), float(pts_pt[j, 1])), (cxj, cyj))
        if _segment_hits_box(seg_i[0], seg_i[1], box_j):
            ov += 800.0
        if _segment_hits_box(seg_j[0], seg_j[1], box_i):
            ov += 800.0
        if _segments_intersect(seg_i[0], seg_i[1], seg_j[0], seg_j[1]):
            ov += 500.0
        return ov

    def _hard_overlap_for(i: int, ci: int) -> float:
        hard_ov = candidates[i][ci][1]
        dyn_ov = sum(_pair_overlap(i, ci, j, cand_idx[j]) for j in range(len(encoders)) if j != i)
        return hard_ov + dyn_ov

    def _crowd_for(i: int, ci: int) -> float:
        box_i = candidates[i][ci][7]
        crowd = candidates[i][ci][8]
        for j in range(len(encoders)):
            if j == i:
                continue
            box_j = candidates[j][cand_idx[j]][7]
            dx = max(0.0, max(box_i[0] - box_j[2], box_j[0] - box_i[2]))
            dy = max(0.0, max(box_i[1] - box_j[3], box_j[1] - box_i[3]))
            gap = float(np.hypot(dx, dy))
            if gap < 14.0:
                crowd += ((14.0 - gap) / 14.0) ** 2
        return crowd

    # Step 2: Resolve all hard overlaps (label/leader/marker) first, then soft MST grazes
    for _ in range(400):
        hard_items: list[tuple[float, tuple[int, ...]]] = []
        for i in range(len(encoders)):
            h_ov = candidates[i][cand_idx[i]][1]
            if h_ov > 0.0:
                hard_items.append((h_ov, (i,)))
            for j in range(i + 1, len(encoders)):
                p_ov = _pair_overlap(i, cand_idx[i], j, cand_idx[j])
                if p_ov > 0.0:
                    hard_items.append((p_ov, (i, j)))

        if hard_items:
            hard_items.sort(key=lambda x: x[0], reverse=True)
            moved = False
            for _, pair_or_single in hard_items:
                best_move: tuple[int, int, float, float, float] | None = None
                for u in pair_or_single:
                    cur_hard = _hard_overlap_for(u, cand_idx[u])
                    for k in range(len(candidates[u])):
                        if k == cand_idx[u]:
                            continue
                        new_hard = _hard_overlap_for(u, k)
                        if new_hard >= cur_hard - 1e-6:
                            continue
                        r_k = candidates[u][k][0]
                        soft_k = candidates[u][k][2]
                        crowd_k = _crowd_for(u, k)
                        key = (round(new_hard, 4), round(r_k + 2.5 * crowd_k, 3), soft_k)
                        if best_move is None or key < (best_move[2], best_move[3], best_move[4]):
                            best_move = (u, k, key[0], key[1], key[2])
                            if new_hard == 0.0 and soft_k == 0.0 and crowd_k < 0.15:
                                break
                if best_move is not None:
                    cand_idx[best_move[0]] = best_move[1]
                    moved = True
                    break

                # Joint 2-label move if single-label moves hit a deadlock on a colliding pair
                if len(pair_or_single) == 2:
                    u, v = pair_or_single
                    cur_joint = _hard_overlap_for(u, cand_idx[u]) + _hard_overlap_for(v, cand_idx[v]) - _pair_overlap(u, cand_idx[u], v, cand_idx[v])
                    best_pair: tuple[int, int, float, float] | None = None
                    other_u = [j for j in range(len(encoders)) if j not in (u, v)]
                    idxs_u = list(range(0, min(72, len(candidates[u])), 2))
                    idxs_v = list(range(0, min(72, len(candidates[v])), 2))
                    for ku in idxs_u:
                        hu = candidates[u][ku][1] + sum(_pair_overlap(u, ku, j, cand_idx[j]) for j in other_u)
                        if hu >= cur_joint:
                            continue
                        for kv in idxs_v:
                            hv = candidates[v][kv][1] + sum(_pair_overlap(v, kv, j, cand_idx[j]) for j in other_u)
                            puv = _pair_overlap(u, ku, v, kv)
                            tot_h = hu + hv + puv
                            if tot_h >= cur_joint - 1e-6:
                                continue
                            tot_r = candidates[u][ku][0] + candidates[v][kv][0]
                            key_p = (round(tot_h, 4), tot_r)
                            if best_pair is None or key_p < (best_pair[2], best_pair[3]):
                                best_pair = (ku, kv, key_p[0], key_p[1])
                                if tot_h == 0.0:
                                    break
                        if best_pair is not None and best_pair[2] == 0.0:
                            break
                    if best_pair is not None:
                        cand_idx[u] = best_pair[0]
                        cand_idx[v] = best_pair[1]
                        moved = True
                        break
            if not moved:
                break
            continue

        # All hard overlaps resolved; now gently fix MST grazes only at similar distance
        soft_moved = False
        for i in sorted(range(len(encoders)), key=lambda idx: candidates[idx][cand_idx[idx]][2], reverse=True):
            cur_r = candidates[i][cand_idx[i]][0]
            cur_soft = candidates[i][cand_idx[i]][2]
            if cur_soft <= 0.0:
                break
            for k in range(len(candidates[i])):
                r_k = candidates[i][k][0]
                soft_k = candidates[i][k][2]
                if r_k > cur_r + 3.5 or soft_k >= cur_soft:
                    continue
                if _hard_overlap_for(i, k) == 0.0:
                    cand_idx[i] = k
                    soft_moved = True
                    break
            if soft_moved:
                break
        if not soft_moved:
            break

    # Step 3: Minimum-distance tightening pass (pull closer whenever zero hard overlap)
    for _ in range(4):
        pulled = False
        for i in sorted(range(len(encoders)), key=lambda idx: candidates[idx][cand_idx[idx]][0], reverse=True):
            cur_r = candidates[i][cand_idx[i]][0]
            cur_soft = candidates[i][cand_idx[i]][2]
            for k in range(len(candidates[i])):
                r_k = candidates[i][k][0]
                if r_k >= cur_r:
                    break
                if _hard_overlap_for(i, k) == 0.0:
                    soft_k = candidates[i][k][2]
                    if soft_k <= cur_soft or (cur_r - r_k >= 6.0 and soft_k <= 15.0):
                        cand_idx[i] = k
                        pulled = True
                        break
        # Rescue any label still pushed far away (>= 16.5 pt) by nudging one blocking neighbor
        for i in sorted(range(len(encoders)), key=lambda idx: candidates[idx][cand_idx[idx]][0], reverse=True):
            cur_r = candidates[i][cand_idx[i]][0]
            if cur_r < 16.5:
                break
            rescued = False
            for k in range(len(candidates[i])):
                r_k = candidates[i][k][0]
                if r_k > 13.0 or r_k >= cur_r:
                    break
                if candidates[i][k][1] > 0.0:
                    continue
                blocking = [j for j in range(len(encoders)) if j != i and _pair_overlap(i, k, j, cand_idx[j]) > 0.0]
                if len(blocking) != 1:
                    continue
                j = blocking[0]
                cur_rj = candidates[j][cand_idx[j]][0]
                for kj in range(len(candidates[j])):
                    r_kj = candidates[j][kj][0]
                    if r_kj > cur_rj + 6.0 or r_k + r_kj >= cur_r + cur_rj - 2.0:
                        continue
                    if candidates[j][kj][1] > 0.0 or _pair_overlap(i, k, j, kj) > 0.0:
                        continue
                    if any(_pair_overlap(j, kj, m, cand_idx[m]) > 0.0 for m in range(len(encoders)) if m not in (i, j)):
                        continue
                    cand_idx[i] = k
                    cand_idx[j] = kj
                    pulled = True
                    rescued = True
                    break
                if rescued:
                    break
        if not pulled:
            break

    # Step 4: De-crowding pass — move out of overcrowded pockets when a less crowded spot exists at similar distance
    for _ in range(3):
        decrowded = False
        for i in sorted(range(len(encoders)), key=lambda idx: _crowd_for(idx, cand_idx[idx]), reverse=True):
            cur_k = cand_idx[i]
            cur_r = candidates[i][cur_k][0]
            cur_soft = candidates[i][cur_k][2]
            cur_score = cur_r + 5.0 * _crowd_for(i, cur_k) + 0.1 * cur_soft
            best_k = cur_k
            best_score = cur_score
            for k in range(len(candidates[i])):
                r_k = candidates[i][k][0]
                if r_k > cur_r + 3.5:
                    break
                soft_k = candidates[i][k][2]
                if soft_k > max(cur_soft, 15.0):
                    continue
                if _hard_overlap_for(i, k) > 0.0:
                    continue
                score = r_k + 5.0 * _crowd_for(i, k) + 0.1 * soft_k
                if score < best_score - 0.15:
                    best_score = score
                    best_k = k
            if best_k != cur_k:
                cand_idx[i] = best_k
                decrowded = True
        if not decrowded:
            break

    for i, enc in enumerate(encoders):
        _, _, _, cx, cy, ha, va, _, _ = candidates[i][cand_idx[i]]
        tx = x0 + cx / pt_per_dx
        ty = y0 + cy / pt_per_dy
        ax.annotate(
            enc,
            xy=(coords[i, 0], coords[i, 1]),
            xytext=(tx, ty),
            fontsize=fontsize,
            color="#0f172a",
            ha=ha,
            va=va,
            bbox={"boxstyle": "round,pad=0.05", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.55, "shrinkA": 0, "shrinkB": 2.5},
            zorder=8,
        )


def _draw_clade_convex_hulls(
    ax: plt.Axes,
    coords: np.ndarray,
    encoders: Sequence[str],
    clades: Sequence[Sequence[str]],
    pad_frac: float = 0.042,
) -> None:
    span = float(max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]), 1.0))
    pad = pad_frac * span
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ring = np.column_stack([np.cos(angles) * pad, np.sin(angles) * pad])
    for group in clades:
        idxs = [encoders.index(e) for e in group if e in encoders]
        if len(idxs) < 2:
            continue
        pts = coords[idxs]
        buffered = (pts[:, None, :] + ring[None, :, :]).reshape(-1, 2)
        hull = ConvexHull(buffered)
        ax.add_patch(
            Polygon(
                buffered[hull.vertices],
                closed=True,
                facecolor="#e2e8f0",
                edgecolor="#64748b",
                linestyle="--",
                linewidth=0.75,
                alpha=0.32,
                zorder=1,
            )
        )


def _draw_model_points(
    ax: plt.Axes,
    coords: np.ndarray,
    encoders: Sequence[str],
    model_meta: dict[str, tuple[str, str]],
    size: float = 42.0,
) -> None:
    for i, enc in enumerate(encoders):
        task, marker = model_meta.get(enc, ("ssl", "o"))
        ax.scatter(
            coords[i, 0],
            coords[i, 1],
            c=TASK_COLORS.get(task, "#64748b"),
            marker=marker,
            s=size,
            edgecolors="#0f172a",
            linewidths=0.6,
            zorder=5,
        )


def _style_plain_map_frame(
    ax: plt.Axes,
    xlabel: str = "",
    ylabel: str = "",
    nbins: int = 5,
) -> None:
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=7.0,
        length=2.5,
        width=0.55,
        color="#334155",
        labelcolor="#334155",
        pad=2.0,
    )
    ax.grid(False)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7.5, labelpad=3.0, color="#0f172a")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7.5, labelpad=3.0, color="#0f172a")
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#334155")


def _save_figure_pdf_and_png(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: Sequence[str] = ("png", "pdf"),
    png_dpi: int = 600,
) -> list[Path]:
    """Save vector PDF first, then render PNG from the PDF for crisp typography."""
    fmt_set = [f.lower() for f in formats]
    pdf_path = out_dir / f"{stem}.pdf"
    need_pdf = "pdf" in fmt_set or "png" in fmt_set
    if need_pdf:
        fig.savefig(pdf_path, facecolor="white")

    saved: list[Path] = []
    for ext in fmt_set:
        out_path = out_dir / f"{stem}.{ext}"
        if ext == "pdf":
            saved.append(out_path)
        elif ext == "png":
            try:
                import pymupdf  # type: ignore[import-not-found]

                with pymupdf.open(pdf_path) as doc:
                    pix = doc[0].get_pixmap(dpi=png_dpi, alpha=False)
                    pix.save(out_path)
            except ImportError:
                fig.savefig(out_path, dpi=png_dpi, facecolor="white")
            saved.append(out_path)
        else:
            fig.savefig(out_path, dpi=png_dpi, facecolor="white")
            saved.append(out_path)

    if "pdf" not in fmt_set and pdf_path.exists():
        pdf_path.unlink()
    plt.close(fig)
    return saved


def plot_consensus_manifold(
    consensus: np.ndarray,
    partial: list[np.ndarray],
    alpha: np.ndarray,
    cohorts: Sequence[CohortSpec],
    encoders: Sequence[str],
    common_clades: Sequence[Sequence[str]],
    out_dir: Path,
    measure_slug: str,
    formats: Sequence[str] = ("png", "pdf"),
    model_meta: dict[str, tuple[str, str]] = MODEL_TASK_AND_DOMAIN,
) -> list[Path]:
    """Plot 6.6-in stand-alone DISTATIS consensus map with compact legend outside below."""
    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    _draw_clade_convex_hulls(ax, consensus, encoders, common_clades)

    for i, enc in enumerate(encoders):
        task, _ = model_meta.get(enc, ("ssl", "o"))
        color = TASK_COLORS.get(task, "#64748b")
        pts = np.array([p[i] for p in partial])
        ax.scatter(pts[:, 0], pts[:, 1], color=color, s=8, alpha=0.45, edgecolors="none", zorder=3)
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
                    linewidth=0.5,
                    zorder=2,
                )
            )

    all_pts = np.vstack([consensus, *partial]) if partial else consensus
    x_span, y_span = _set_equal_bounds(ax, all_pts, pad_frac=0.07)
    fig_w = 6.6
    left_frac, right_frac = 0.095, 0.985
    ax_w = fig_w * (right_frac - left_frac)
    ax_h = ax_w * (y_span / max(x_span, 1e-6))
    legend_h = 1.32
    top_margin = 0.08
    fig_h = ax_h + legend_h + top_margin
    fig.set_size_inches(fig_w, fig_h)
    fig.subplots_adjust(
        left=left_frac,
        right=right_frac,
        top=1.0 - top_margin / fig_h,
        bottom=legend_h / fig_h,
    )

    _draw_model_points(ax, consensus, encoders, model_meta, size=44.0)
    _place_labels_repelled(ax, consensus, encoders, fontsize=7.2, marker_size=44.0)
    _style_plain_map_frame(
        ax,
        xlabel="DISTATIS Dimension 1",
        ylabel="DISTATIS Dimension 2",
        nbins=5,
    )

    weights_str = ", ".join(f"{c.title} {w:.2f}" for c, w in zip(cohorts, alpha))
    _add_compact_shared_legend(fig, y_bottom=0.22 / fig_h)
    fig.text(
        0.5,
        0.04 / fig_h,
        f"DISTATIS weights: {weights_str}",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color="#334155",
    )
    return _save_figure_pdf_and_png(
        fig, out_dir, f"consensus_distatis_{measure_slug}", formats=formats
    )


def plot_cohort_maps_4panel(
    cohort_results: Sequence[CohortManifoldResult],
    encoders: Sequence[str],
    out_dir: Path,
    measure_slug: str,
    formats: Sequence[str] = ("png", "pdf"),
    model_meta: dict[str, tuple[str, str]] = MODEL_TASK_AND_DOMAIN,
    common_clades: Sequence[Sequence[str]] = (),
) -> list[Path]:
    """Plot 4-panel (a-d) appendix figure of per-cohort maps & MSTs with shared legend."""
    all_pts = np.vstack([r.coords_2d for r in cohort_results])
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    raw_x = float(max(xmax - xmin, 1e-3))
    raw_y = float(max(ymax - ymin, 1e-3))
    pad = 0.09 * max(raw_x, raw_y)
    left_pad = 0.22 * max(raw_x, raw_y)
    xlim = (float(xmin) - left_pad, float(xmax) + pad)
    ylim = (float(ymin) - pad, float(ymax) + pad)
    x_span = xlim[1] - xlim[0]
    y_span = ylim[1] - ylim[0]

    fig_w = 6.6
    left_frac, right_frac = 0.09, 0.985
    wspace = 0.14
    panel_w = fig_w * (right_frac - left_frac) / (2.0 + wspace)
    panel_h = panel_w * (y_span / max(x_span, 1e-6))
    legend_h = 1.44
    top_margin = 0.28
    mid_gap = 0.70
    fig_h = 2.0 * panel_h + mid_gap + legend_h + top_margin

    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h))
    fig.subplots_adjust(
        left=left_frac,
        right=right_frac,
        top=1.0 - top_margin / fig_h,
        bottom=legend_h / fig_h,
        wspace=wspace,
        hspace=mid_gap / max(panel_h, 1e-6),
    )
    panel_letters = ["(a)", "(b)", "(c)", "(d)"]

    for idx, (ax, res, letter) in enumerate(zip(axes.flat, cohort_results, panel_letters)):
        coords = res.coords_2d
        if common_clades:
            _draw_clade_convex_hulls(ax, coords, encoders, common_clades)
        d2_mat = squareform(pdist(coords, metric="euclidean"))
        mst = minimum_spanning_tree(d2_mat).toarray()
        rows_e, cols_e = np.where(mst > 0)
        for r, c in zip(rows_e, cols_e):
            ax.plot(
                [coords[r, 0], coords[c, 0]],
                [coords[r, 1], coords[c, 1]],
                color="#64748b",
                linewidth=0.85,
                alpha=0.78,
                zorder=2,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        _draw_model_points(ax, coords, encoders, model_meta, size=26.0)
        _place_labels_repelled(
            ax,
            coords,
            encoders,
            fontsize=7.0,
            marker_size=26.0,
            edge_pairs=list(zip(rows_e.tolist(), cols_e.tolist())),
        )
        is_left = idx % 2 == 0
        is_bottom = idx >= 2
        _style_plain_map_frame(
            ax,
            xlabel="MDS Dimension 1" if is_bottom else "",
            ylabel="MDS Dimension 2" if is_left else "",
            nbins=4,
        )

        ax.text(
            0.0,
            1.025,
            f"{letter} {res.spec.title}",
            transform=ax.transAxes,
            fontsize=7.6,
            ha="left",
            va="bottom",
            color="#0f172a",
        )
        ax.text(
            0.5,
            -0.235 if is_bottom else -0.135,
            f"Stress-1 = {res.stress_1:.3f},  k=5 Trust. = {res.trustworthiness_k5:.2f},  Cont. = {res.continuity_k5:.2f}",
            transform=ax.transAxes,
            fontsize=7.0,
            ha="center",
            va="top",
            color="#334155",
        )

    _add_compact_shared_legend(fig, y_bottom=0.04 / fig_h)

    return _save_figure_pdf_and_png(
        fig, out_dir, f"cohort_maps_4panel_{measure_slug}", formats=formats
    )


def plot_cohort_shepard_4panel(
    cohort_results: Sequence[CohortManifoldResult],
    encoders: Sequence[str],
    out_dir: Path,
    measure_slug: str,
    formats: Sequence[str] = ("png", "pdf"),
) -> list[Path]:
    """Plot 4-panel (a-d) appendix figure of Shepard diagrams (points + monotone fit)."""
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.9))
    panel_letters = ["(a)", "(b)", "(c)", "(d)"]
    triu = np.triu_indices(len(encoders), k=1)

    for idx, (ax, res, letter) in enumerate(zip(axes.flat, cohort_results, panel_letters)):
        d_obs = res.dissim_matrix[triu]
        d_emb = squareform(pdist(res.coords_2d, metric="euclidean"))[triu]
        d_hat = IsotonicRegression(increasing=True).fit(d_obs, d_emb).predict(d_obs)
        order = np.argsort(d_obs)

        ax.scatter(
            d_obs,
            d_emb,
            c="#5b8def",
            alpha=0.75,
            s=14,
            edgecolors="#1e293b",
            linewidths=0.3,
            label=f"Model pairs (N={len(d_obs)})" if idx == 0 else None,
            zorder=3,
        )
        ax.plot(
            d_obs[order],
            d_hat[order],
            color="#dc2626",
            linewidth=1.35,
            label="Monotone fit" if idx == 0 else None,
            zorder=4,
        )
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("#334155")

        ax.text(
            0.0,
            1.03,
            f"{letter} {res.spec.title}",
            transform=ax.transAxes,
            fontsize=7.6,
            ha="left",
            va="bottom",
            color="#0f172a",
        )
        ax.text(
            0.96,
            0.06,
            f"Stress-1 = {res.stress_1:.3f}",
            transform=ax.transAxes,
            fontsize=7.2,
            ha="right",
            va="bottom",
            color="#0f172a",
        )
        if idx >= 2:
            ax.set_xlabel(r"Observed dissimilarity $D_{ij}$", fontsize=7.6)
        if idx % 2 == 0:
            ax.set_ylabel(r"2D distance $d_{ij}$", fontsize=7.6)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
        handletextpad=0.45,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        top=0.94,
        bottom=0.16,
        wspace=0.18,
        hspace=0.28,
    )

    return _save_figure_pdf_and_png(
        fig, out_dir, f"cohort_shepard_4panel_{measure_slug}", formats=formats
    )


def generate_manifold_suite(
    cohorts: Sequence[CohortSpec],
    out_dir: Path,
    *,
    measure: str = "procrustes",
    encoders: Sequence[str] = PAPER_ENCODERS,
    formats: Sequence[str] = ("png", "pdf"),
    seed: int = 0,
) -> dict[str, Any]:
    """Generate main-text consensus map and 4-panel appendix map/Shepard figures."""
    apply_paper_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_list = list(encoders)

    cohort_results = [
        analyze_cohort_manifold(spec, measure=measure, encoders=enc_list, seed=seed)
        for spec in cohorts
    ]
    consensus, partial, alpha = compute_distatis([r.dissim_matrix for r in cohort_results])
    consensus, partial = _orient_canonical(consensus, partial, enc_list)
    common_clades = find_common_cohort_clades(cohort_results, enc_list)

    for res in cohort_results:
        res.coords_2d = align_to_reference(res.coords_2d, consensus)

    outputs: list[Path] = []
    outputs.extend(
        plot_consensus_manifold(
            consensus,
            partial,
            alpha,
            cohorts,
            enc_list,
            common_clades,
            out_dir,
            measure,
            formats=formats,
        )
    )
    outputs.extend(
        plot_cohort_maps_4panel(
            cohort_results,
            enc_list,
            out_dir,
            measure,
            formats=formats,
            common_clades=common_clades,
        )
    )
    outputs.extend(
        plot_cohort_shepard_4panel(
            cohort_results,
            enc_list,
            out_dir,
            measure,
            formats=formats,
        )
    )

    summary = {
        "measure": measure,
        "models": enc_list,
        "distatis_weights": {c.slug: float(w) for c, w in zip(cohorts, alpha)},
        "common_cohort_clades": common_clades,
        "cohorts": [
            {
                "slug": r.spec.slug,
                "title": r.spec.title,
                "input": str(r.spec.path),
                "embedding_folder": r.cache,
                "n_images": r.n_rows,
                "n_patients": r.n_patients,
                "frame_list_sha256": r.frame_list_sha256,
                "stress_1": r.stress_1,
                "trustworthiness_k5": r.trustworthiness_k5,
                "continuity_k5": r.continuity_k5,
            }
            for r in cohort_results
        ],
        "files": [str(p) for p in outputs],
    }
    (out_dir / f"manifold_suite_{measure}_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    return summary
