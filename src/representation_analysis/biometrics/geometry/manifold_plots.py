#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Publication-ready, input-agnostic plotting for cross-cohort model manifolds."""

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
from representation_analysis.encoders.declarations.catalog import BY_NAME

# Pretraining objectives (colour) and pretraining data (shape).
OBJECTIVE_ORDER: tuple[str, ...] = (
    "supervised-classification",
    "masked-image",
    "self-distillation",
    "language-image",
    "segmentation",
    "denoising",
    "multi-task-supervised",
)

OBJECTIVE_LABELS: dict[str, str] = {
    "supervised-classification": "supervised classification",
    "masked-image": "masked image modelling",
    "self-distillation": "self-distillation",
    "language-image": "language-image",
    "segmentation": "segmentation",
    "denoising": "denoising",
    "multi-task-supervised": "multi-task supervised",
}

TASK_COLORS: dict[str, str] = {
    "supervised-classification": "#dc2626",
    "masked-image": "#16a34a",
    "self-distillation": "#2563eb",
    "language-image": "#7c3aed",
    "segmentation": "#ea580c",
    "denoising": "#0d9488",
    "multi-task-supervised": "#db2777",
}

DOMAIN_ORDER: tuple[str, ...] = (
    "natural",
    "biomedical",
    "ultrasound",
    "fetal-ultrasound",
)

DOMAIN_MARKERS: dict[str, str] = {
    "natural": "o",
    "biomedical": "D",
    "ultrasound": "^",
    "fetal-ultrasound": "s",
}

DOMAIN_LABELS: dict[str, str] = {
    "natural": "natural",
    "biomedical": "biomedical",
    "ultrasound": "ultrasound",
    "fetal-ultrasound": "fetal ultrasound",
}

TASK_LEGEND_ITEMS: list[tuple[str, str]] = [
    (key, OBJECTIVE_LABELS[key]) for key in OBJECTIVE_ORDER
]

SHAPE_LEGEND_ITEMS: list[tuple[str, str]] = [
    (DOMAIN_MARKERS[key], DOMAIN_LABELS[key]) for key in DOMAIN_ORDER
]


def build_model_meta_from_registry(
    models: Sequence[str] = PAPER_ENCODERS,
) -> dict[str, tuple[str, str]]:
    """Read (objective, domain_marker) for each model from encoders/declarations/catalog.py."""
    meta: dict[str, tuple[str, str]] = {}
    for name in models:
        enc = BY_NAME[name]
        if enc.objective not in TASK_COLORS:
            raise KeyError(f"Unknown objective {enc.objective!r} for model {name!r}")
        if enc.domain not in DOMAIN_MARKERS:
            raise KeyError(f"Unknown domain {enc.domain!r} for model {name!r}")
        meta[name] = (enc.objective, DOMAIN_MARKERS[enc.domain])
    return meta


MODEL_TASK_AND_DOMAIN: dict[str, tuple[str, str]] = build_model_meta_from_registry()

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
        Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Pretraining\ objective\ (colour)}$")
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
                markersize=5.6,
                label=label,
            )
        )
    handles.append(
        Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Pretraining\ data\ (shape)}$")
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
                markersize=5.6,
                label=label,
            )
        )
    return handles


def _add_compact_shared_legend(
    fig: plt.Figure,
    y_bottom: float = 0.02,
) -> None:
    """Place a compact two-block legend (objective left, pretraining data right)."""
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
        title="Pretraining objective (colour)",
        title_fontsize=7.2,
        loc="lower right",
        bbox_to_anchor=(0.56, y_bottom),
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
        title="Pretraining data (shape)",
        title_fontsize=7.2,
        loc="lower left",
        bbox_to_anchor=(0.59, y_bottom),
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


# Manual static label offsets in points: (dx_pt, dy_pt) from each marker center.
# Positive dx = right, negative dx = left, positive dy = up, negative dy = down.
# Alignment (ha, va) is inferred from the sign of (dx_pt, dy_pt), or you can
# override it with a 4-tuple (dx_pt, dy_pt, ha, va).
STATIC_LABEL_OFFSETS: dict[str, dict[str, tuple[float, float] | tuple[float, float, str, str]]] = {
    "consensus": {
        "ResNet50": (8.0, 0.0),
        "ConvNeXt-B": (8.0, 4.0),
        "DINOv2": (-8.0, -3.0),
        "DINOv2-B": (10.0, -3.0),
        "Sup-ViT-B": (0.0, -9.0),
        "CLIP-LAION-B": (0.0, -9.0),
        "FetalCLIP": (0.0, 8.0),
        "RAD-DINO": (0.0, -9.0),
        "BiomedCLIP": (8.0, 0.0),
        "MOFO": (8.0, 0.0),
        "SD-DIFT": (-8.0, 0.0),
        "MAE-B": (8.0, 0.0),
        "USFM": (8.0, 0.0),
        "SAM": (8.0, 0.0),
        "MedSAM": (8.0, 0.0),
        "UltraSAM": (8.0, 0.0),
    },
    "fp": {
        "ResNet50": (8.0, 0.0),
        "ConvNeXt-B": (8.0, 5.0),
        "DINOv2": (-20.5, 4.0),
        "DINOv2-B": (8.0, -2.0),
        "Sup-ViT-B": (-2.0, 6.0),
        "SD-DIFT": (-8.0, -4.0),
        "MAE-B": (1.0, 6.0),
        "USFM": (8.0, 0.0),
        "SAM": (-8.0, 0.0),
        "MedSAM": (-8.0, -2.0),
        "UltraSAM": (8.0, 0.0),
        "CLIP-LAION-B": (1.0, 4.0),
        "FetalCLIP": (8.0, -4.0),
        "BiomedCLIP": (8.0, 4.0),
        "RAD-DINO": (8.0, -2.0),
        "MOFO": (8.0, 0.0),
    },
    "ucl": {
        "ResNet50": (-8.0, 2.0),
        "DINOv2": (-8.0, 10.0),
        "DINOv2-B": (-2.0, 14.0),
        "ConvNeXt-B": (3.0, -2.0),
        "Sup-ViT-B": (-8.0, -3.0),
        "MAE-B": (12.0, -3.0),
        "SD-DIFT": (-8.0, -6.0),
        "USFM": (8.0, 0.0),
        "SAM": (-8.0, 0.0),
        "MedSAM": (3.0, 4.0),
        "UltraSAM": (0.0, 8.0),
        "CLIP-LAION-B": (-1.0, 8.0),
        "BiomedCLIP": (8.0, 0.0),
        "FetalCLIP": (16.0, 0.0),
        "RAD-DINO": (8.0, -4.0),
        "MOFO": (0.0, -8.0),
    },
    "hc18": {
        "ResNet50": (8.0, 0.0),
        "ConvNeXt-B": (-8.0, 8.0),
        "DINOv2": (-8.0, 4.0),
        "DINOv2-B": (-8.0, -6.0),
        "Sup-ViT-B": (0.0, -8.0),
        "SD-DIFT": (0.0, 13.0),
        "MAE-B": (-4.0, -10.0),
        "USFM": (8.0, 0.0),
        "SAM": (8.0, -4.0),
        "MedSAM": (-5.0, 8.0),
        "UltraSAM": (8.0, 0.0),
        "CLIP-LAION-B": (0.0, 8.0),
        "RAD-DINO": (8.0, 0.0),
        "BiomedCLIP": (8.0, 4.0),
        "FetalCLIP": (8.0, -4.0),
        "MOFO": (0.0, -8.0),
    },
    "afr": {
        "ResNet50": (-8.0, 4.0),
        "DINOv2": (-4.0, -12.0),
        "DINOv2-B": (-8.0, 0.0),
        "ConvNeXt-B": (0.0, 10.0),
        "Sup-ViT-B": (-8.0, 0.0),
        "CLIP-LAION-B": (12.0, -3.0),
        "MAE-B": (10.0, -6.0),
        "SD-DIFT": (-8.0, -8.0),
        "USFM": (8.0, -4.0),
        "SAM": (-8.0, 0.0),
        "MedSAM": (3.0, 12.0),
        "UltraSAM": (8.0, -2.0),
        "RAD-DINO": (8.0, 0.0),
        "BiomedCLIP": (8.0, 4.0),
        "FetalCLIP": (8.0, -6.0),
        "MOFO": (0.0, -8.0),
    },
}


def _resolve_label_offset(
    spec: tuple[float, float] | tuple[float, float, str, str],
) -> tuple[float, float, str, str]:
    """Convert a 2-tuple (dx, dy) or 4-tuple (dx, dy, ha, va) into explicit offset + alignment."""
    dx_pt = float(spec[0])
    dy_pt = float(spec[1])
    if len(spec) == 4:
        return dx_pt, dy_pt, str(spec[2]), str(spec[3])
    ha = "left" if dx_pt > 2.0 else ("right" if dx_pt < -2.0 else "center")
    va = "bottom" if dy_pt > 2.0 else ("top" if dy_pt < -2.0 else "center")
    return dx_pt, dy_pt, ha, va


def _draw_static_label(
    ax: plt.Axes,
    x: float,
    y: float,
    label: str,
    spec: tuple[float, float] | tuple[float, float, str, str],
    fontsize: float,
) -> None:
    """Draw a single model label at a static point offset from (x, y)."""
    dx_pt, dy_pt, ha, va = _resolve_label_offset(spec)
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(dx_pt, dy_pt),
        textcoords="offset points",
        fontsize=fontsize,
        color="#0f172a",
        ha=ha,
        va=va,
        bbox={"boxstyle": "round,pad=0.05", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
        arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.55, "shrinkA": 0, "shrinkB": 2.5},
        zorder=8,
    )


def _place_labels_repelled(
    ax: plt.Axes,
    coords: np.ndarray,
    encoders: Sequence[str],
    fontsize: float = 7.2,
    marker_size: float = 42.0,
    init_frac: float = 0.085,
    edge_pairs: Sequence[tuple[int, int]] = (),
    panel_key: str = "consensus",
) -> None:
    """Place model labels with deterministic collision-aware radial search."""
    del marker_size, init_frac, edge_pairs
    fig = ax.figure
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    dpi = fig.dpi
    ax_w_pt = bbox.width * 72.0 / dpi
    ax_h_pt = bbox.height * 72.0 / dpi
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx = ax_w_pt / max(x1 - x0, 1e-9)
    sy = ax_h_pt / max(y1 - y0, 1e-9)
    pts_pt = np.column_stack([(coords[:, 0] - x0) * sx, (coords[:, 1] - y0) * sy])

    placed_boxes: list[tuple[float, float, float, float]] = []
    if panel_key == "consensus":
        placed_boxes.append((0.17 * ax_w_pt, 0.76 * ax_h_pt, 0.72 * ax_w_pt, 0.99 * ax_h_pt))
    else:
        placed_boxes.append((0.01 * ax_w_pt, 0.01 * ax_h_pt, 0.68 * ax_w_pt, 0.11 * ax_h_pt))

    pt_r = 6.5
    char_w = fontsize * 0.65
    text_h = fontsize * 1.35
    dists = np.linalg.norm(pts_pt[:, None, :] - pts_pt[None, :, :], axis=2)
    np.fill_diagonal(dists, np.inf)
    order = np.argsort(dists.min(axis=1))
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    radii = [9.0, 14.0, 20.0, 27.0, 35.0]

    for idx in order:
        px, py = float(pts_pt[idx, 0]), float(pts_pt[idx, 1])
        label = encoders[idx]
        tw = max(len(label) * char_w, 18.0)
        th = text_h
        best_score = float("inf")
        best_cand = (px + 9.0, py, "left", "center", px + 9.0, py, px + 9.0 + tw, py + th / 2)

        for r in radii:
            for ang in angles:
                dx = r * float(np.cos(ang))
                dy = r * float(np.sin(ang))
                ha = "left" if dx >= 2.0 else ("right" if dx <= -2.0 else "center")
                va = "bottom" if dy >= 2.0 else ("top" if dy <= -2.0 else "center")
                lx, ly = px + dx, py + dy
                bx0 = lx if ha == "left" else (lx - tw if ha == "right" else lx - tw / 2.0)
                bx1 = bx0 + tw
                by0 = ly if va == "bottom" else (ly - th if va == "top" else ly - th / 2.0)
                by1 = by0 + th

                pen = 0.0
                margin = 3.0
                if bx0 < margin or bx1 > ax_w_pt - margin or by0 < margin or by1 > ax_h_pt - margin:
                    pen += 1e5
                seg_len2 = dx * dx + dy * dy + 1e-9
                for j in range(len(pts_pt)):
                    qx, qy = float(pts_pt[j, 0]), float(pts_pt[j, 1])
                    cx = min(max(qx, bx0 - pt_r), bx1 + pt_r)
                    cy = min(max(qy, by0 - pt_r), by1 + pt_r)
                    if bx0 - pt_r <= qx <= bx1 + pt_r and by0 - pt_r <= qy <= by1 + pt_r:
                        pen += 5000.0 + max(0.0, 8.0 - float(np.hypot(qx - cx, qy - cy))) * 100.0
                    if j != idx:
                        t = min(max(((qx - px) * dx + (qy - py) * dy) / seg_len2, 0.0), 1.0)
                        d_seg = float(np.hypot(qx - (px + t * dx), qy - (py + t * dy)))
                        if d_seg < 5.0:
                            pen += 600.0 * (5.0 - d_seg)
                for obx0, oby0, obx1, oby1 in placed_boxes:
                    ox = max(0.0, min(bx1, obx1) - max(bx0, obx0) + 2.0)
                    oy = max(0.0, min(by1, oby1) - max(by0, oby0) + 1.5)
                    if ox > 0.0 and oy > 0.0:
                        pen += 2000.0 + ox * oy
                score = pen + r * 1.5
                if score < best_score:
                    best_score = score
                    best_cand = (lx, ly, ha, va, bx0, by0, bx1, by1)

        lx, ly, ha, va, bx0, by0, bx1, by1 = best_cand
        placed_boxes.append((bx0, by0, bx1, by1))
        ax.annotate(
            label,
            xy=(float(coords[idx, 0]), float(coords[idx, 1])),
            xytext=(lx - px, ly - py),
            textcoords="offset points",
            fontsize=fontsize,
            color="#0f172a",
            ha=ha,
            va=va,
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.45, "shrinkA": 0, "shrinkB": 2.5},
            zorder=6,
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
        fig.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=0.02)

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
                fig.savefig(out_path, dpi=png_dpi, facecolor="white", bbox_inches="tight", pad_inches=0.02)
            saved.append(out_path)
        else:
            fig.savefig(out_path, dpi=png_dpi, facecolor="white", bbox_inches="tight", pad_inches=0.02)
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
    """Plot 6.6-in stand-alone DISTATIS consensus map with in-plot legend."""
    del alpha, cohorts
    fig, ax = plt.subplots(figsize=(6.6, 4.0))

    _draw_clade_convex_hulls(ax, consensus, encoders, common_clades)

    for i, enc in enumerate(encoders):
        task, _ = model_meta.get(enc, ("self-distillation", "o"))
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
    x_span, y_span = _set_equal_bounds(ax, all_pts, pad_frac=0.06)
    fig_w = 6.6
    left_frac, right_frac = 0.085, 0.99
    ax_w = fig_w * (right_frac - left_frac)
    ax_h = ax_w * (y_span / max(x_span, 1e-6))
    bottom_margin = 0.36
    top_margin = 0.05
    fig_h = ax_h + bottom_margin + top_margin
    fig.set_size_inches(fig_w, fig_h)
    fig.subplots_adjust(
        left=left_frac,
        right=right_frac,
        top=1.0 - top_margin / fig_h,
        bottom=bottom_margin / fig_h,
    )

    _draw_model_points(ax, consensus, encoders, model_meta, size=44.0)
    _place_labels_repelled(
        ax,
        consensus,
        encoders,
        fontsize=7.2,
        marker_size=44.0,
        panel_key="consensus",
    )
    _style_plain_map_frame(
        ax,
        xlabel="DISTATIS Dimension 1",
        ylabel="DISTATIS Dimension 2",
        nbins=5,
    )

    task_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=TASK_COLORS[key],
            markeredgecolor="#0f172a",
            markeredgewidth=0.55,
            markersize=5.2,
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
            markersize=5.2,
            label=label,
        )
        for marker, label in SHAPE_LEGEND_ITEMS
    ]
    unified_handles: list[Line2D] = [
        Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Pretraining\ objective\ (colour)}$"),
        *task_handles,
        Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Pretraining\ data\ (shape)}$"),
        *shape_handles,
        Line2D([], [], linestyle="none", marker="", label=""),
        Line2D([], [], linestyle="none", marker="", label=""),
    ]
    leg = ax.legend(
        handles=unified_handles,
        loc="upper center",
        bbox_to_anchor=(0.44, 0.985),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#cbd5e1",
        fontsize=7.0,
        labelspacing=0.22,
        columnspacing=1.1,
        handletextpad=0.35,
        borderpad=0.35,
    )
    leg.get_frame().set_linewidth(0.5)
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
    pad = 0.06 * max(raw_x, raw_y)
    left_pad = 0.14 * max(raw_x, raw_y)
    bottom_pad = 0.14 * max(raw_x, raw_y)
    xlim = (float(xmin) - left_pad, float(xmax) + pad)
    ylim = (float(ymin) - bottom_pad, float(ymax) + pad)
    x_span = xlim[1] - xlim[0]
    y_span = ylim[1] - ylim[0]

    fig_w = 6.6
    left_frac, right_frac = 0.085, 0.99
    wspace = 0.12
    panel_w = fig_w * (right_frac - left_frac) / (2.0 + wspace)
    panel_h = panel_w * (y_span / max(x_span, 1e-6))
    legend_h = 1.27
    top_margin = 0.22
    mid_gap = 0.28
    fig_h = 2.0 * panel_h + mid_gap + legend_h + top_margin

    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h))
    fig.subplots_adjust(
        left=left_frac,
        right=right_frac,
        top=1.0 - top_margin / fig_h,
        bottom=legend_h / fig_h,
        wspace=wspace,
        hspace=0.24,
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
            panel_key=res.spec.slug,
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
            0.025,
            0.025,
            f"Stress-1 = {res.stress_1:.3f}, k=5 Trust. = {res.trustworthiness_k5:.2f}, Cont. = {res.continuity_k5:.2f}",
            transform=ax.transAxes,
            fontsize=7.0,
            ha="left",
            va="bottom",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=7,
        )

    _add_compact_shared_legend(fig, y_bottom=0.02 / fig_h)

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
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8))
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
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
        handletextpad=0.45,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.95,
        bottom=0.13,
        wspace=0.18,
        hspace=0.20,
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
