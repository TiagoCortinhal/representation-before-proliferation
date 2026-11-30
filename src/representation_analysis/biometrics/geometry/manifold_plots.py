#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Cross-cohort model manifold plotting using MDS, DISTATIS, and Shepard diagrams."""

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


@dataclass(frozen=True)
class CohortSpec:
    """Specification for one cohort pairwise record."""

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


class ManifoldLabelPlacer:
    """Deterministic collision-aware radial label placement for 2D manifold plots."""

    def __init__(self, *, pt_radius: float = 6.5) -> None:
        self.pt_radius = pt_radius
        self.angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        self.radii = (9.0, 14.0, 20.0, 27.0, 35.0)

    def place(
        self,
        ax: plt.Axes,
        coords: np.ndarray,
        labels: Sequence[str],
        *,
        fontsize: float = 7.2,
        panel_key: str = "consensus",
    ) -> None:
        """Annotate points in `coords` without overlapping markers or boxes."""
        ax.figure.canvas.draw()
        bbox = ax.get_window_extent()
        dpi = ax.figure.dpi
        ax_w = bbox.width * 72.0 / dpi
        ax_h = bbox.height * 72.0 / dpi
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        pts_pt = np.column_stack([
            (coords[:, 0] - x0) * (ax_w / max(x1 - x0, 1e-9)),
            (coords[:, 1] - y0) * (ax_h / max(y1 - y0, 1e-9)),
        ])
        placed = self._initial_obstacles(panel_key, ax_w, ax_h)

        dists = np.linalg.norm(pts_pt[:, None, :] - pts_pt[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        for idx in np.argsort(dists.min(axis=1)):
            best = self._best_candidate(
                idx, pts_pt, str(labels[idx]), fontsize, ax_w, ax_h, placed
            )
            lx, ly, ha, va, bx0, by0, bx1, by1 = best
            placed.append((bx0, by0, bx1, by1))
            px, py = float(pts_pt[idx, 0]), float(pts_pt[idx, 1])
            ax.annotate(
                labels[idx],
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

    @staticmethod
    def _initial_obstacles(panel_key: str, ax_w: float, ax_h: float) -> list[tuple[float, float, float, float]]:
        if panel_key == "consensus":
            return [(0.17 * ax_w, 0.76 * ax_h, 0.72 * ax_w, 0.99 * ax_h)]
        return [(0.01 * ax_w, 0.01 * ax_h, 0.68 * ax_w, 0.11 * ax_h)]

    def _best_candidate(
        self,
        idx: int,
        pts_pt: np.ndarray,
        label: str,
        fontsize: float,
        ax_w: float,
        ax_h: float,
        placed: Sequence[tuple[float, float, float, float]],
    ) -> tuple[float, float, str, str, float, float, float, float]:
        px, py = float(pts_pt[idx, 0]), float(pts_pt[idx, 1])
        tw = max(len(label) * fontsize * 0.65, 18.0)
        th = fontsize * 1.35
        best_score = float("inf")
        best = (px + 9.0, py, "left", "center", px + 9.0, py, px + 9.0 + tw, py + th / 2.0)

        for r in self.radii:
            for ang in self.angles:
                dx = r * float(np.cos(ang))
                dy = r * float(np.sin(ang))
                ha = "left" if dx >= 2.0 else ("right" if dx <= -2.0 else "center")
                va = "bottom" if dy >= 2.0 else ("top" if dy <= -2.0 else "center")
                lx, ly = px + dx, py + dy
                bx0 = lx if ha == "left" else (lx - tw if ha == "right" else lx - tw / 2.0)
                by0 = ly if va == "bottom" else (ly - th if va == "top" else ly - th / 2.0)
                bx1, by1 = bx0 + tw, by0 + th
                score = self._score_box(
                    idx, px, py, dx, dy, bx0, by0, bx1, by1, r, ax_w, ax_h, pts_pt, placed
                )
                if score < best_score:
                    best_score = score
                    best = (lx, ly, ha, va, bx0, by0, bx1, by1)
        return best

    def _score_box(
        self,
        idx: int,
        px: float,
        py: float,
        dx: float,
        dy: float,
        bx0: float,
        by0: float,
        bx1: float,
        by1: float,
        radius: float,
        ax_w: float,
        ax_h: float,
        pts_pt: np.ndarray,
        placed: Sequence[tuple[float, float, float, float]],
    ) -> float:
        pen = 0.0
        margin = 3.0
        if bx0 < margin or bx1 > ax_w - margin or by0 < margin or by1 > ax_h - margin:
            pen += 1e5
        seg_len2 = dx * dx + dy * dy + 1e-9
        pt_r = self.pt_radius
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
        for obx0, oby0, obx1, oby1 in placed:
            ox = max(0.0, min(bx1, obx1) - max(bx0, obx0) + 2.0)
            oy = max(0.0, min(by1, oby1) - max(by0, oby0) + 1.5)
            if ox > 0.0 and oy > 0.0:
                pen += 2000.0 + ox * oy
        return pen + radius * 1.5


class CrossCohortGeometry:
    """Load pairwise matrices, compute MDS and DISTATIS consensus, and align maps."""

    @staticmethod
    def load_pairwise_record(path: Path, measure: str, encoders: Sequence[str]) -> dict[str, Any]:
        """Load a pairwise similarity JSON into `{pairs: {measure: ...}}`."""
        raw = json.loads(path.read_text())
        if "measures" in raw:
            m_block = raw["measures"]
            if measure not in m_block:
                raise KeyError(f"Measure {measure!r} not found in {path}")
            entry = m_block[measure]
            if "cells" in entry and all(isinstance(v, (int, float)) for v in entry["cells"].values()):
                return {"pairs": {measure: {k: float(v) for k, v in entry["cells"].items()}}}
            mat = np.asarray(entry["matrix"], dtype=float)
            return {"pairs": {measure: CrossCohortGeometry._matrix_to_pairs(mat, list(entry.get("encoder_order", encoders)))}}
        if "pairs" in raw:
            if measure not in raw["pairs"]:
                raise KeyError(f"Measure {measure!r} not found in {path}")
            norm_pairs = {
                k.replace("__vs__", "__"): float(v["mean"]) if isinstance(v, dict) else float(v)
                for k, v in raw["pairs"][measure].items()
            }
            return {"pairs": {measure: norm_pairs}}
        if "similarity" in raw or "similarity_matrix" in raw:
            mat = np.asarray(raw.get("similarity", raw.get("similarity_matrix")), dtype=float)
            return {"pairs": {measure: CrossCohortGeometry._matrix_to_pairs(mat, list(raw.get("encoders", encoders)))}}
        raise ValueError(f"Unrecognized measure payload in {path} for {measure!r}")

    @staticmethod
    def _matrix_to_pairs(mat: np.ndarray, enc_list: Sequence[str]) -> dict[str, float]:
        return {
            f"{enc_list[i]}__{enc_list[j]}": float(mat[i, j])
            for i in range(len(enc_list))
            for j in range(i + 1, len(enc_list))
        }

    @classmethod
    def analyze_cohort(
        cls,
        spec: CohortSpec,
        measure: str = "procrustes",
        encoders: Sequence[str] = PAPER_ENCODERS,
        seed: int = 0,
    ) -> CohortManifoldResult:
        """Compute 2D rank-monotonic MDS and neighborhood metrics for one cohort."""
        enc_list = list(encoders)
        raw = json.loads(spec.path.read_text())
        analyzer = ModelManifoldAnalyzer(
            cls.load_pairwise_record(spec.path, measure, enc_list),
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

    @staticmethod
    def compute_distatis(
        dissim_matrices: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """Compute DISTATIS 2D compromise coordinates and partial factor scores."""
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
        rv = np.array([[float(np.sum(s_mats[a] * s_mats[b])) for b in range(k)] for a in range(k)])
        _, eigvecs = np.linalg.eigh(rv)
        alpha = np.abs(eigvecs[:, -1])
        alpha = alpha / alpha.sum()

        s_plus = sum(alpha[c] * s_mats[c] for c in range(k))
        s_plus = 0.5 * (s_plus + s_plus.T)
        lam, vecs = np.linalg.eigh(s_plus)
        idx = np.argsort(lam)[::-1]
        lam2 = np.maximum(lam[idx][:2], 1e-12)
        vecs2 = vecs[:, idx][:, :2]
        return vecs2 * np.sqrt(lam2)[None, :], [s @ vecs2 / np.sqrt(lam2)[None, :] for s in s_mats], alpha

    @staticmethod
    def find_common_clades(
        cohort_results: Sequence[CohortManifoldResult],
        encoders: Sequence[str],
    ) -> list[list[str]]:
        """Find maximal non-trivial clades shared across all cohorts."""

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
        maximal = [c for c in common if not any(c < other for other in common)]
        return sorted((sorted(c) for c in maximal), key=lambda g: (-len(g), g[0]))

    @staticmethod
    def align_to_reference(coords: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Align `coords` to `ref` via similarity Procrustes."""
        c = coords - coords.mean(axis=0, keepdims=True)
        r = ref - ref.mean(axis=0, keepdims=True)
        u, _, vt = np.linalg.svd(c.T @ r)
        aligned = c @ (u @ vt)
        scale = float(np.sqrt(np.sum(r ** 2) / max(np.sum(aligned ** 2), 1e-12)))
        return aligned * scale + ref.mean(axis=0, keepdims=True)

    @staticmethod
    def orient_canonical(
        consensus: np.ndarray,
        partial: list[np.ndarray],
        encoders: Sequence[str],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Rotate compromise coordinates into canonical landscape orientation."""
        mean = consensus.mean(axis=0, keepdims=True)
        c0 = consensus - mean
        p0_list = [p - mean for p in partial]
        best_rot, best_score = np.eye(2), np.inf
        for theta in np.linspace(0.0, np.pi, 180, endpoint=False):
            r = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            cand = c0 @ r
            score = float(np.ptp(cand[:, 1])) / max(float(np.ptp(cand[:, 0])), 1e-9)
            if score < best_score:
                best_score, best_rot = score, r

        c = c0 @ best_rot
        p_list = [p @ best_rot for p in p0_list]
        if "ResNet50" in encoders and "MOFO" in encoders:
            if c[encoders.index("ResNet50"), 0] > c[encoders.index("MOFO"), 0]:
                c[:, 0] *= -1
                for p in p_list:
                    p[:, 0] *= -1
            if c[encoders.index("MOFO"), 1] < 0:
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


class ManifoldPlotter:
    """Publication-style figure generator for DISTATIS, MDS maps, and Shepard plots."""

    def __init__(
        self,
        model_meta: dict[str, tuple[str, str]] | None = None,
        label_placer: ManifoldLabelPlacer | None = None,
    ) -> None:
        self.model_meta = model_meta or self.build_model_meta()
        self.label_placer = label_placer or ManifoldLabelPlacer()

    @staticmethod
    def build_model_meta(models: Sequence[str] = PAPER_ENCODERS) -> dict[str, tuple[str, str]]:
        """Read `(objective, marker)` pairs for each model in `models`."""
        meta: dict[str, tuple[str, str]] = {}
        for name in models:
            enc = BY_NAME[name]
            if enc.objective not in TASK_COLORS:
                raise KeyError(f"Unknown objective {enc.objective!r} for model {name!r}")
            if enc.domain not in DOMAIN_MARKERS:
                raise KeyError(f"Unknown domain {enc.domain!r} for model {name!r}")
            meta[name] = (enc.objective, DOMAIN_MARKERS[enc.domain])
        return meta

    @staticmethod
    def apply_style() -> None:
        """Configure Matplotlib rcParams for publication figures."""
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
                "figure.dpi": 150,
                "savefig.dpi": 600,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )

    @staticmethod
    def _legend_handles(size: float = 5.4) -> tuple[list[Line2D], list[Line2D]]:
        tasks = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=TASK_COLORS[k], markeredgecolor="#0f172a", markeredgewidth=0.55, markersize=size, label=label)
            for k, label in TASK_LEGEND_ITEMS
        ]
        shapes = [
            Line2D([0], [0], marker=marker, color="none", markerfacecolor="#94a3b8", markeredgecolor="#0f172a", markeredgewidth=0.55, markersize=size, label=label)
            for marker, label in SHAPE_LEGEND_ITEMS
        ]
        return tasks, shapes

    @classmethod
    def _add_shared_legend(cls, fig: plt.Figure, y_bottom: float = 0.02) -> None:
        tasks, shapes = cls._legend_handles(size=5.4)
        kw = dict(frameon=False, fontsize=7.0, labelspacing=0.22, columnspacing=0.85, handletextpad=0.32, borderpad=0.15, ncol=2, title_fontsize=7.2)
        fig.legend(handles=tasks, title="Pretraining objective (colour)", loc="lower right", bbox_to_anchor=(0.56, y_bottom), **kw)
        fig.legend(handles=shapes, title="Pretraining data (shape)", loc="lower left", bbox_to_anchor=(0.59, y_bottom), **kw)

    @staticmethod
    def _draw_clade_hulls(
        ax: plt.Axes,
        coords: np.ndarray,
        encoders: Sequence[str],
        clades: Sequence[Sequence[str]],
        pad_frac: float = 0.042,
    ) -> None:
        pad = pad_frac * float(max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]), 1.0))
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        ring = np.column_stack([np.cos(angles) * pad, np.sin(angles) * pad])
        for group in clades:
            idxs = [encoders.index(e) for e in group if e in encoders]
            if len(idxs) < 2:
                continue
            buffered = (coords[idxs][:, None, :] + ring[None, :, :]).reshape(-1, 2)
            hull = ConvexHull(buffered)
            ax.add_patch(Polygon(buffered[hull.vertices], closed=True, facecolor="#e2e8f0", edgecolor="#64748b", linestyle="--", linewidth=0.75, alpha=0.32, zorder=1))

    def _draw_points(self, ax: plt.Axes, coords: np.ndarray, encoders: Sequence[str], size: float = 42.0) -> None:
        for i, enc in enumerate(encoders):
            task, marker = self.model_meta.get(enc, ("self-distillation", "o"))
            ax.scatter(coords[i, 0], coords[i, 1], c=TASK_COLORS.get(task, "#64748b"), marker=marker, s=size, edgecolors="#0f172a", linewidths=0.6, zorder=5)

    @staticmethod
    def _style_frame(ax: plt.Axes, *, xlabel: str = "", ylabel: str = "", nbins: int = 5) -> None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))
        ax.tick_params(axis="both", which="major", labelsize=7.0, length=2.5, width=0.55, color="#334155", labelcolor="#334155", pad=2.0)
        ax.grid(False)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=7.5, labelpad=3.0, color="#0f172a")
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=7.5, labelpad=3.0, color="#0f172a")
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("#334155")

    @staticmethod
    def _save(fig: plt.Figure, out_dir: Path, stem: str, formats: Sequence[str] = ("png", "pdf"), png_dpi: int = 600) -> list[Path]:
        fmt_set = [f.lower() for f in formats]
        pdf_path = out_dir / f"{stem}.pdf"
        if "pdf" in fmt_set or "png" in fmt_set:
            fig.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=0.02)
        saved: list[Path] = []
        for ext in fmt_set:
            out_path = out_dir / f"{stem}.{ext}"
            if ext == "png":
                try:
                    import pymupdf
                    with pymupdf.open(pdf_path) as doc:
                        doc[0].get_pixmap(dpi=png_dpi, alpha=False).save(out_path)
                except ImportError:
                    fig.savefig(out_path, dpi=png_dpi, facecolor="white", bbox_inches="tight", pad_inches=0.02)
            elif ext != "pdf":
                fig.savefig(out_path, dpi=png_dpi, facecolor="white", bbox_inches="tight", pad_inches=0.02)
            saved.append(out_path)
        if "pdf" not in fmt_set and pdf_path.exists():
            pdf_path.unlink()
        plt.close(fig)
        return saved

    def _draw_partial_spreads(self, ax: plt.Axes, partial: Sequence[np.ndarray], encoders: Sequence[str]) -> None:
        for i, enc in enumerate(encoders):
            task, _ = self.model_meta.get(enc, ("self-distillation", "o"))
            color = TASK_COLORS.get(task, "#64748b")
            pts = np.array([p[i] for p in partial])
            ax.scatter(pts[:, 0], pts[:, 1], color=color, s=8, alpha=0.45, edgecolors="none", zorder=3)
            if len(pts) >= 2:
                vals, vecs = np.linalg.eigh(np.cov(pts, rowvar=False))
                order = np.argsort(vals)[::-1]
                vals, vecs = np.maximum(vals[order], 1e-6), vecs[:, order]
                angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
                w, h = 2.0 * 1.5 * np.sqrt(vals)
                ax.add_patch(Ellipse(xy=pts.mean(axis=0), width=w, height=h, angle=angle, facecolor=color, edgecolor=color, alpha=0.14, linewidth=0.5, zorder=2))

    def plot_consensus(
        self,
        consensus: np.ndarray,
        partial: list[np.ndarray],
        encoders: Sequence[str],
        common_clades: Sequence[Sequence[str]],
        out_dir: Path,
        measure_slug: str,
        formats: Sequence[str] = ("png", "pdf"),
    ) -> list[Path]:
        """Plot DISTATIS compromise map with cohort spread ellipses and legend."""
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        self._draw_clade_hulls(ax, consensus, encoders, common_clades)
        self._draw_partial_spreads(ax, partial, encoders)
        all_pts = np.vstack([consensus, *partial]) if partial else consensus
        xmin, ymin = all_pts.min(axis=0)
        xmax, ymax = all_pts.max(axis=0)
        xs = float(max(xmax - xmin, 1e-3))
        ys = float(max(ymax - ymin, 1e-3))
        pad = 0.06 * max(xs, ys)
        ax.set_xlim(float(xmin) - pad, float(xmax) + pad)
        ax.set_ylim(float(ymin) - pad, float(ymax) + pad)
        ax.set_aspect("equal", adjustable="box")

        fig_w, left_f, right_f, bot_m, top_m = 6.6, 0.085, 0.99, 0.36, 0.05
        ax_h = (fig_w * (right_f - left_f)) * ((ys + 2.0 * pad) / max(xs + 2.0 * pad, 1e-6))
        fig_h = ax_h + bot_m + top_m
        fig.set_size_inches(fig_w, fig_h)
        fig.subplots_adjust(left=left_f, right=right_f, top=1.0 - top_m / fig_h, bottom=bot_m / fig_h)

        self._draw_points(ax, consensus, encoders, size=44.0)
        self.label_placer.place(ax, consensus, encoders, fontsize=7.2, panel_key="consensus")
        self._style_frame(ax, xlabel="DISTATIS Dimension 1", ylabel="DISTATIS Dimension 2", nbins=5)

        tasks, shapes = self._legend_handles(size=5.2)
        handles = [
            Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Pretraining\ objective\ (colour)}$"),
            *tasks,
            Line2D([], [], linestyle="none", marker="", label=r"$\mathbf{Pretraining\ data\ (shape)}$"),
            *shapes,
            Line2D([], [], linestyle="none", marker="", label=""),
            Line2D([], [], linestyle="none", marker="", label=""),
        ]
        leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.44, 0.985), ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1", fontsize=7.0, labelspacing=0.22, columnspacing=1.1, handletextpad=0.35, borderpad=0.35)
        leg.get_frame().set_linewidth(0.5)
        return self._save(fig, out_dir, f"consensus_distatis_{measure_slug}", formats=formats)

    def plot_cohort_maps(
        self,
        cohort_results: Sequence[CohortManifoldResult],
        encoders: Sequence[str],
        out_dir: Path,
        measure_slug: str,
        formats: Sequence[str] = ("png", "pdf"),
        common_clades: Sequence[Sequence[str]] = (),
    ) -> list[Path]:
        """Plot four-panel per-cohort MDS maps and minimum spanning trees."""
        all_pts = np.vstack([r.coords_2d for r in cohort_results])
        xmin, ymin = all_pts.min(axis=0)
        xmax, ymax = all_pts.max(axis=0)
        span = float(max(xmax - xmin, ymax - ymin, 1e-3))
        xlim = (float(xmin) - 0.14 * span, float(xmax) + 0.06 * span)
        ylim = (float(ymin) - 0.14 * span, float(ymax) + 0.06 * span)
        panel_h = (6.6 * 0.905 / 2.12) * ((ylim[1] - ylim[0]) / max(xlim[1] - xlim[0], 1e-6))
        fig_h = 2.0 * panel_h + 1.77
        fig, axes = plt.subplots(2, 2, figsize=(6.6, fig_h))
        fig.subplots_adjust(left=0.085, right=0.99, top=1.0 - 0.22 / fig_h, bottom=1.27 / fig_h, wspace=0.12, hspace=0.24)

        for idx, (ax, res, letter) in enumerate(zip(axes.flat, cohort_results, ("(a)", "(b)", "(c)", "(d)"))):
            coords = res.coords_2d
            if common_clades:
                self._draw_clade_hulls(ax, coords, encoders, common_clades)
            mst = minimum_spanning_tree(squareform(pdist(coords, metric="euclidean"))).toarray()
            for r, c in zip(*np.where(mst > 0)):
                ax.plot([coords[r, 0], coords[c, 0]], [coords[r, 1], coords[c, 1]], color="#64748b", linewidth=0.85, alpha=0.78, zorder=2)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            self._draw_points(ax, coords, encoders, size=26.0)
            self.label_placer.place(ax, coords, encoders, fontsize=7.0, panel_key=res.spec.slug)
            self._style_frame(ax, xlabel="MDS Dimension 1" if idx >= 2 else "", ylabel="MDS Dimension 2" if idx % 2 == 0 else "", nbins=4)
            ax.text(0.0, 1.025, f"{letter} {res.spec.title}", transform=ax.transAxes, fontsize=7.6, ha="left", va="bottom", color="#0f172a")
            ax.text(0.025, 0.025, f"Stress-1 = {res.stress_1:.3f}, k=5 Trust. = {res.trustworthiness_k5:.2f}, Cont. = {res.continuity_k5:.2f}", transform=ax.transAxes, fontsize=7.0, ha="left", va="bottom", color="#334155", bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}, zorder=7)

        self._add_shared_legend(fig, y_bottom=0.02 / fig_h)
        return self._save(fig, out_dir, f"cohort_maps_4panel_{measure_slug}", formats=formats)

    def plot_shepard_diagrams(
        self,
        cohort_results: Sequence[CohortManifoldResult],
        encoders: Sequence[str],
        out_dir: Path,
        measure_slug: str,
        formats: Sequence[str] = ("png", "pdf"),
    ) -> list[Path]:
        """Plot four-panel Shepard diagrams comparing observed vs 2D distances."""
        fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8))
        triu = np.triu_indices(len(encoders), k=1)
        for idx, (ax, res, letter) in enumerate(zip(axes.flat, cohort_results, ("(a)", "(b)", "(c)", "(d)"))):
            d_obs = res.dissim_matrix[triu]
            d_emb = squareform(pdist(res.coords_2d, metric="euclidean"))[triu]
            d_hat = IsotonicRegression(increasing=True).fit(d_obs, d_emb).predict(d_obs)
            order = np.argsort(d_obs)
            ax.scatter(d_obs, d_emb, c="#5b8def", alpha=0.75, s=14, edgecolors="#1e293b", linewidths=0.3, label=f"Model pairs (N={len(d_obs)})" if idx == 0 else None, zorder=3)
            ax.plot(d_obs[order], d_hat[order], color="#dc2626", linewidth=1.35, label="Monotone fit" if idx == 0 else None, zorder=4)
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color("#334155")
            ax.text(0.0, 1.03, f"{letter} {res.spec.title}", transform=ax.transAxes, fontsize=7.6, ha="left", va="bottom", color="#0f172a")
            ax.text(0.96, 0.06, f"Stress-1 = {res.stress_1:.3f}", transform=ax.transAxes, fontsize=7.2, ha="right", va="bottom", color="#0f172a")
            if idx >= 2:
                ax.set_xlabel(r"Observed dissimilarity $D_{ij}$", fontsize=7.6)
            if idx % 2 == 0:
                ax.set_ylabel(r"2D distance $d_{ij}$", fontsize=7.6)

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False, columnspacing=1.8, handletextpad=0.45)
        fig.subplots_adjust(left=0.09, right=0.985, top=0.95, bottom=0.13, wspace=0.18, hspace=0.20)
        return self._save(fig, out_dir, f"cohort_shepard_4panel_{measure_slug}", formats=formats)

    def generate_suite(
        self,
        cohorts: Sequence[CohortSpec],
        out_dir: Path,
        *,
        measure: str = "procrustes",
        encoders: Sequence[str] = PAPER_ENCODERS,
        formats: Sequence[str] = ("png", "pdf"),
        seed: int = 0,
    ) -> dict[str, Any]:
        """Generate DISTATIS consensus, cohort map, and Shepard figures plus summary JSON."""
        self.apply_style()
        out_dir.mkdir(parents=True, exist_ok=True)
        enc_list = list(encoders)
        cohort_results = [
            CrossCohortGeometry.analyze_cohort(spec, measure=measure, encoders=enc_list, seed=seed)
            for spec in cohorts
        ]
        consensus, partial, alpha = CrossCohortGeometry.compute_distatis([r.dissim_matrix for r in cohort_results])
        consensus, partial = CrossCohortGeometry.orient_canonical(consensus, partial, enc_list)
        common_clades = CrossCohortGeometry.find_common_clades(cohort_results, enc_list)
        for res in cohort_results:
            res.coords_2d = CrossCohortGeometry.align_to_reference(res.coords_2d, consensus)

        outputs: list[Path] = []
        outputs.extend(self.plot_consensus(consensus, partial, enc_list, common_clades, out_dir, measure, formats=formats))
        outputs.extend(self.plot_cohort_maps(cohort_results, enc_list, out_dir, measure, formats=formats, common_clades=common_clades))
        outputs.extend(self.plot_shepard_diagrams(cohort_results, enc_list, out_dir, measure, formats=formats))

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
        (out_dir / f"manifold_suite_{measure}_summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def generate_manifold_suite(
    cohorts: Sequence[CohortSpec],
    out_dir: Path,
    *,
    measure: str = "procrustes",
    encoders: Sequence[str] = PAPER_ENCODERS,
    formats: Sequence[str] = ("png", "pdf"),
    seed: int = 0,
) -> dict[str, Any]:
    """Generate manifold figures using `ManifoldPlotter`."""
    return ManifoldPlotter().generate_suite(
        cohorts, out_dir, measure=measure, encoders=encoders, formats=formats, seed=seed
    )
