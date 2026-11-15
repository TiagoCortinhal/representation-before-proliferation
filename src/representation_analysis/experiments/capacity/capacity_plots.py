# SPDX-License-Identifier: CC-BY-4.0
"""Publication-ready, input-agnostic plotting for ResNet capacity vs. convergence.

Generates standalone single-panel figures (one plot per image) from any
``item16*_resnet_series.json`` record:
  1. Relative convergence (delta panel mean from smallest-capacity model) across all 4 measures.
  2. Global geometry convergence (Debiased CKA & Procrustes) with 95% encoder bootstrap CIs.
  3. Local neighborhood convergence (Mutual k-NN & CKNNA) with 95% encoder bootstrap CIs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

from representation_analysis.biometrics.geometry.manifold_plots import (
    apply_serif_publication_style,
)

MEASURE_STYLES: dict[str, dict[str, Any]] = {
    "debiased_cka": {"label": "Debiased CKA", "color": "#2563eb", "marker": "o"},
    "procrustes": {"label": "Procrustes", "color": "#dc2626", "marker": "s"},
    "mutual_knn": {"label": "Mutual k-NN", "color": "#0d9488", "marker": "^"},
    "cknna": {"label": "CKNNA", "color": "#7c3aed", "marker": "D"},
}

PRETTY_MODEL_NAMES: dict[str, str] = {
    "resnet18a1": "ResNet-18",
    "resnet34a1": "ResNet-34",
    "ResNet50": "ResNet-50",
    "resnet101a1": "ResNet-101",
    "resnet152a1": "ResNet-152",
    "resnet10t": "ResNet-10t",
    "resnet18": "ResNet-18",
    "resnet14t": "ResNet-14t",
}


@dataclass(frozen=True)
class CapacityPoint:
    """One model in a capacity ladder with its metadata and per-measure agreement."""

    key: str
    display_name: str
    param_millions: float
    top1: float
    means: dict[str, float]
    cis: dict[str, tuple[float, float]]


def load_capacity_series(
    record_path: Path,
    measures: Sequence[str] = ("debiased_cka", "procrustes", "mutual_knn", "cknna"),
) -> tuple[list[CapacityPoint], dict[str, Any]]:
    """Load and sort a ResNet capacity series JSON by parameter count."""
    raw = json.loads(record_path.read_text())
    per_model = raw["per_model"]
    order = raw.get("model_order_by_top1") or list(per_model.keys())

    points: list[CapacityPoint] = []
    for key in order:
        entry = per_model[key]
        meta = entry["meta"]
        m_dict = entry["measures"]
        means = {m: float(m_dict[m]["panel_mean_excl_self"]) for m in measures if m in m_dict}
        cis = {
            m: (
                float(m_dict[m]["encoder_bootstrap_interval"][0]),
                float(m_dict[m]["encoder_bootstrap_interval"][1]),
            )
            for m in measures
            if m in m_dict and "encoder_bootstrap_interval" in m_dict[m]
        }
        points.append(
            CapacityPoint(
                key=key,
                display_name=PRETTY_MODEL_NAMES.get(key, key),
                param_millions=float(meta["param_millions"]),
                top1=float(meta["top1"]),
                means=means,
                cis=cis,
            )
        )
    points.sort(key=lambda p: p.param_millions)
    return points, raw


def _format_capacity_xaxis(ax: plt.Axes, points: Sequence[CapacityPoint]) -> np.ndarray:
    xs = np.arange(len(points), dtype=float)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [f"{p.display_name}\n({p.param_millions:.1f}M | {p.top1:.1f}%)" for p in points],
        fontsize=8.5,
    )
    ax.set_xlim(-0.35, len(points) - 1 + 0.35)
    ax.set_xlabel("ResNet Depth Ladder (Parameters, ImageNet-1k Top-1 Accuracy)")
    return xs


def plot_capacity_delta(
    points: Sequence[CapacityPoint],
    measures: Sequence[str],
    out_dir: Path,
    slug: str,
    formats: Sequence[str] = ("png", "pdf"),
    title: str | None = "ResNet Capacity vs. Convergence (Relative to Baseline)",
) -> list[Path]:
    """Plot delta panel agreement (relative to smallest model) across all measures."""
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    xs = _format_capacity_xaxis(ax, points)

    ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.1, zorder=1)
    for m in measures:
        st = MEASURE_STYLES.get(m, {"label": m, "color": "#334155", "marker": "o"})
        ys = np.array([p.means[m] for p in points])
        deltas = ys - ys[0]
        ax.plot(
            xs,
            deltas,
            color=st["color"],
            marker=st["marker"],
            markersize=7.0,
            markeredgecolor="#0f172a",
            markeredgewidth=0.6,
            linewidth=2.0,
            label=st["label"],
            zorder=4,
        )

    ax.set_ylabel(rf"$\Delta$ Mean Panel Agreement vs. {points[0].display_name}")
    ax.grid(True, color="#e2e8f0", linestyle="-", linewidth=0.5, alpha=0.7, zorder=0)
    if title:
        ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=0.94,
    )

    fig.tight_layout()
    saved: list[Path] = []
    for ext in formats:
        p = out_dir / f"{slug}_delta.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def plot_capacity_absolute_group(
    points: Sequence[CapacityPoint],
    measures: Sequence[str],
    ylabel: str,
    out_dir: Path,
    filename_stem: str,
    formats: Sequence[str] = ("png", "pdf"),
    title: str | None = None,
) -> list[Path]:
    """Plot absolute panel agreement with 95% encoder bootstrap CI ribbons."""
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    xs = _format_capacity_xaxis(ax, points)

    for m in measures:
        st = MEASURE_STYLES.get(m, {"label": m, "color": "#334155", "marker": "o"})
        ys = np.array([p.means[m] for p in points])
        ax.plot(
            xs,
            ys,
            color=st["color"],
            marker=st["marker"],
            markersize=7.0,
            markeredgecolor="#0f172a",
            markeredgewidth=0.6,
            linewidth=2.0,
            label=f"{st['label']} (95% CI)",
            zorder=4,
        )
        if all(m in p.cis for p in points):
            lo = np.array([p.cis[m][0] for p in points])
            hi = np.array([p.cis[m][1] for p in points])
            ax.fill_between(xs, lo, hi, color=st["color"], alpha=0.14, zorder=2)

    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e2e8f0", linestyle="-", linewidth=0.5, alpha=0.7, zorder=0)
    if title:
        ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=0.94,
    )

    fig.tight_layout()
    saved: list[Path] = []
    for ext in formats:
        p = out_dir / f"{filename_stem}.{ext}"
        fig.savefig(p)
        saved.append(p)
    plt.close(fig)
    return saved


def generate_capacity_suite(
    record_path: Path,
    out_dir: Path,
    *,
    slug: str = "resnet_a1_capacity",
    formats: Sequence[str] = ("png", "pdf"),
    show_title: bool = True,
) -> dict[str, Any]:
    """Generate standalone capacity vs. convergence plots from a ResNet series JSON."""
    apply_serif_publication_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    measures = ("debiased_cka", "procrustes", "mutual_knn", "cknna")
    points, raw = load_capacity_series(record_path, measures=measures)

    outputs: list[Path] = []
    outputs.extend(
        plot_capacity_delta(
            points,
            measures,
            out_dir,
            slug,
            formats=formats,
            title="ResNet Capacity vs. Convergence — Fetal Planes" if show_title else None,
        )
    )
    outputs.extend(
        plot_capacity_absolute_group(
            points,
            ("debiased_cka", "procrustes"),
            "Mean Panel Agreement (Global Geometry)",
            out_dir,
            f"{slug}_global",
            formats=formats,
            title="Global Geometry Convergence vs. Capacity — Fetal Planes" if show_title else None,
        )
    )
    outputs.extend(
        plot_capacity_absolute_group(
            points,
            ("mutual_knn", "cknna"),
            "Mean Panel Agreement (Local Neighbourhood)",
            out_dir,
            f"{slug}_local",
            formats=formats,
            title="Local Neighbourhood Convergence vs. Capacity — Fetal Planes" if show_title else None,
        )
    )

    summary = {
        "input": str(record_path),
        "cohort": raw.get("cohort"),
        "models": [
            {
                "key": p.key,
                "display_name": p.display_name,
                "param_millions": p.param_millions,
                "top1": p.top1,
                "means": p.means,
                "cis": p.cis,
            }
            for p in points
        ],
        "files": [str(p) for p in outputs],
    }
    (out_dir / f"{slug}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
