# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Figures package — reads result JSON only, style in one place.

No computation. Every figure reads result JSONs produced by analyses and
renders them with the shared style. Adding a figure is one file here;
no analysis code changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---- Style (single source of truth) -----------------------------------------

# CVD-safe palette (validated: protan dE 24.7, tritan dE 32.7, normal 33.6)
PALETTE = {
    "image_fusion": "#eb6834",   # warm
    "tabular": "#2a78d6",        # cool
    "chance": "#666666",
    "grid": "#cccccc",
    "text": "#222222",
}

FONT_SIZE = 10
TICK_SIZE = 8
LINE_WIDTH = 1.5
MARKER_SIZE = 4

def apply_style(ax: plt.Axes) -> None:
    """Apply the paper style to an axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=TICK_SIZE, colors=PALETTE["text"])
    for spine in ax.spines.values():
        spine.set_color(PALETTE["text"])
        spine.set_linewidth(0.8)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.5, alpha=0.5)

def chance_line(ax: plt.Axes, value: float, label: str = "chance") -> None:
    """Draw a horizontal chance line with label."""
    ax.axhline(
        value, color=PALETTE["chance"], linestyle="--", linewidth=1, label=label
    )

def save_figure(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    """Save figure with tight layout."""
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---- JSON loading -----------------------------------------------------------

def load_result(path: Path) -> dict[str, Any]:
    """Load a result JSON, unwrapping the standard envelope when present."""
    raw = json.loads(path.read_text())
    if isinstance(raw, dict) and isinstance(raw.get("result"), dict):
        return raw["result"]
    return raw

def load_results(
    pattern: str, root: Path = Path("results")
) -> dict[str, dict]:
    """Load all result JSONs matching a glob pattern."""
    return {p.stem: load_result(p) for p in root.glob(pattern)}


# ---- Figure functions (one per figure in the paper) -------------------------

def figure_gcca_spectrum(results: dict, out: Path) -> None:
    """Figure 1: GCCA sharedness spectrum.

    Reads: results/gcca_spectrum.json
    Paper artefact: gcca_spectrum.pdf
    """
    data = results.get("gcca_spectrum", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    widths = data.get("widths", [])
    sharedness = data.get("sharedness", [])
    direction1 = data.get("direction1")
    crossings = data.get("crossings", {})

    ax.plot(
        widths,
        sharedness,
        color=PALETTE["image_fusion"],
        linewidth=LINE_WIDTH,
        marker="o",
        markersize=MARKER_SIZE,
    )
    if direction1 is not None:
        ax.axhline(
            direction1,
            color=PALETTE["chance"],
            linestyle="--",
            linewidth=1,
            label=f"direction-1 = {direction1:.4f}",
        )
    for label, val in crossings.items():
        ax.axvline(
            val,
            color=PALETTE["tabular"],
            linestyle=":",
            linewidth=1,
            label=f"{label}: {val}",
        )

    ax.set_xlabel("Shared subspace width", fontsize=FONT_SIZE)
    ax.set_ylabel("Sharedness", fontsize=FONT_SIZE)
    ax.set_title("GCCA Sharedness Spectrum", fontsize=FONT_SIZE)
    apply_style(ax)
    ax.legend(fontsize=TICK_SIZE, loc="lower right")
    save_figure(fig, out)


def figure_lattice_enrichment(results: dict, out: Path) -> None:
    """Figure 2: Lattice enrichment under restriction.

    Reads: results/lattice_enrichment.json
    Paper artefact: lattice_enrichment.pdf
    """
    data = results.get("lattice_enrichment", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    fractions = data.get("fractions", [])
    enrichment = data.get("enrichment", [])
    excluded = data.get("excluded_cells", 26)

    ax.plot(
        fractions,
        enrichment,
        color=PALETTE["image_fusion"],
        linewidth=LINE_WIDTH,
        marker="o",
        markersize=MARKER_SIZE,
    )
    ax.set_xlabel("Fraction of pool (f)", fontsize=FONT_SIZE)
    ax.set_ylabel("Enrichment (×)", fontsize=FONT_SIZE)
    ax.set_title(
        f"Lattice Enrichment (excluded {excluded} cells)", fontsize=FONT_SIZE
    )
    apply_style(ax)
    save_figure(fig, out)


def figure_knn_curves(results: dict, out: Path) -> None:
    """Figure 3: k = 1–50 curves for both neighbour measures.

    Reads: results/knn_curves.json
    Paper artefacts: knn_curves.pdf, knn_raw.pdf
    """
    data = results.get("knn_curves", {})
    if not data:
        return

    ks = data.get("k", [])
    mutual_knn = data.get("mutual_knn", [])
    chance = data.get("chance", [])

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(
        ks,
        mutual_knn,
        color=PALETTE["image_fusion"],
        linewidth=LINE_WIDTH,
        label="mutual k-NN",
    )
    ax.plot(
        ks,
        chance,
        color=PALETTE["chance"],
        linestyle="--",
        linewidth=1,
        label="chance k/(n-1)",
    )
    ax.set_xlabel("k", fontsize=FONT_SIZE)
    ax.set_ylabel("Mutual k-NN overlap", fontsize=FONT_SIZE)
    ax.set_title("Mutual k-NN vs k", fontsize=FONT_SIZE)
    apply_style(ax)
    ax.legend(fontsize=TICK_SIZE)
    save_figure(fig, out)


def figure_autoencoder_ladder(results: dict, out: Path) -> None:
    """Figure 4: Latent-dimension autoencoder ladder.

    Reads: results/autoencoder_ladder.json
    Paper artefact: autoencoder_ladder.pdf
    """
    data = results.get("autoencoder_ladder", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    dims = data.get("latent_dims", [])
    agreement = data.get("pairwise_agreement", [])
    inside_share = data.get("inside_share", [])
    null_lo = data.get("null_lo", [])
    null_hi = data.get("null_hi", [])

    ax.plot(
        dims,
        agreement,
        color=PALETTE["image_fusion"],
        linewidth=LINE_WIDTH,
        marker="o",
        markersize=MARKER_SIZE,
        label="pairwise agreement",
    )
    ax.fill_between(
        dims,
        null_lo,
        null_hi,
        color=PALETTE["chance"],
        alpha=0.2,
        label="rank-matched null",
    )
    ax.set_xlabel("Latent dimension", fontsize=FONT_SIZE)
    ax.set_ylabel("Agreement", fontsize=FONT_SIZE)
    ax.set_title("Autoencoder Latent-Dimension Ladder", fontsize=FONT_SIZE)
    apply_style(ax)
    ax.legend(fontsize=TICK_SIZE)
    save_figure(fig, out)


def figure_probe_capability(results: dict, out: Path) -> None:
    """Figure 5: Probe-capability axis and its collapse arms.

    Reads: results/probe_capability.json
    Paper artefact: probe_capability.pdf
    """
    data = results.get("probe_capability", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    encoders = data.get("encoders", [])
    window = data.get("window_spearman", [])
    cka = data.get("cka_spearman", [])

    x = np.arange(len(encoders))
    width = 0.35
    ax.bar(
        x - width / 2,
        window,
        width,
        color=PALETTE["image_fusion"],
        label="Window Spearman",
    )
    ax.bar(
        x + width / 2,
        cka,
        width,
        color=PALETTE["tabular"],
        label="CKA Spearman",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(encoders, rotation=45, ha="right", fontsize=TICK_SIZE)
    ax.set_ylabel("Spearman ρ", fontsize=FONT_SIZE)
    ax.set_title("Probe-Capability Axis Collapse", fontsize=FONT_SIZE)
    apply_style(ax)
    ax.legend(fontsize=TICK_SIZE)
    save_figure(fig, out)


def figure_parameter_tiers(results: dict, out: Path) -> None:
    """Figure 6: Parameter axis and capacity tiers.

    Reads: results/parameter_tiers.json
    Paper artefact: parameter_tiers.pdf
    """
    data = results.get("parameter_tiers", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    tiers = data.get("tiers", [])
    counts = data.get("counts", [])

    colors = [
        PALETTE["image_fusion"] if "image" in t.lower() else PALETTE["tabular"]
        for t in tiers
    ]
    ax.bar(tiers, counts, color=colors)
    ax.set_xlabel("Capacity tier", fontsize=FONT_SIZE)
    ax.set_ylabel("Number of encoders", fontsize=FONT_SIZE)
    ax.set_title("Parameter Axis and Capacity Tiers", fontsize=FONT_SIZE)
    apply_style(ax)
    save_figure(fig, out)


def figure_shared_subspace_ranking(results: dict, out: Path) -> None:
    """Figure 7: Shared-subspace content ranking + width sweep.

    Reads: results/shared_subspace_ranking.json
    Paper artefact: margins at width 37 and sweep
    """
    data = results.get("shared_subspace_ranking", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    widths = data.get("widths", [])
    margins = data.get("margins", [])

    ax.plot(
        widths,
        margins,
        color=PALETTE["image_fusion"],
        linewidth=LINE_WIDTH,
        marker="o",
        markersize=MARKER_SIZE,
    )
    ax.set_xlabel("Shared subspace width", fontsize=FONT_SIZE)
    ax.set_ylabel("Margin (content ranking)", fontsize=FONT_SIZE)
    ax.set_title("Shared-Subspace Content Ranking", fontsize=FONT_SIZE)
    apply_style(ax)
    save_figure(fig, out)


def figure_dtype_audit(results: dict, out: Path) -> None:
    """Figure 8: float16/float32 dtype audit.

    Reads: results/dtype_audit.json
    Paper artefact: dtype_audit.pdf
    """
    data = results.get("dtype_audit", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    measures = data.get("measures", [])
    median_shifts = data.get("median_shifts", [])
    max_shifts = data.get("max_shifts", [])

    x = np.arange(len(measures))
    width = 0.35
    ax.bar(
        x - width / 2,
        median_shifts,
        width,
        color=PALETTE["image_fusion"],
        label="median shift",
    )
    ax.bar(
        x + width / 2,
        max_shifts,
        width,
        color=PALETTE["tabular"],
        label="max shift",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(measures, rotation=45, ha="right", fontsize=TICK_SIZE)
    ax.set_ylabel("Shift", fontsize=FONT_SIZE)
    median_val = data.get("median_shift", 0)
    ax.set_title(
        f"float16/float32 Dtype Audit (median shift {median_val:.6f})",
        fontsize=FONT_SIZE,
    )
    apply_style(ax)
    ax.legend(fontsize=TICK_SIZE)
    save_figure(fig, out)


def figure_quantisation_ceilings(results: dict, out: Path) -> None:
    """Figure 9: Quantisation ceilings per native grid.

    Reads: results/quantisation_ceilings.json
    Paper artefact: quantisation_ceilings.pdf
    """
    data = results.get("quantisation_ceilings", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    grids = data.get("grids", [])
    ceilings = data.get("ceilings", [])

    ax.barh(grids, ceilings, color=PALETTE["image_fusion"])
    ax.set_xlabel("Ceiling accuracy", fontsize=FONT_SIZE)
    ax.set_ylabel("Native grid", fontsize=FONT_SIZE)
    ax.set_title("Quantisation Ceilings per Native Grid", fontsize=FONT_SIZE)
    apply_style(ax)
    save_figure(fig, out)


def figure_external_comparator(results: dict, out: Path) -> None:
    """Figure 10: External comparator at matched neighbourhood fraction.

    Reads: results/external_comparator.json
    Paper artefact: external_comparator.pdf
    """
    data = results.get("external_comparator", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    arms = data.get("arms", [])
    values = data.get("values", [])

    colors = [
        PALETTE["image_fusion"] if "trained" in a else PALETTE["tabular"]
        for a in arms
    ]
    ax.barh(arms, values, color=colors)
    ax.set_xlabel("Mutual k-NN at k=0.4% n", fontsize=FONT_SIZE)
    ax.set_title(
        "External Comparator at Matched Neighbourhood Fraction",
        fontsize=FONT_SIZE,
    )
    apply_style(ax)
    save_figure(fig, out)


def figure_permutation_null_calibration(results: dict, out: Path) -> None:
    """Figure 11: Permutation-null calibration of four measures.

    Reads: results/permutation_null_calibration.json
    Paper artefact: retention table
    """
    data = results.get("permutation_null_calibration", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    measures = data.get("measures", [])
    calibrated = data.get("calibrated", [])
    to_zero = data.get("to_zero", 0)

    ax.barh(measures, calibrated, color=PALETTE["image_fusion"])
    ax.set_xlabel("Calibrated retention (%)", fontsize=FONT_SIZE)
    d_n = data.get("d_n")
    title = "Permutation-Null Calibration"
    if d_n is not None:
        title += f" (d/n={d_n:.4f})"
    ax.set_title(title, fontsize=FONT_SIZE)
    apply_style(ax)
    save_figure(fig, out)


def figure_residual_objective_ordering(results: dict, out: Path) -> None:
    """Figure 12: Objective ordering of the residual, with leave-one-out.

    Reads: results/residual_objective_ordering.json
    Paper artefact: mean rank 14.25; p = 0.00119 / 0.00225
    """
    data = results.get("residual_objective_ordering", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    objectives = data.get("objectives", [])
    ranks = data.get("mean_ranks", [])

    ax.barh(objectives, ranks, color=PALETTE["image_fusion"])
    ax.set_xlabel("Mean rank", fontsize=FONT_SIZE)
    mean_rank = data.get("mean_rank")
    title = "Residual Objective Ordering"
    if mean_rank is not None:
        title += f" (mean rank {mean_rank:.2f})"
    ax.set_title(title, fontsize=FONT_SIZE)
    apply_style(ax)
    save_figure(fig, out)


def figure_conditional_permutation(results: dict, out: Path) -> None:
    """Figure 13: Conditional permutation holding segmentation fixed.

    Reads: results/conditional_permutation.json
    Paper artefact: p = 0.0828 / 0.0593 (withdrawal in limitations)
    """
    data = results.get("conditional_permutation", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    variants = data.get("variants", [])
    p_values = data.get("p_values", [])

    ax.barh(variants, p_values, color=PALETTE["tabular"])
    ax.axvline(0.05, color=PALETTE["chance"], linestyle="--", linewidth=1)
    ax.set_xlabel("p-value", fontsize=FONT_SIZE)
    ax.set_title("Conditional Permutation (Segmentation Fixed)", fontsize=FONT_SIZE)
    apply_style(ax)
    save_figure(fig, out)


def figure_slot_churn(results: dict, out: Path) -> None:
    """Figure 14: Slot-churn measurement (float16/float32).

    Reads: results/slot_churn.json
    Paper artefact: churn 11.97% mean / 94.39% max
    """
    data = results.get("slot_churn", {})
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    measures = data.get("measures", [])
    churn = data.get("churn_percent", [])

    ax.barh(measures, churn, color=PALETTE["tabular"])
    ax.set_xlabel("Slot churn (%)", fontsize=FONT_SIZE)
    mean_churn = data.get("mean_churn")
    max_churn = data.get("max_churn")
    title = "Slot Churn"
    if mean_churn is not None and max_churn is not None:
        title += f" (mean {mean_churn:.2f}% / max {max_churn:.2f}%)"
    ax.set_title(title, fontsize=FONT_SIZE)
    apply_style(ax)
    save_figure(fig, out)


# ---- Batch rendering --------------------------------------------------------

FIGURE_FUNCTIONS = {
    "gcca_spectrum": figure_gcca_spectrum,
    "lattice_enrichment": figure_lattice_enrichment,
    "knn_curves": figure_knn_curves,
    "autoencoder_ladder": figure_autoencoder_ladder,
    "probe_capability": figure_probe_capability,
    "parameter_tiers": figure_parameter_tiers,
    "shared_subspace_ranking": figure_shared_subspace_ranking,
    "dtype_audit": figure_dtype_audit,
    "quantisation_ceilings": figure_quantisation_ceilings,
    "external_comparator": figure_external_comparator,
    "permutation_null_calibration": figure_permutation_null_calibration,
    "residual_objective_ordering": figure_residual_objective_ordering,
    "conditional_permutation": figure_conditional_permutation,
    "slot_churn": figure_slot_churn,
}

def render_all(
    results_root: Path = Path("results"), out_dir: Path = Path("figures")
) -> None:
    """Render all figures from result JSONs."""
    results = load_results("*.json", results_root)
    for name, func in FIGURE_FUNCTIONS.items():
        try:
            func(results, out_dir / f"{name}.pdf")
            print(f"  rendered {name}.pdf")
        except Exception as e:
            print(f"  SKIP {name}: {e}")

from representation_analysis.figures.agreement_calibration import (
    AgreementCalibrationVisualizer,
)
from representation_analysis.figures.diagnostic_suite import BiometricPlotSuite
from representation_analysis.figures.model_geometry import (
    ModelGeometryVisualizer,
)
from representation_analysis.figures.shared_representations import (
    SharedRepresentationVisualizer,
)

__all__ = [
    "PALETTE",
    "FONT_SIZE",
    "TICK_SIZE",
    "LINE_WIDTH",
    "MARKER_SIZE",
    "apply_style",
    "chance_line",
    "save_figure",
    "load_result",
    "load_results",
    "render_all",
    "FIGURE_FUNCTIONS",
    "ModelGeometryVisualizer",
    "SharedRepresentationVisualizer",
    "AgreementCalibrationVisualizer",
    "BiometricPlotSuite",
]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Render all paper figures from result JSONs."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="Results directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures"),
        help="Output directory",
    )
    args = parser.parse_args()
    render_all(args.results, args.out)

