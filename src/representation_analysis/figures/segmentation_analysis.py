# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Segmentation-focused representation analysis figures.

Renders four publication-ready figures for ultrasound segmentation:
1. Shared subspace vs. residual head-mask probing (Dice & IoU across 16 encoders).
2. HC18 vs. Fetal Planes patch-level representation alignment matrices (CKA).
3. Clinical biometry measurement correctness vs. representation agreement shift.
4. Qualitative anatomical patch overlays (DINOv2 vs. FetalCLIP vs. SAM).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .model_geometry import ModelGeometryVisualizer

# Typography and styling conforming to repository standards
FONT_SIZE = 10
TITLE_SIZE = 11
TICK_SIZE = 8.5
LABEL_SIZE = 9.5
LINE_WIDTH = 1.4

OBJECTIVE_COLORS = {
    "segmentation": "#059669",             # Emerald green
    "self-distillation": "#2563eb",        # Royal blue
    "language-image": "#7c3aed",           # Purple
    "supervised-classification": "#dc2626",# Crimson red
    "masked-image": "#d97706",             # Amber
    "denoising": "#0891b2",                # Cyan / teal
}

PALETTE = {
    "shared": "#eb6834",      # Warm primary
    "residual": "#2a78d6",    # Cool secondary
    "twin": "#9ca3af",        # Neutral grey
    "correct": "#10b981",     # Soft green
    "erroneous": "#ef4444",   # Soft red
    "chance": "#666666",      # Grey dashed
    "grid": "#e5e7eb",
    "text": "#1f2937",
}


def apply_axes_style(ax: plt.Axes) -> None:
    """Apply unified publication styling to an axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=TICK_SIZE, colors=PALETTE["text"])
    for spine in ax.spines.values():
        spine.set_color(PALETTE["text"])
        spine.set_linewidth(0.8)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.5, alpha=0.6, zorder=0)


def save_plot(fig: plt.Figure, out_pdf: Path, out_png: Path | None = None) -> None:
    """Save figure with tight layout to both PDF and PNG at 300 DPI."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_segmentation_probing(
    fp_path: Path,
    hc_path: Path,
    out_pdf: Path,
    out_png: Path | None = None,
) -> None:
    """Figure 1: Shared Subspace vs. Residual Head-Mask Decodability (Dice)."""
    fp_data = json.loads(fp_path.read_text())
    hc_data = json.loads(hc_path.read_text())

    fp_res = fp_data["results"]
    hc_res = hc_data["results"]

    # Filter out twin entries from primary encoder list
    encoders = [
        k for k, v in fp_res.items()
        if not v.get("is_twin", False)
    ]
    # Group encoders by objective
    objectives = {k: fp_res[k].get("objective", "other") for k in encoders}
    sorted_encoders = sorted(
        encoders,
        key=lambda e: (objectives[e], fp_res[e]["inside"]["dice_mean"]),
        reverse=True,
    )

    y_pos = np.arange(len(sorted_encoders))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), sharey=True)

    datasets = [
        ("Fetal Planes Brain Mask (2,677 frames)", fp_res, axes[0]),
        ("HC18 Head Circumference Mask (999 frames)", hc_res, axes[1]),
    ]

    for title, res_dict, ax in datasets:
        inside_dice = [res_dict[e]["inside"]["dice_mean"] for e in sorted_encoders]
        res_dice = [res_dict[e]["residual"]["dice_mean"] for e in sorted_encoders]
        inside_sd = [res_dict[e]["inside"]["dice_sd"] for e in sorted_encoders]
        res_sd = [res_dict[e]["residual"]["dice_sd"] for e in sorted_encoders]

        # Draw connecting line (dumbbell)
        for y, i_val, r_val in zip(y_pos, inside_dice, res_dice):
            color = "#10b981" if i_val >= r_val else "#6366f1"
            ax.plot([r_val, i_val], [y, y], color=color, linewidth=1.8, zorder=2)

        # Plot residual points
        ax.errorbar(
            res_dice,
            y_pos,
            xerr=res_sd,
            fmt="o",
            color=PALETTE["residual"],
            markersize=6,
            label="Residual (37 matched dirs)",
            zorder=3,
        )

        # Plot inside points
        ax.errorbar(
            inside_dice,
            y_pos,
            xerr=inside_sd,
            fmt="s",
            color=PALETTE["shared"],
            markersize=6,
            label="Shared Subspace (37 LOO dirs)",
            zorder=4,
        )

        ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold", pad=10)
        ax.set_xlabel("Test Set Mean Dice Score", fontsize=LABEL_SIZE)
        apply_axes_style(ax)

    axes[0].set_yticks(y_pos)
    labels = []
    for e in sorted_encoders:
        obj = objectives[e]
        labels.append(f"{e} ({obj[:4]})")
    axes[0].set_yticklabels(labels, fontsize=TICK_SIZE)

    # Highlight objective blocks with marginal indicator bars
    for y, e in zip(y_pos, sorted_encoders):
        obj_color = OBJECTIVE_COLORS.get(objectives[e], "#6b7280")
        axes[0].plot(
            [-0.04, -0.04], [y - 0.35, y + 0.35],
            color=obj_color, linewidth=4, transform=axes[0].get_yaxis_transform(),
            clip_on=False,
        )

    axes[0].legend(loc="lower right", framealpha=0.9, fontsize=TICK_SIZE)
    save_plot(fig, out_pdf, out_png)


def plot_patch_alignment_matrices(
    fp_path: Path,
    hc_path: Path,
    out_pdf: Path,
    out_png: Path | None = None,
) -> None:
    """Figure 2: HC18 vs. Fetal Planes Patch Representation Alignment (CKA)."""
    fp_data = json.loads(fp_path.read_text())
    hc_data = json.loads(hc_path.read_text())

    encoders = hc_data["encoder_order"]
    n_enc = len(encoders)

    def build_matrix(data_dict: dict) -> np.ndarray:
        pairs = data_dict["measures"]["debiased_cka"]["per_pair"]
        m = np.ones((n_enc, n_enc), dtype=float)
        for i, e1 in enumerate(encoders):
            for j, e2 in enumerate(encoders):
                if i == j:
                    continue
                k1 = f"{e1}|{e2}"
                k2 = f"{e2}|{e1}"
                v = pairs.get(k1, pairs.get(k2))
                if v is not None:
                    m[i, j] = v
        return m

    m_hc = build_matrix(hc_data)
    m_fp = build_matrix(fp_data)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.0))

    cmap = plt.cm.magma
    vmin, vmax = 0.15, 0.75

    im0 = axes[0].imshow(m_hc, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0].set_title(
        "HC18 Benchmark (17,994 Patches, 999 Frames)\n"
        "Mean CKA = 0.4488 (95% CI: 0.388-0.516)",
        fontsize=TITLE_SIZE, fontweight="bold", pad=8,
    )

    im1 = axes[1].imshow(m_fp, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title(
        "Fetal Planes (20,000 Patches, Standardised)\n"
        "Mean CKA = 0.3802 (95% CI: 0.324-0.443)",
        fontsize=TITLE_SIZE, fontweight="bold", pad=8,
    )

    # Annotate high-agreement segmentation pair MedSAM-UltraSAM
    i_med = encoders.index("MedSAM")
    i_ult = encoders.index("UltraSAM")
    axes[0].scatter(
        [i_ult, i_med], [i_med, i_ult],
        s=80, facecolors="none", edgecolors="#22c55e", linewidth=2.0, zorder=5,
    )

    for ax in axes:
        ax.set_xticks(range(n_enc))
        ax.set_yticks(range(n_enc))
        ax.set_xticklabels(encoders, rotation=45, ha="right", fontsize=TICK_SIZE)
        ax.set_yticklabels(encoders, fontsize=TICK_SIZE)
        for spine in ax.spines.values():
            spine.set_color("#6b7280")
            spine.set_linewidth(0.8)

    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.78, pad=0.03)
    cbar.set_label(
        "Debiased Centered Kernel Alignment (CKA)", fontsize=LABEL_SIZE
    )
    cbar.ax.tick_params(labelsize=TICK_SIZE)

    save_plot(fig, out_pdf, out_png)


def plot_biometric_correctness_shift(
    corr_path: Path,
    out_pdf: Path,
    out_png: Path | None = None,
) -> None:
    """Figure 3: Representation Alignment by Clinical Biometric Correctness."""
    corr_data = json.loads(corr_path.read_text())
    per_m = corr_data["per_measure"]

    measures = ["debiased_cka", "procrustes", "mutual_knn", "cknna"]
    display_names = [
        "Debiased CKA\n(feature geometry)",
        "Procrustes Distance\n(subspace shape)",
        "Mutual k-NN (k=77)\n(neighbourhood topology)",
        "CKNNA (k=77)\n(continuous affinity)",
    ]

    all_corr_vals = [per_m[m]["all_correct_mean"] for m in measures]
    some_wrong_vals = [per_m[m]["some_wrong_mean"] for m in measures]
    diffs = [per_m[m]["difference_all_correct_minus_some_wrong"] for m in measures]
    ci_lows = [
        per_m[m]["difference_ci95_encoder_bootstrap"]["interval"][0]
        for m in measures
    ]
    ci_highs = [
        per_m[m]["difference_ci95_encoder_bootstrap"]["interval"][1]
        for m in measures
    ]

    fig, (ax_main, ax_diff) = plt.subplots(
        1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.4, 1.0]}
    )

    x = np.arange(len(measures))
    width = 0.35

    ax_main.bar(
        x - width / 2, all_corr_vals, width,
        label="All Biometrics Clinically Correct (n=3,869)",
        color=PALETTE["correct"], alpha=0.9, edgecolor="none", zorder=3,
    )
    ax_main.bar(
        x + width / 2, some_wrong_vals, width,
        label="Some Biometrics Erroneous (n=763)",
        color=PALETTE["erroneous"], alpha=0.9, edgecolor="none", zorder=3,
    )

    ax_main.set_xticks(x)
    ax_main.set_xticklabels(display_names, fontsize=TICK_SIZE)
    ax_main.set_ylabel("Representation Agreement Score", fontsize=LABEL_SIZE)
    ax_main.set_title(
        "Cross-Encoder Agreement by Clinical Validity",
        fontsize=TITLE_SIZE, fontweight="bold", pad=8,
    )
    ax_main.legend(loc="upper right", framealpha=0.95, fontsize=TICK_SIZE)
    apply_axes_style(ax_main)

    # Panel B: Difference with 95% bootstrap confidence interval
    err_low = [d - cl for d, cl in zip(diffs, ci_lows)]
    err_high = [ch - d for d, ch in zip(diffs, ci_highs)]
    yerr = np.array([err_low, err_high])

    ax_diff.errorbar(
        x, diffs, yerr=yerr, fmt="o",
        color="#1f2937", ecolor="#dc2626", elinewidth=2.2, capsize=4,
        markersize=6, zorder=3,
    )
    ax_diff.axhline(0, color=PALETTE["chance"], linestyle="--", linewidth=1.0)
    ax_diff.set_xticks(x)
    ax_diff.set_xticklabels([m[:6] for m in measures], fontsize=TICK_SIZE)
    ax_diff.set_ylabel(
        r"$\Delta$ (Correct - Erroneous, 95% CI)", fontsize=LABEL_SIZE
    )
    ax_diff.set_title(
        "Agreement Degradation on Clinical Errors",
        fontsize=TITLE_SIZE, fontweight="bold", pad=8,
    )
    apply_axes_style(ax_diff)

    save_plot(fig, out_pdf, out_png)


def plot_anatomical_patch_overlays(
    overlays_dir: Path,
    out_pdf: Path,
    out_png: Path | None = None,
) -> None:
    """Figure 4: Spatial Token Activation Overlays on Anatomical Planes."""
    # Representative brain plane cases with distinct features
    patients = [
        ("Patient00966_Plane3_1_of_2", "Patient 00966 (Trans-ventricular)"),
        ("Patient01241_Plane3_2_of_2", "Patient 01241 (Trans-thalamic)"),
        ("Patient01792_Plane3_1_of_1", "Patient 01792 (Trans-cerebellar)"),
    ]

    models = [
        ("SAM", "SAM (Promptable Segmentation, Longest-Edge Pad)"),
        ("DINOv2", "DINOv2 (Self-Supervised, Stretch)"),
        ("FetalCLIP", "FetalCLIP (Contrastive Vision-Lang, Crop)"),
    ]

    fig, axes = plt.subplots(
        len(patients), len(models), figsize=(12.0, 8.5)
    )

    for i, (pat_id, pat_label) in enumerate(patients):
        for j, (model_prefix, model_label) in enumerate(models):
            ax = axes[i, j]
            # Match file pattern
            pattern = f"{model_prefix}__*__{pat_id}__w3.png"
            matches = list(overlays_dir.glob(pattern))
            if matches:
                im = Image.open(matches[0])
                ax.imshow(im)
            else:
                ax.text(
                    0.5, 0.5, "Image not found",
                    ha="center", va="center", transform=ax.transAxes,
                )

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#9ca3af")
                spine.set_linewidth(0.8)

            if i == 0:
                ax.set_title(
                    model_label.split(" (")[0],
                    fontsize=TITLE_SIZE, fontweight="bold", pad=6,
                )
            if j == 0:
                ax.set_ylabel(
                    pat_label,
                    fontsize=LABEL_SIZE, fontweight="bold", labelpad=8,
                )

    save_plot(fig, out_pdf, out_png)


def plot_patch_monotonic_mds_and_shepard(
    patch_path: Path,
    measure_key: str,
    slug: str,
    label: str,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Plot rank-monotonic 2D MDS model map and paired Shepard diagram."""
    data = json.loads(patch_path.read_text())
    encs = data["encoder_order"]
    pairs = data["measures"][measure_key]["per_pair"]

    sim = [[1.0] * len(encs) for _ in range(len(encs))]
    for i, e1 in enumerate(encs):
        for j, e2 in enumerate(encs):
            if i != j:
                k = f"{e1}|{e2}" if f"{e1}|{e2}" in pairs else f"{e2}|{e1}"
                sim[i][j] = pairs[k]

    rec = {
        "measures": {
            measure_key: {
                "encoder_order": encs,
                "matrix_16x16": sim,
            }
        }
    }

    geom = ModelGeometryVisualizer()
    map_path = out_dir / f"{slug}_rank_monotonic_model_map.png"
    shep_path = out_dir / f"{slug}_shepard_diagram.png"

    coords, _ = geom.plot_agreement_measure_model_map(
        rec,
        measure_key=measure_key,
        output_path=map_path,
        measure_title=f"Rank-Monotonic 2D Model Map & MST ({label})",
    )
    geom.plot_agreement_measure_shepard(
        rec,
        measure_key=measure_key,
        output_path=shep_path,
        measure_title=f"Shepard Diagram: Rank-Monotonic Fit ({label})",
        rank_coordinates=coords,
    )
    return map_path, shep_path


def render_all_segmentation_figures(
    results_dir: Path = Path("results"),
    out_dir: Path = Path("results/figures/segmentation"),
) -> dict[str, Path]:
    """Batch render all four segmentation analysis figures."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fp_probe = results_dir / "capability_probing" / "mask_probe_grid7.json"
    hc_probe = results_dir / "capability_probing" / "hc18_probe_grid7.json"
    hc_patch = results_dir / "patch_alignment" / "item17_patch_HC18.json"
    fp_patch = results_dir / "patch_alignment" / "item17_patch_FP.json"
    corr_file = results_dir / "clinical_correctness" / "item17_by_correctness_k77.json"
    overlays_dir = results_dir / "patch_alignment" / "overlays_w3"

    rendered = {}

    if fp_probe.exists() and hc_probe.exists():
        pdf1 = out_dir / "fig1_segmentation_probing_shared_vs_residual.pdf"
        png1 = out_dir / "fig1_segmentation_probing_shared_vs_residual.png"
        plot_segmentation_probing(fp_probe, hc_probe, pdf1, png1)
        rendered["fig1"] = png1

    if hc_patch.exists() and fp_patch.exists():
        pdf2 = out_dir / "fig2_hc18_vs_fp_patch_alignment_matrices.pdf"
        png2 = out_dir / "fig2_hc18_vs_fp_patch_alignment_matrices.png"
        plot_patch_alignment_matrices(fp_patch, hc_patch, pdf2, png2)
        rendered["fig2"] = png2

    if corr_file.exists():
        pdf3 = out_dir / "fig3_biometric_correctness_alignment_shift.pdf"
        png3 = out_dir / "fig3_biometric_correctness_alignment_shift.png"
        plot_biometric_correctness_shift(corr_file, pdf3, png3)
        rendered["fig3"] = png3

    if overlays_dir.exists():
        pdf4 = out_dir / "fig4_anatomical_patch_overlays.pdf"
        png4 = out_dir / "fig4_anatomical_patch_overlays.png"
        plot_anatomical_patch_overlays(overlays_dir, pdf4, png4)
        rendered["fig4"] = png4

    if hc_patch.exists():
        m_hc, s_hc = plot_patch_monotonic_mds_and_shepard(
            hc_patch,
            "debiased_cka",
            "hc18_patch_cka",
            "HC18 Patch Debiased CKA",
            out_dir,
        )
        rendered["hc18_patch_map"] = m_hc
        rendered["hc18_patch_shep"] = s_hc

    if fp_patch.exists():
        m_fp, s_fp = plot_patch_monotonic_mds_and_shepard(
            fp_patch,
            "debiased_cka",
            "fp_patch_cka",
            "Fetal Planes Patch Debiased CKA",
            out_dir,
        )
        rendered["fp_patch_map"] = m_fp
        rendered["fp_patch_shep"] = s_fp

    return rendered
