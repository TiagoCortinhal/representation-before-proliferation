#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Generate 18-model trained manifold figures (DISTATIS consensus, 4-panel rank-monotonic
MDS + MSTs, and 4-panel Shepard diagrams) using raw Procrustes matrices from
panel18_20261115/p18_procrustes_summary.json."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

from representation_analysis.biometrics.geometry import manifold_plots
from representation_analysis.biometrics.geometry.manifold_plots import (
    CohortSpec,
    generate_manifold_suite,
)
from representation_analysis.config import pair_sets

ROOT = Path(os.environ.get("REFACTOR_ROOT", Path(__file__).resolve().parents[1]))
PAPER18_DIR = ROOT / "results" / "paper18"
OUT_DIR = ROOT / "results" / "figures" / "cross_cohort_manifold"

COHORT_SPECS: list[dict[str, Any]] = [
    {"slug": "fp", "title": "FETAL PLANES", "p18_key": "FETAL_PLANES", "n_rows": 1062, "n_patients": 1062},
    {"slug": "ucl", "title": "UCL", "p18_key": "UCL", "n_rows": 424, "n_patients": 51},
    {"slug": "hc18", "title": "HC18", "p18_key": "HC18", "n_rows": 806, "n_patients": 806},
    {"slug": "afr", "title": "African", "p18_key": "AFRICAN", "n_rows": 340, "n_patients": 116},
]


def _install_non_overlapping_label_placer(legend_avoid_consensus: bool = True) -> None:
    """Replace _place_labels_repelled with a deterministic box-aware placer."""

    def _smart_place(
        ax: plt.Axes,
        coords: np.ndarray,
        encoders: Sequence[str],
        fontsize: float = 7.2,
        marker_size: float = 42.0,
        init_frac: float = 0.085,
        edge_pairs: Sequence[tuple[int, int]] = (),
        panel_key: str = "consensus",
    ) -> None:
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

        # Obstacles: all point discs + bottom-left diagnostics text + consensus legend
        placed_boxes: list[tuple[float, float, float, float]] = []
        if panel_key == "consensus" and legend_avoid_consensus:
            # Legend is shifted left (bbox_to_anchor=(0.44, 0.985)) to clear SonoCLIP on the right
            placed_boxes.append((0.17 * ax_w_pt, 0.76 * ax_h_pt, 0.72 * ax_w_pt, 0.99 * ax_h_pt))
        else:
            # Stress/trust/cont text at bottom-left of 4-panel maps
            placed_boxes.append((0.01 * ax_w_pt, 0.01 * ax_h_pt, 0.68 * ax_w_pt, 0.11 * ax_h_pt))

        pt_r = 6.5
        char_w = fontsize * 0.65
        text_h = fontsize * 1.35

        # Sort points from most crowded to least crowded so tight clusters resolve cleanly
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
                    lx = px + dx
                    ly = py + dy
                    bx0 = lx if ha == "left" else (lx - tw if ha == "right" else lx - tw / 2.0)
                    bx1 = bx0 + tw
                    by0 = ly if va == "bottom" else (ly - th if va == "top" else ly - th / 2.0)
                    by1 = by0 + th

                    # Penalty for leaving axes
                    pen = 0.0
                    margin = 3.0
                    if bx0 < margin or bx1 > ax_w_pt - margin or by0 < margin or by1 > ax_h_pt - margin:
                        pen += 1e5

                    # Penalty for overlapping any point or leader line passing near another point
                    seg_len2 = dx * dx + dy * dy + 1e-9
                    for j in range(len(pts_pt)):
                        qx, qy = float(pts_pt[j, 0]), float(pts_pt[j, 1])
                        cx = min(max(qx, bx0 - pt_r), bx1 + pt_r)
                        cy = min(max(qy, by0 - pt_r), by1 + pt_r)
                        if qx >= bx0 - pt_r and qx <= bx1 + pt_r and qy >= by0 - pt_r and qy <= by1 + pt_r:
                            pen += 5000.0 + max(0.0, 8.0 - float(np.hypot(qx - cx, qy - cy))) * 100.0
                        if j != idx:
                            t = min(max(((qx - px) * dx + (qy - py) * dy) / seg_len2, 0.0), 1.0)
                            d_seg = float(np.hypot(qx - (px + t * dx), qy - (py + t * dy)))
                            if d_seg < 5.0:
                                pen += 600.0 * (5.0 - d_seg)

                    # Penalty for overlapping already placed boxes / legend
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
            dx_pt = lx - px
            dy_pt = ly - py
            ax.annotate(
                label,
                xy=(float(coords[idx, 0]), float(coords[idx, 1])),
                xytext=(dx_pt, dy_pt),
                textcoords="offset points",
                fontsize=fontsize,
                color="#0f172a",
                ha=ha,
                va=va,
                arrowprops=dict(arrowstyle="-", color="#475569", lw=0.45, shrinkA=0, shrinkB=2.5),
                zorder=6,
            )

    manifold_plots._place_labels_repelled = _smart_place


def main() -> int:
    t0 = time.time()
    pairwise_dir = OUT_DIR / "pairwise"
    pairwise_dir.mkdir(parents=True, exist_ok=True)
    cohorts: list[CohortSpec] = []
    models18: list[str] = []
    for spec in COHORT_SPECS:
        src_path = PAPER18_DIR / f"p18_pair_matrices_wholeview_{spec['p18_key']}.json"
        rec = json.loads(src_path.read_text())
        if not models18:
            models18 = list(rec["models"])
        mat = np.asarray(rec["matrices"]["procrustes"]["raw"], dtype=float)
        pairs: dict[str, float] = {}
        for i in range(len(models18)):
            for j in range(i + 1, len(models18)):
                pairs[f"{models18[i]}__{models18[j]}"] = float(mat[i, j])
        p_json = pairwise_dir / f"trained18_{spec['slug']}.json"
        p_json.write_text(
            json.dumps(
                {
                    "cohort": spec["p18_key"],
                    "title": spec["title"],
                    "n_rows": spec["n_rows"],
                    "n_patients": spec["n_patients"],
                    "value_kind": "raw_procrustes",
                    "source": str(src_path),
                    "models": models18,
                    "realised": {"cache": str(src_path), "rows_loaded": spec["n_rows"]},
                    "pairs": {"procrustes": pairs},
                },
                indent=2,
            )
            + "\n"
        )
        cohorts.append(CohortSpec(slug=spec["slug"], title=spec["title"], path=p_json))

    # Add PanEcho and SonoCLIP metadata + multi-task supervised objective
    orig_colors = dict(manifold_plots.TASK_COLORS)
    orig_obj_labels = dict(manifold_plots.OBJECTIVE_LABELS)
    orig_task_legend = list(manifold_plots.TASK_LEGEND_ITEMS)
    orig_shape_legend = list(manifold_plots.SHAPE_LEGEND_ITEMS)
    orig_meta = dict(manifold_plots.MODEL_TASK_AND_DOMAIN)
    orig_panel = pair_sets.PANEL
    orig_placer = manifold_plots._place_labels_repelled
    orig_save = manifold_plots._save_figure_pdf_and_png

    def _save_with_shifted_legend(
        fig: plt.Figure,
        out_dir: Path,
        stem: str,
        formats: Sequence[str] = ("png", "pdf"),
        png_dpi: int = 600,
    ) -> list[Path]:
        if stem.startswith("consensus_distatis_"):
            for ax in fig.axes:
                leg = ax.get_legend()
                if leg is not None:
                    leg.set_bbox_to_anchor((0.44, 0.985))
        elif stem.startswith("cohort_maps_4panel_"):
            fig_w, fig_h = fig.get_size_inches()
            extra_h = 0.22
            new_h = float(fig_h) + extra_h
            fig.set_size_inches(float(fig_w), new_h)
            sp = fig.subplotpars
            top_in = (1.0 - sp.top) * float(fig_h)
            bot_in = sp.bottom * float(fig_h)
            fig.subplots_adjust(
                top=1.0 - top_in / new_h,
                bottom=bot_in / new_h,
                hspace=0.24,
            )
        return orig_save(fig, out_dir, stem, formats=formats, png_dpi=png_dpi)

    try:
        manifold_plots.TASK_COLORS["multi-task-supervised"] = "#db2777"
        manifold_plots.OBJECTIVE_LABELS["multi-task-supervised"] = "multi-task supervised"
        manifold_plots.MODEL_TASK_AND_DOMAIN["PanEcho"] = ("multi-task-supervised", "^")
        manifold_plots.MODEL_TASK_AND_DOMAIN["SonoCLIP"] = ("language-image", "s")
        manifold_plots.TASK_LEGEND_ITEMS[:] = [
            *orig_task_legend,
            ("multi-task-supervised", "multi-task supervised"),
        ]
        pair_sets.PANEL = tuple(models18)
        _install_non_overlapping_label_placer(legend_avoid_consensus=True)
        manifold_plots._save_figure_pdf_and_png = _save_with_shifted_legend

        summary = generate_manifold_suite(
            cohorts,
            OUT_DIR,
            measure="procrustes",
            encoders=models18,
            formats=("png", "pdf"),
            seed=0,
        )
        # Ensure n_images and source are explicitly recorded in summary
        for row, spec in zip(summary["cohorts"], COHORT_SPECS):
            row["n_images"] = spec["n_rows"]
            row["n_patients"] = spec["n_patients"]
        summary["value_kind"] = "raw_procrustes"
        summary["source_matrices"] = str(PAPER18_DIR / "p18_pair_matrices_wholeview_*.json")
        (OUT_DIR / "manifold_suite_procrustes_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )

        print("=== 18-model Trained (raw Procrustes) ===")
        for row in summary["cohorts"]:
            print(
                f"  {row['slug']:4s}: n={row['n_images']:4d}, stress_1={row['stress_1']:.4f}, "
                f"trust={row['trustworthiness_k5']:.3f}, cont={row['continuity_k5']:.3f}"
            )
        print("  Common clades:", summary["common_cohort_clades"])
        print("  DISTATIS weights:", summary["distatis_weights"])
        print(f"Done in {time.time() - t0:.2f}s")
    finally:
        manifold_plots.TASK_COLORS.clear()
        manifold_plots.TASK_COLORS.update(orig_colors)
        manifold_plots.OBJECTIVE_LABELS.clear()
        manifold_plots.OBJECTIVE_LABELS.update(orig_obj_labels)
        manifold_plots.TASK_LEGEND_ITEMS[:] = orig_task_legend
        manifold_plots.SHAPE_LEGEND_ITEMS[:] = orig_shape_legend
        manifold_plots.MODEL_TASK_AND_DOMAIN.clear()
        manifold_plots.MODEL_TASK_AND_DOMAIN.update(orig_meta)
        pair_sets.PANEL = orig_panel
        manifold_plots._place_labels_repelled = orig_placer
        manifold_plots._save_figure_pdf_and_png = orig_save

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
