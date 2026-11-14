# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Diagnostic 7x7 grid coverage overlay rendering."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..capacity.resnet_series import PANEL_ENCODERS
from .alignment import PatchGridAligner


class PatchOverlayRenderer:
    """Renders 7x7 spatial coverage and kept-position overlays on frames."""

    def __init__(
        self,
        aligner: PatchGridAligner | None = None,
        panel_encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.aligner = aligner or PatchGridAligner(
            panel_encoders=panel_encoders
        )
        self.panel_encoders = panel_encoders

    @property
    def grid_size(self) -> int:
        """Grid resolution per axis."""
        return self.aligner.grid_size

    def representative_encoders(self) -> dict[str, str]:
        """Select one representative encoder for each spatial transform class."""
        reps: dict[str, str] = {}
        for name in self.panel_encoders:
            kind = self.aligner.encoder_transform_kind(name)
            reps.setdefault(kind, name)
        return reps

    def draw_binary_overlay(
        self,
        image_path: str | Path,
        encoder_name: str,
        transform_kind: str,
        out_dir: str | Path,
    ) -> dict[str, Any]:
        """Shade covered cells green and hatch excluded cells red on one frame."""
        g = self.grid_size
        img = Image.open(image_path).convert("RGB")
        width, height = img.size
        cov = self.aligner.covered_positions_centre(
            transform_kind, float(width), float(height)
        )
        overlay = img.copy()
        draw = ImageDraw.Draw(overlay, "RGBA")
        cw, ch = width / g, height / g

        for i in range(g):
            for j in range(g):
                x0, y0, x1, y1 = j * cw, i * ch, (j + 1) * cw, (i + 1) * ch
                if cov[i, j]:
                    draw.rectangle([x0, y0, x1, y1], fill=(0, 200, 0, 60))
                else:
                    draw.rectangle([x0, y0, x1, y1], fill=(220, 0, 0, 90))
                    draw.line([x0, y0, x1, y1], fill=(220, 0, 0, 160), width=2)
                    draw.line([x0, y1, x1, y0], fill=(220, 0, 0, 160), width=2)

        for idx in range(g + 1):
            draw.line(
                [idx * cw, 0, idx * cw, height],
                fill=(255, 255, 255, 180),
                width=1,
            )
            draw.line(
                [0, idx * ch, width, idx * ch],
                fill=(255, 255, 255, 180),
                width=1,
            )

        stem = Path(image_path).stem
        out_file = (
            Path(out_dir) / f"{encoder_name}__{transform_kind}__{stem}.png"
        )
        overlay.save(out_file)
        return {
            "encoder": encoder_name,
            "kind": transform_kind,
            "frame": Path(image_path).name,
            "W": width,
            "H": height,
            "covered_cells": int(cov.sum()),
            "png": str(out_file),
        }

    def draw_coverage_fraction_overlay(
        self,
        image_path: str | Path,
        encoder_name: str,
        transform_kind: str,
        cell_fractions: list[list[float]],
        kept_positions: list[tuple[int, int]],
        out_dir: str | Path,
    ) -> dict[str, Any]:
        """Shade each 7x7 cell by mean coverage fraction and outline kept cells."""
        g = self.grid_size
        img = Image.open(image_path).convert("RGB")
        width, height = img.size
        overlay = img.copy()
        draw = ImageDraw.Draw(overlay, "RGBA")
        cw, ch = width / g, height / g

        for i in range(g):
            for j in range(g):
                frac = float(cell_fractions[i][j])
                x0, y0, x1, y1 = j * cw, i * ch, (j + 1) * cw, (i + 1) * ch
                alpha = 40 + int(70 * (1.0 - frac)) if frac < 1.0 else 60
                draw.rectangle(
                    [x0, y0, x1, y1],
                    fill=(int(220 * (1.0 - frac)), int(200 * frac), 0, alpha),
                )

        for idx in range(g + 1):
            draw.line(
                [idx * cw, 0, idx * cw, height],
                fill=(255, 255, 255, 150),
                width=1,
            )
            draw.line(
                [0, idx * ch, width, idx * ch],
                fill=(255, 255, 255, 150),
                width=1,
            )

        for i, j in kept_positions:
            draw.rectangle(
                [j * cw, i * ch, (j + 1) * cw, (i + 1) * ch],
                outline=(0, 120, 255, 255),
                width=3,
            )

        stem = Path(image_path).stem
        out_file = (
            Path(out_dir)
            / f"{encoder_name}__{transform_kind}__{stem}__coverage.png"
        )
        overlay.save(out_file)
        return {
            "encoder": encoder_name,
            "kind": transform_kind,
            "frame": Path(image_path).name,
            "W": width,
            "H": height,
            "png": str(out_file),
        }

    def render_coverage_suite(
        self,
        patch_record_path: str | Path,
        image_paths: list[str | Path],
        out_dir: str | Path,
        n_frames: int = 5,
    ) -> dict[str, Any]:
        """Render coverage overlays across representative encoders and frames."""
        rec = json.loads(Path(patch_record_path).read_text())
        cov = rec.get("coverage_summary", rec.get("coverage_w3", {}))
        kept = [tuple(p) for p in cov["kept_positions_row_col"]]
        fractions = cov["per_encoder_mean_cov_fraction"]

        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        indices = np.linspace(0, len(image_paths) - 1, n_frames).astype(int)
        selected_frames = [image_paths[i] for i in indices]

        rows: list[dict[str, Any]] = []
        for kind, name in self.representative_encoders().items():
            for frame_path in selected_frames:
                rows.append(
                    self.draw_coverage_fraction_overlay(
                        frame_path,
                        name,
                        kind,
                        fractions[name],
                        kept,
                        out_root,
                    )
                )

        manifest: dict[str, Any] = {
            "analysis": "patch_coverage_overlays",
            "source_record": str(patch_record_path),
            "n_kept_positions": len(kept),
            "kept_positions_row_col": [list(p) for p in kept],
            "images_all_covered_per_cell": cov["images_all_covered_per_cell"],
            "n_pngs": len(rows),
            "overlays": rows,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        (out_root / "manifest_coverage.json").write_text(
            json.dumps(manifest, indent=1)
        )
        return manifest
