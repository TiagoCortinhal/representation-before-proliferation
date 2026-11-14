# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Spatial 7x7 patch-grid alignment and area-weighted token pooling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ...config import Config
from ...encoders import registry
from ..capacity.resnet_series import PANEL_ENCODERS

DEFAULT_GRID_SIZE: int = 7
COVERAGE_TOLERANCE: float = 0.999


def _sha256_file(path: str | Path) -> str:
    """Streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _interval_overlap(
    left_start: float, left_end: float, right_start: float, right_end: float
) -> float:
    """Compute 1D interval overlap length."""
    return max(0.0, min(left_end, right_end) - max(left_start, right_start))


class PatchGridAligner:
    """Computes native token geometry, 7x7 cell coverage, and area-weighted pooling.

    Maps each encoder's preprocessing transform (`stretch`, `shorter_side_crop`,
    or `longest_edge_pad`) back into original-image normalised coordinates to
    determine which 7x7 cells are completely covered across all encoders.
    """

    def __init__(
        self,
        config: Config | None = None,
        grid_size: int = DEFAULT_GRID_SIZE,
        cov_tol: float = COVERAGE_TOLERANCE,
        panel_encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.grid_size = grid_size
        self.cov_tol = cov_tol
        self.panel_encoders = panel_encoders

    @staticmethod
    def encoder_transform_kind(encoder_name: str) -> str:
        """Return spatial transform category for an encoder."""
        spec = registry.get(encoder_name)
        if bool(spec.options.get("neck")):
            return "longest_edge_pad"
        if spec.transform.value == "shorter_side_crop":
            return "shorter_side_crop"
        return "stretch"

    @staticmethod
    def native_grid_shape(dense_array_path: str | Path) -> tuple[int, int]:
        """Read (grid_h, grid_w) from a saved dense feature array via mmap."""
        arr = np.load(dense_array_path, mmap_mode="r")
        if arr.ndim == 3:
            side = int(round(np.sqrt(arr.shape[1])))
            return side, side
        return int(arr.shape[1]), int(arr.shape[2])

    def encoder_geometry(
        self, encoder_name: str, dense_array_path: str | Path
    ) -> dict[str, Any]:
        """Describe input resolution, transform kind, and native token grid."""
        spec = registry.get(encoder_name)
        kind = self.encoder_transform_kind(encoder_name)
        gh, gw = self.native_grid_shape(dense_array_path)
        side = int(spec.side)
        if kind == "longest_edge_pad":
            covers = (
                f"whole frame (longest edge -> {side}, remainder zero-padded; "
                "padding cells excluded)"
            )
        elif kind == "shorter_side_crop":
            covers = (
                f"centre square (shorter side -> {side}, long axis centre-cropped)"
            )
        else:
            covers = f"whole frame (squashed to {side}x{side})"
        return {
            "name": encoder_name,
            "transform": kind,
            "input_resolution": side,
            "native_grid": [gh, gw],
            "covers_region": covers,
            "family": spec.family.value,
        }

    @staticmethod
    def content_extent(
        kind: str, width: float, height: float
    ) -> tuple[float, float, float, float]:
        """Normalised [x0, x1, y0, y1] of the original frame covered by input."""
        if kind == "shorter_side_crop":
            if width >= height:
                return (
                    (1.0 - height / width) / 2.0,
                    (1.0 + height / width) / 2.0,
                    0.0,
                    1.0,
                )
            return (
                0.0,
                1.0,
                (1.0 - width / height) / 2.0,
                (1.0 + width / height) / 2.0,
            )
        return 0.0, 1.0, 0.0, 1.0

    def covered_positions_centre(
        self, kind: str, width: float, height: float
    ) -> np.ndarray:
        """Boolean (G, G) mask of cells whose centre lies inside the covered view."""
        g = self.grid_size
        cov = np.ones((g, g), dtype=bool)
        if kind in ("stretch", "longest_edge_pad"):
            return cov
        x0, x1, y0, y1 = self.content_extent(kind, width, height)
        for i in range(g):
            cy = (i + 0.5) / g
            for j in range(g):
                cx = (j + 0.5) / g
                cov[i, j] = (x0 <= cx <= x1) and (y0 <= cy <= y1)
        return cov

    def token_boxes(
        self, kind: str, gh: int, gw: int, width: float, height: float
    ) -> dict[tuple[int, int], tuple[float, float, float, float] | None]:
        """Map each native token (r, c) to its box in original normalised coords."""
        boxes: dict[
            tuple[int, int], tuple[float, float, float, float] | None
        ] = {}
        if kind in ("stretch", "shorter_side_crop"):
            x0, x1, y0, y1 = self.content_extent(kind, width, height)
            for r in range(gh):
                for c in range(gw):
                    bx0 = x0 + (c / gw) * (x1 - x0)
                    bx1 = x0 + ((c + 1) / gw) * (x1 - x0)
                    by0 = y0 + (r / gh) * (y1 - y0)
                    by1 = y0 + ((r + 1) / gh) * (y1 - y0)
                    boxes[(r, c)] = (bx0, bx1, by0, by1)
            return boxes

        max_side = float(max(width, height))
        cw = width / max_side
        ch = height / max_side
        for r in range(gh):
            for c in range(gw):
                ix0, ix1 = c / gw, (c + 1) / gw
                iy0, iy1 = r / gh, (r + 1) / gh
                if ix1 > cw + 1e-9 or iy1 > ch + 1e-9:
                    boxes[(r, c)] = None
                else:
                    boxes[(r, c)] = (ix0 / cw, ix1 / cw, iy0 / ch, iy1 / ch)
        return boxes

    def pool_image(
        self,
        encoder_name: str,
        grid_feats: np.ndarray,
        width: float,
        height: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Area-weighted pool native tokens (gh, gw, C) onto (G, G, C) grid."""
        kind = self.encoder_transform_kind(encoder_name)
        gh, gw, channels = (
            grid_feats.shape[0],
            grid_feats.shape[1],
            grid_feats.shape[2],
        )
        boxes = self.token_boxes(kind, gh, gw, width, height)
        g = self.grid_size
        cell = 1.0 / g
        pooled = np.zeros((g, g, channels), dtype=np.float64)
        cov = np.zeros((g, g), dtype=np.float64)

        for (r, c), box in boxes.items():
            if box is None:
                continue
            bx0, bx1, by0, by1 = box
            feat = np.asarray(grid_feats[r, c], dtype=np.float64)
            j0 = max(0, int(bx0 / cell))
            j1 = min(g - 1, int(np.ceil(bx1 / cell)) - 1)
            i0 = max(0, int(by0 / cell))
            i1 = min(g - 1, int(np.ceil(by1 / cell)) - 1)
            for i in range(i0, i1 + 1):
                cy0, cy1 = i * cell, (i + 1) * cell
                oy = _interval_overlap(by0, by1, cy0, cy1)
                if oy <= 0.0:
                    continue
                for j in range(j0, j1 + 1):
                    cx0, cx1 = j * cell, (j + 1) * cell
                    ox = _interval_overlap(bx0, bx1, cx0, cx1)
                    if ox <= 0.0:
                        continue
                    weight = ox * oy
                    pooled[i, j] += weight * feat
                    cov[i, j] += weight

        cell_area = cell * cell
        for i in range(g):
            for j in range(g):
                if cov[i, j] > 0.0:
                    pooled[i, j] /= cov[i, j]
        return pooled, cov / cell_area

    def cohort_alignment_report(
        self,
        image_paths: list[str | Path],
        label: str,
        encoder_geometries: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute surviving 7x7 cell counts and common mask for a cohort."""
        g = self.grid_size
        kinds = [
            encoder_geometries[name]["transform"]
            for name in self.panel_encoders
        ]
        crop_kinds = {k for k in kinds if k == "shorter_side_crop"}
        sizes: list[tuple[int, int]] = []
        for path in image_paths:
            with Image.open(path) as img:
                sizes.append(img.size)

        survive_counts: list[int] = []
        per_pos_frac = np.zeros((g, g), dtype=float)
        strict_mask = np.ones((g, g), dtype=bool)

        for width, height in sizes:
            inter = np.ones((g, g), dtype=bool)
            for name in self.panel_encoders:
                inter &= self.covered_positions_centre(
                    encoder_geometries[name]["transform"],
                    float(width),
                    float(height),
                )
            survive_counts.append(int(inter.sum()))
            per_pos_frac += inter
            strict_mask &= inter

        per_pos_frac /= max(len(sizes), 1)
        sc_arr = np.asarray(survive_counts)
        ratios = [w / h for w, h in sizes]
        return {
            "label": label,
            "n_frames": len(image_paths),
            "aspect_ratio_summary": {
                "min_W_over_H": float(min(ratios)),
                "max_W_over_H": float(max(ratios)),
                "median_W_over_H": float(np.median(ratios)),
            },
            "surviving_positions_per_frame": {
                "min": int(sc_arr.min()),
                "median": int(np.median(sc_arr)),
                "max": int(sc_arr.max()),
                "of": g * g,
            },
            "strict_common_positions_all_frames": int(strict_mask.sum()),
            "strict_common_mask_7x7": strict_mask.astype(int).tolist(),
            "per_position_frame_fraction_7x7": per_pos_frac.round(4).tolist(),
            "limiting_transform": (
                "shorter_side_crop (only these see a sub-region)"
                if crop_kinds
                else "none"
            ),
        }

    def write_alignment_report(
        self,
        fp_paths: list[str | Path],
        hc18_paths: list[str | Path],
        dense_full_dir: str | Path,
        out_path: str | Path,
    ) -> dict[str, Any]:
        """Generate and save the spatial alignment JSON report."""
        g = self.grid_size
        dense_root = Path(dense_full_dir)
        geometries = {
            name: self.encoder_geometry(name, dense_root / f"{name}_final.npy")
            for name in self.panel_encoders
        }
        fp_report = self.cohort_alignment_report(
            fp_paths, "FP_BIOMETRIC_canonical_1062", geometries
        )
        hc_report = self.cohort_alignment_report(
            hc18_paths, "HC18_999", geometries
        )
        stop = (
            fp_report["strict_common_positions_all_frames"] == 0
            or hc_report["strict_common_positions_all_frames"] == 0
        )
        record: dict[str, Any] = {
            "analysis": "spatial_patch_alignment_report",
            "grid": g,
            "n_positions": g * g,
            "encoder_order": list(self.panel_encoders),
            "encoder_geometry": geometries,
            "transform_classes": {
                "stretch_whole_frame": [
                    n
                    for n in self.panel_encoders
                    if geometries[n]["transform"] == "stretch"
                ],
                "shorter_side_crop_centre_square": [
                    n
                    for n in self.panel_encoders
                    if geometries[n]["transform"] == "shorter_side_crop"
                ],
                "longest_edge_pad_whole_frame": [
                    n
                    for n in self.panel_encoders
                    if geometries[n]["transform"] == "longest_edge_pad"
                ],
            },
            "FP": fp_report,
            "HC18": hc_report,
            "common_region_exists": not stop,
            "verdict": (
                "STOP: at least one cohort has an empty strict common 7x7 set"
                if stop
                else "OK: a non-empty common 7x7 region exists in both cohorts"
            ),
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(record, indent=1))
        return record
