# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""COCO RLE decoding, HC18 contour filling, and ellipse circumference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

BRAIN_PLANES: dict[str, str] = {
    "Trans-thalamic": "Trans-thalamic.json",
    "Trans-cerebellum": "Trans-cerebellum.json",
    "Trans-ventricular": "Trans-ventricular.json",
}


def _sha256_file(path: str | Path) -> str:
    """Streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SegmentationMaskPreparer:
    """Decodes and validates anatomical segmentation masks for FP and HC18.

    Handles uncompressed column-major COCO RLE Brain masks on the 959x661
    annotation grid (nearest-neighbour mapped to original image dimensions) and
    HC18 binary skull outline filling with Ramanujan ellipse perimeter checks.
    """

    @staticmethod
    def decode_coco_rle(seg_dict: dict[str, Any]) -> np.ndarray:
        """Decode uncompressed column-major COCO RLE dictionary into uint8 mask."""
        height, width = seg_dict["size"]
        counts = seg_dict["counts"]
        if not isinstance(counts, list):
            raise ValueError("Expected uncompressed RLE counts list.")
        flat = np.zeros(height * width, dtype=np.uint8)
        pos, val = 0, 0
        for count in counts:
            if val:
                flat[pos : pos + count] = 1
            pos += count
            val ^= 1
        if pos != height * width:
            raise ValueError(f"RLE length mismatch: {pos} != {height * width}")
        return flat.reshape((height, width), order="F")

    @staticmethod
    def resize_rle_to_original(
        rle_segments: list[dict[str, Any]],
        orig_width: int,
        orig_height: int,
        grid_shape: tuple[int, int] = (661, 959),
    ) -> np.ndarray:
        """Decode one or more RLE segments and resize to original WxH."""
        mask_grid = np.zeros(grid_shape, dtype=np.uint8)
        for seg in rle_segments:
            mask_grid |= SegmentationMaskPreparer.decode_coco_rle(seg)
        resized = Image.fromarray(mask_grid * 255).resize(
            (orig_width, orig_height), Image.NEAREST
        )
        return np.asarray(resized) > 127

    @staticmethod
    def fill_hc18_outline(annotation_path: str | Path) -> tuple[np.ndarray, bool]:
        """Fill an HC18 binary head outline annotation, closing small gaps."""
        outline = np.asarray(Image.open(annotation_path).convert("L")) > 0
        filled = ndimage.binary_fill_holes(outline)
        if filled.sum() <= outline.sum() * 1.5:
            closed = ndimage.binary_closing(
                outline, structure=np.ones((3, 3)), iterations=3
            )
            filled = ndimage.binary_fill_holes(closed)
        fill_failed = bool(filled.sum() <= outline.sum() * 1.5)
        return filled, fill_failed

    @staticmethod
    def ellipse_semi_axes_from_mask(
        mask: np.ndarray,
    ) -> tuple[float, float] | None:
        """Fit uniform-fill ellipse semi-axes (a, b) from mask second moments."""
        ys, xs = np.nonzero(mask)
        if len(xs) < 10:
            return None
        cov = np.cov(np.vstack([xs, ys]).astype(np.float64))
        eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
        a_axis = float(2.0 * np.sqrt(max(eigvals[0], 0.0)))
        b_axis = float(2.0 * np.sqrt(max(eigvals[1], 0.0)))
        return a_axis, b_axis

    @staticmethod
    def ramanujan_perimeter(a_axis: float, b_axis: float) -> float:
        """Compute Ramanujan second approximation for ellipse perimeter."""
        if a_axis + b_axis <= 0.0:
            return 0.0
        h_val = ((a_axis - b_axis) ** 2) / ((a_axis + b_axis) ** 2)
        return float(
            np.pi
            * (a_axis + b_axis)
            * (1.0 + 3.0 * h_val / (10.0 + np.sqrt(4.0 - 3.0 * h_val)))
        )

    @classmethod
    def head_circumference_mm(
        cls, mask: np.ndarray, pixel_size_mm: float | None
    ) -> float | None:
        """Estimate head circumference in mm from binary mask and pixel spacing."""
        if pixel_size_mm is None:
            return None
        axes = cls.ellipse_semi_axes_from_mask(mask)
        if axes is None:
            return None
        return float(cls.ramanujan_perimeter(axes[0], axes[1]) * pixel_size_mm)

    @staticmethod
    def render_mask_overlay(
        image_path: str | Path,
        mask: np.ndarray,
        out_path: str | Path,
        title: str,
    ) -> None:
        """Render green-tinted mask and yellow boundary contour over an image."""
        img = Image.open(image_path).convert("RGB")
        if img.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(
                f"Overlay size mismatch: {img.size} vs {mask.shape}"
            )
        arr = np.asarray(img).copy()
        m_bool = mask.astype(bool)
        padded = np.pad(m_bool, 1, mode="edge")
        edge = (
            (m_bool & ~padded[2:, 1:-1])
            | (m_bool & ~padded[:-2, 1:-1])
            | (m_bool & ~padded[1:-1, 2:])
            | (m_bool & ~padded[1:-1, :-2])
        )
        tint = arr.copy()
        tint[m_bool] = (
            0.6 * tint[m_bool] + 0.4 * np.array([0, 200, 0])
        ).astype(np.uint8)
        tint[edge] = (255, 255, 0)
        out_img = Image.fromarray(tint)
        ImageDraw.Draw(out_img).text((8, 8), title, fill=(255, 0, 0))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out_img.save(out_path)
