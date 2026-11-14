# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Geometry primitives, mask operations, and window structures for controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MASK_GRID = 256
"""Side of the common grid the cached cone and text masks were resampled onto."""

WINDOW_GRID = 512
"""Side of the grid the (B) window search ran on."""

PROBE_SIDE = 32
"""Side the keep masks are downsampled to before the probe reads them."""

KEEP_MASKS = ("cone", "text", "a_prime", "union")
"""The four masks the verification probe compares."""

MEASURED_KEEP_MASK_ACCURACY = {
    "cone": 0.5594,
    "text": 0.9953,
    "a_prime": 0.3228,
    "union": 0.7812,
}
"""Scanner balanced accuracy from each mask alone on 4,000 frames at seed 0."""

CUE_MARGIN = 0.05
"""Margin above chance before a control is called broken."""

B_SQUARE_QUANTILE = 0.05
B_SQUARE_OVER = "frames"
"""Which cached sweep the (B) square is cut from."""

EXTRACTION_FILL_STRIDE = 20
"""Stride for frames contributing to the extraction fill constant."""

EXTRACTED_CONDITIONS = (
    "none",
    "a_prime",
    "b_square",
    "b_reference",
    "head_window",
    "outside_window",
)
"""The input conditions written to cache."""


def on_grid(mask: np.ndarray, side: int) -> np.ndarray:
    """Binary mask resampled onto side-square by nearest neighbour."""
    from PIL import Image

    image = Image.fromarray((mask.astype(np.uint8) * 255))
    resized = image.resize((side, side), Image.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 127


def soft_on_grid(mask: np.ndarray, side: int) -> np.ndarray:
    """Binary mask resampled bilinearly as coverage in [0, 1]."""
    from PIL import Image

    image = Image.fromarray((mask.astype(np.uint8) * 255))
    resized = image.resize((side, side), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def largest_rectangle(mask: np.ndarray) -> tuple:
    """Largest axis-aligned all-True rectangle as (top, bottom, left, right, area)."""
    height, width = mask.shape
    heights = np.zeros(width, dtype=np.int64)
    best = (0, 0, 0, 0, 0)
    for row in range(height):
        heights = np.where(mask[row], heights + 1, 0)
        stack: list = []
        for column in range(width + 1):
            current = heights[column] if column < width else 0
            start = column
            while stack and stack[-1][1] >= current:
                start, tall = stack.pop()
                area = int(tall) * (column - start)
                if area > best[4]:
                    best = (row - int(tall) + 1, row + 1, start, column, area)
            stack.append((start, current))
    return best


def largest_square(mask: np.ndarray) -> tuple:
    """Largest axis-aligned all-True square as (side, (top, left))."""
    height, width = mask.shape
    previous = np.zeros(width, dtype=np.int64)
    best, corner = 0, (0, 0)
    for row in range(height):
        current = np.zeros(width, dtype=np.int64)
        for column in range(width):
            if not mask[row, column]:
                continue
            if row == 0 or column == 0:
                current[column] = 1
            else:
                current[column] = 1 + min(
                    previous[column],
                    current[column - 1],
                    previous[column - 1],
                )
            if current[column] > best:
                best = int(current[column])
                corner = (row - best + 1, column - best + 1)
        previous = current
    return best, corner


@dataclass(frozen=True)
class Window:
    """Box on common grid in half-open convention, with reference grid."""

    grid: int
    top: int
    bottom: int
    left: int
    right: int

    @property
    def size(self) -> tuple:
        return int(self.bottom - self.top), int(self.right - self.left)

    @property
    def share(self) -> float:
        rows, columns = self.size
        return rows * columns / float(self.grid * self.grid)

    @property
    def is_square(self) -> bool:
        return self.size[0] == self.size[1]

    def normalised(self) -> dict:
        return {
            "top": self.top / self.grid,
            "bottom": self.bottom / self.grid,
            "left": self.left / self.grid,
            "right": self.right / self.grid,
        }

    def pixels(self, height: int, width: int) -> tuple:
        """The same region in one frame's native pixels."""
        return (
            int(round(self.top / self.grid * height)),
            int(round(self.bottom / self.grid * height)),
            int(round(self.left / self.grid * width)),
            int(round(self.right / self.grid * width)),
        )

    def describe(self) -> dict:
        return {
            "grid": self.grid,
            "rows": [self.top, self.bottom],
            "columns": [self.left, self.right],
            "size": list(self.size),
            "share_of_frame": self.share,
            "normalised": self.normalised(),
        }


B_SQUARE = Window(grid=WINDOW_GRID, top=209, bottom=474, left=125, right=390)
"""The (B) square cut: 265 on a side, 26.8% of the frame."""


@dataclass(frozen=True)
class MixedAreas:
    """How much of the grid (A') keeps per frame vs uncontrolled frames."""

    controlled: np.ndarray
    uncontrolled: np.ndarray

    def summary(self, scanner: np.ndarray) -> dict:
        """The published (A') area block, overall and per scanner."""
        controlled = np.asarray(self.controlled, dtype=np.float32)
        uncontrolled = np.asarray(self.uncontrolled, dtype=np.float32)
        scanner_arr = np.asarray(scanner)
        return {
            "mean_kept_area": float(controlled.mean()),
            "mean_kept_area_uncontrolled": float(uncontrolled.mean()),
            "per_scanner": {
                name: {
                    "n_frames": int((scanner_arr == name).sum()),
                    "mean_kept_area_controlled": float(
                        controlled[scanner_arr == name].mean()
                    ),
                    "mean_kept_area_uncontrolled": float(
                        uncontrolled[scanner_arr == name].mean()
                    ),
                }
                for name in sorted(set(scanner_arr.tolist()))
            },
        }
