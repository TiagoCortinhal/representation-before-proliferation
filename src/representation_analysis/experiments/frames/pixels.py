# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Raw-pixel control: greyscale thumbnails of the frames, masked as the encoders saw them.

It uses the same frames and detector masks as the cached embeddings and is the baseline for every
encoder result.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image

from . import detector_masks


def pixel_matrices(
    paths_list: list,
    sides: list,
    prepare: Callable[[np.ndarray, str], np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """Flattened thumbnails at each side length, masking each frame once.

    ``prepare=None`` gives the unmasked arm.
    """
    rows = {side: np.zeros((len(paths_list), side * side), dtype=np.float32) for side in sides}
    for index, path in enumerate(paths_list):
        grey = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        if prepare is not None:
            grey = prepare(grey, path)
        image = Image.fromarray(grey)
        for side in sides:
            small = image.resize((side, side), Image.BILINEAR)
            rows[side][index] = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
    return rows


def detector_transform(store, index_of: dict, condition: str) -> Callable:
    """Fill pixels the detectors exclude with the mean of the kept pixels.

    Matches ``embed_masked.masking_transform``. A frame with no stored mask raises.
    """

    def apply(grey: np.ndarray, path: str) -> np.ndarray:
        key = index_of.get(str(path))
        if key is None:
            raise KeyError(
                "no frame index for %s; the mask build and this frame list disagree" % path
            )
        try:
            return detector_masks.fill_flat(grey, store[key].visible(condition))
        except ValueError as why:
            raise ValueError("frame %d: %s" % (key, why)) from why

    return apply

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class PixelsAnalysis(Analysis):
    """Raw-pixel control: greyscale thumbnails of the frames, masked as the encoders saw them."""
    name = "pixels"
    design = "Raw-pixel control: greyscale thumbnails of the frames, masked as the encoders saw them."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=1,
        description="pixels need plane/patient/machine for sub-plane and scanner analysis"
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
        sides: list[int] | None = None,
    ) -> None:
        super().__init__(config)
        self.cohort = cohort
        self.sides = sides or [64, 128, 256]

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--sides", nargs="*", type=int, default=[64, 128, 256],
                            help="Thumbnail side lengths (default: 64 128 256)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": self.cohort,
            "sides": list(self.sides),
            "note": "Raw-pixel control - greyscale thumbnails at multiple scales",
        }
