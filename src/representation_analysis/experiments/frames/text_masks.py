# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Detect the burnt-in text of a frame with PaddleOCR and turn it into a mask.

The frame is read in greyscale, padded by ``PAD`` zero pixels (captions sit at the border) and
given to the detector as three channels. Each box is grown by ``MARGIN`` pixels. If the boxes cover
more than ``REDRAW_ABOVE`` of the frame, implausible boxes are dropped (see :func:`plausible`):
PaddleOCR occasionally returns one box over most of the image, read as a single character.

PaddleOCR runs in ``envs/paddle.yml``; nothing here imports torch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

PAD = 2
MARGIN = 2
REDRAW_ABOVE = 0.05
"""Text-mask share of the frame above which the box filter is applied."""
MAX_BOX_AREA = 0.05
MIN_BOX_CHARS = 2
WIDE_ENOUGH = 1.5
"""Minimum width over height for a box larger than ``LARGE_BOX`` of the frame."""
LARGE_BOX = 0.01

DEVICE_WORDS = (
    "voluson",
    "aloka",
    "e6",
    "s10",
    "s8",
    "ge ",
    "philips",
    "samsung",
    "toshiba",
    "siemens",
    "mindray",
    "sonoscape",
)
"""Lower-case substrings that name the scanner."""

READOUTS = ("BPD", "OFD", "TAD", "APAD", "FL", "AC", "HC", "EFW", "GA")
"""Biometry labels."""

_READER = None


@dataclass(frozen=True)
class Detection:
    """One recognised string and its box in frame coordinates, (x0, y0, x1, y1)."""

    box: tuple[int, int, int, int]
    text: str
    score: float


def reader():
    """PaddleOCR, built once per process. oneDNN is off: with it on, PP-OCR aborts on our nodes."""
    global _READER
    if _READER is None:
        from paddleocr import PaddleOCR

        _READER = PaddleOCR(
            lang="en",
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    return _READER


def detect(grey: np.ndarray, margin: int = MARGIN) -> list[Detection]:
    """Recognised strings with their boxes, grown by ``margin`` and clipped to the frame."""
    padded = np.pad(grey, PAD, mode="constant", constant_values=0)
    height, width = grey.shape
    found = []
    for page in reader().predict(np.repeat(padded[:, :, None], 3, axis=2)):
        polys = page.get("rec_polys", None)
        if polys is None or len(polys) == 0:
            polys = page.get("dt_polys", [])
        strings = page.get("rec_texts", [])
        scores = page.get("rec_scores", [])
        for index, polygon in enumerate(polys):
            points = np.asarray(polygon, dtype=int)
            box = (
                int(max(0, points[:, 0].min() - PAD - margin)),
                int(max(0, points[:, 1].min() - PAD - margin)),
                int(min(width, points[:, 0].max() - PAD + margin)),
                int(min(height, points[:, 1].max() - PAD + margin)),
            )
            text = strings[index] if index < len(strings) else ""
            score = float(scores[index]) if index < len(scores) else float("nan")
            found.append(Detection(box, text, score))
    return found


def plausible(box: tuple, text: str, shape: tuple) -> bool:
    """Whether a box can be a line of burnt-in text: small, at least two characters, wide."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        return False
    area = (width * height) / float(shape[0] * shape[1])
    if area > MAX_BOX_AREA:
        return False
    if len((text or "").strip()) < MIN_BOX_CHARS:
        return False
    return not (area > LARGE_BOX and width < WIDE_ENOUGH * height)


def paint(shape: tuple, boxes) -> np.ndarray:
    """A boolean mask with every box filled, clipped to the frame."""
    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    for x0, y0, x1, y1 in boxes:
        mask[max(0, int(y0)) : min(height, int(y1)), max(0, int(x0)) : min(width, int(x1))] = True
    return mask


def text_mask(
    detections: list[Detection], shape: tuple
) -> tuple[np.ndarray, list[Detection], list[Detection], bool]:
    """The text mask, the boxes kept and rejected, and whether the box filter was applied."""
    usable = [d for d in detections if d.box[2] > d.box[0] and d.box[3] > d.box[1]]
    mask = paint(shape, [d.box for d in usable])
    if mask.mean() <= REDRAW_ABOVE:
        return mask, usable, [], False
    kept = [d for d in detections if plausible(d.box, d.text, shape)]
    rejected = [d for d in detections if not plausible(d.box, d.text, shape)]
    return paint(shape, [d.box for d in kept]), kept, rejected, True


def dilate(mask: np.ndarray, k: int) -> np.ndarray:
    """Grow a boolean mask by ``k`` pixels with a square element, without wrapping at the border."""
    if k <= 0:
        return mask.copy()
    out = mask.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            shifted = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            if dy > 0:
                shifted[:dy] = False
            elif dy < 0:
                shifted[dy:] = False
            if dx > 0:
                shifted[:, :dx] = False
            elif dx < 0:
                shifted[:, dx:] = False
            out |= shifted
    return out


def names_device(texts: list[str]) -> bool:
    """A scanner word anywhere in the frame's strings, joined."""
    joined = " ".join(texts).lower()
    return any(word in joined for word in DEVICE_WORDS)


def names_readout(texts: list[str]) -> bool:
    return any(label in text.upper() for text in texts for label in READOUTS)


def names_acquisition(text: str) -> bool:
    """Whether one string names a scanner or a biometry label (``ge`` as a whole token)."""
    lowered = text.lower()
    if any(word in lowered for word in DEVICE_WORDS if word == word.strip()):
        return True
    bare = {word.strip() for word in DEVICE_WORDS if word != word.strip()}
    if bare & set(re.split(r"[^a-z0-9]+", lowered)):
        return True
    return names_readout([text])

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class TextMasksAnalysis(Analysis):
    """Detect the burnt-in text of a frame with PaddleOCR and turn it into a mask."""
    name = "text_masks"
    design = "Detect the burnt-in text of a frame with PaddleOCR and turn it into a mask."
    requires = Requirements(
        columns=("machine",),
        min_encoders=1,
        description="text masks need machine for device word filtering"
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
        margin: int = 2,
        redraw_above: float = 0.05,
    ) -> None:
        super().__init__(config)
        self.cohort = cohort
        self.margin = margin
        self.redraw_above = redraw_above

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--margin", type=int, default=2,
                            help="Margin to grow OCR boxes (default: 2)")
        parser.add_argument("--redraw-above", type=float, default=0.05,
                            help="Text-mask share threshold for box filter (default: 0.05)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": self.cohort,
            "margin": self.margin,
            "redraw_above": self.redraw_above,
            "note": "OCR text mask generation - requires PaddleOCR environment",
        }
