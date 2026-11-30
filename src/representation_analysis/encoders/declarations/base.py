#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Encoder declaration data structures and taxonomy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Transform(str, Enum):
    """Resize geometry from native frame to input."""

    STRETCH = "stretch"
    SHORTER_SIDE_CROP = "shorter_side_crop"


class Family(str, Enum):
    """Weight source, which selects the loader."""

    TIMM = "timm"
    OPEN_CLIP = "open_clip"
    HUGGINGFACE = "huggingface"
    LOCAL = "local"
    DIFFUSION = "diffusion"


UNRECORDED = "unrecorded"
CROP = Transform.SHORTER_SIDE_CROP

PAPER_AUDIT: tuple[str, ...] = (
    "FetalCLIP",
    "DINOv2",
    "DINOv2-B",
    "MAE-B",
    "Sup-ViT-B",
    "CLIP-LAION-B",
    "BiomedCLIP",
    "RAD-DINO",
    "ResNet50",
    "ConvNeXt-B",
    "SAM",
    "MedSAM",
    "USFM",
    "UltraSAM",
    "MOFO",
    "SD-DIFT",
    "PanEcho",
    "SonoCLIP",
)


@dataclass(frozen=True)
class Encoder:
    """One frozen encoder: weights, output width and input geometry."""

    name: str
    family: Family
    identifier: str
    dim: int
    transform: Transform = Transform.STRETCH
    side: int = 224
    options: dict = field(default_factory=dict)
    backbone: str = ""

    architecture: str = UNRECORDED
    objective: str = UNRECORDED
    domain: str = UNRECORDED
    fine_tuned: bool = True

    def __post_init__(self) -> None:
        if not self.backbone:
            raise ValueError(
                f"encoder {self.name!r} declares no backbone: "
                f"required as '<library>/<identifier>'"
            )

    def effective_spacing(
        self, spacing: float, width: int, height: int
    ) -> tuple[float, float]:
        """Horizontal and vertical millimetres per input pixel."""
        if self.transform is Transform.STRETCH:
            return spacing * width / self.side, spacing * height / self.side
        resized = spacing * min(width, height) / self.side
        return resized, resized

    def kept_fraction(self, width: int, height: int) -> float:
        """Fraction of frame area kept by transform."""
        if self.transform is Transform.STRETCH:
            return 1.0
        factor = self.side / min(width, height)
        return min(1.0, self.side / (width * factor)) * min(
            1.0, self.side / (height * factor)
        )
