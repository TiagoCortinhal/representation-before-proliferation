#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Canonical 18-model panel, 17-network random-init list, and 4-cohort specs (Tables 1-2)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    architecture: str
    objective: str
    domain: str
    width: int
    has_random_init: bool = True


# Paper Table 2: 18 released models in panel order.
PANEL_18: tuple[ModelSpec, ...] = (
    ModelSpec("FetalCLIP", "ViT-L/14", "language-image", "fetal-ultrasound", 1024),
    ModelSpec("DINOv2", "ViT-S/14", "self-distillation", "natural", 384),
    ModelSpec("DINOv2-B", "ViT-B/14", "self-distillation", "natural", 768),
    ModelSpec("MAE-B", "ViT-B/16", "masked-image", "natural", 768),
    ModelSpec("Sup-ViT-B", "ViT-B/16", "supervised-classification", "natural", 768),
    ModelSpec("CLIP-LAION-B", "ViT-B/16", "language-image", "natural", 512),
    ModelSpec("BiomedCLIP", "ViT-B/16", "language-image", "biomedical", 512),
    ModelSpec("RAD-DINO", "ViT-B/14", "self-distillation", "biomedical", 768),
    ModelSpec("ResNet50", "ResNet50", "supervised-classification", "natural", 2048),
    ModelSpec("ConvNeXt-B", "ConvNeXt-B", "supervised-classification", "natural", 1024),
    ModelSpec("SAM", "ViT-B", "segmentation", "natural", 256),
    ModelSpec("MedSAM", "ViT-B", "segmentation", "biomedical", 256),
    ModelSpec("USFM", "ViT-B", "masked-image", "ultrasound", 768),
    ModelSpec("UltraSAM", "ViT-B", "segmentation", "ultrasound", 256),
    ModelSpec("MOFO", "CSWin", "segmentation", "biomedical", 512),
    ModelSpec("SD-DIFT", "U-Net", "denoising", "natural", 1280, has_random_init=False),
    ModelSpec("PanEcho", "ConvNeXt-T", "multi-task-supervised", "ultrasound", 768),
    ModelSpec("SonoCLIP", "ViT-L/14", "language-image", "fetal-ultrasound", 1024),
)

MODEL_NAMES_18: tuple[str, ...] = tuple(m.name for m in PANEL_18)
RANDOM_INIT_17: tuple[str, ...] = tuple(m.name for m in PANEL_18 if m.has_random_init)


@dataclass(frozen=True)
class CohortSpec18:
    key: str
    title: str
    n_images: int
    n_patients: int
    n_compared: int
    k_nn: int


# Paper Table 1: four cohorts restricted to the three biometric planes (k = round(n_compared / 100)).
COHORTS_18: tuple[CohortSpec18, ...] = (
    CohortSpec18("FETAL_PLANES", "FETAL PLANES", 4632, 1062, 1062, 11),
    CohortSpec18("HC18", "HC18", 999, 806, 806, 8),
    CohortSpec18("UCL", "UCL", 424, 51, 424, 4),
    CohortSpec18("AFRICAN", "African", 340, 116, 340, 3),
)


def repo_root() -> Path:
    return Path(os.environ.get("REFACTOR_ROOT", Path(__file__).resolve().parents[2]))


def data_root() -> Path:
    return Path(os.environ.get("ACQAUDIT_DATA", repo_root() / "data"))
