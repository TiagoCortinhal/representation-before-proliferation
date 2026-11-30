#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Model and cohort specifications."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Frozen encoder specification."""

    name: str
    architecture: str
    objective: str
    domain: str
    width: int
    initialised_from: str = "custom"
    has_random_init: bool = True


@dataclass(frozen=True)
class CohortSpec:
    """Evaluation cohort specification."""

    key: str
    title: str
    n_images: int
    n_patients: int
    n_compared: int
    k_nn: int


PANEL_18: tuple[ModelSpec, ...] = (
    ModelSpec("FetalCLIP", "ViT-L/14", "language-image", "fetal-ultrasound", 1024, "CLIP ViT-L/14"),
    ModelSpec("DINOv2", "ViT-S/14", "self-distillation", "natural", 384, "DINOv2 ViT-g/14"),
    ModelSpec("DINOv2-B", "ViT-B/14", "self-distillation", "natural", 768, "DINOv2 ViT-g/14"),
    ModelSpec("MAE-B", "ViT-B/16", "masked-image", "natural", 768, "no parent model"),
    ModelSpec("Sup-ViT-B", "ViT-B/16", "supervised-classification", "natural", 768, "no parent model"),
    ModelSpec("CLIP-LAION-B", "ViT-B/16", "language-image", "natural", 512, "no parent model"),
    ModelSpec("BiomedCLIP", "ViT-B/16", "language-image", "biomedical", 512, "ImageNet ViT-B/16"),
    ModelSpec("RAD-DINO", "ViT-B/14", "self-distillation", "biomedical", 768, "DINOv2 ViT-B/14"),
    ModelSpec("ResNet50", "ResNet50", "supervised-classification", "natural", 2048, "no parent model"),
    ModelSpec("ConvNeXt-B", "ConvNeXt-B", "supervised-classification", "natural", 1024, "no parent model"),
    ModelSpec("SAM", "ViT-B", "segmentation", "natural", 256, "MAE ViT"),
    ModelSpec("MedSAM", "ViT-B", "segmentation", "biomedical", 256, "SAM ViT-B"),
    ModelSpec("USFM", "ViT-B", "masked-image", "ultrasound", 768, "not stated"),
    ModelSpec("UltraSAM", "ViT-B", "segmentation", "ultrasound", 256, "SAM ViT-B"),
    ModelSpec("MOFO", "CSWin", "segmentation", "biomedical", 512, "ImageNet CSWin"),
    ModelSpec("SD-DIFT", "U-Net", "denoising", "natural", 1280, "Stable Diffusion 2.1", has_random_init=False),
    ModelSpec("PanEcho", "ConvNeXt-T", "multi-task-supervised", "ultrasound", 768, "ImageNet ConvNeXt-T"),
    ModelSpec("SonoCLIP", "ViT-L/14", "language-image", "fetal-ultrasound", 1024, "CLIP ViT-L/14, 336 px"),
)

MODEL_NAMES_18: tuple[str, ...] = tuple(m.name for m in PANEL_18)
RANDOM_INIT_17: tuple[str, ...] = tuple(m.name for m in PANEL_18 if m.has_random_init)

COHORTS_18: tuple[CohortSpec, ...] = (
    CohortSpec("FETAL_PLANES", "FETAL PLANES", 4632, 1062, 1062, 11),
    CohortSpec("HC18", "HC18", 999, 806, 806, 8),
    CohortSpec("UCL", "UCL", 424, 51, 424, 4),
    CohortSpec("AFRICAN", "African", 340, 116, 340, 3),
)


class ModelRegistry:
    """Mutable registry of models, pre-populated with PANEL_18 and extensible at runtime."""

    def __init__(self, models: tuple[ModelSpec, ...] = PANEL_18) -> None:
        self._models: dict[str, ModelSpec] = {m.name: m for m in models}

    def register(self, spec: ModelSpec, *, overwrite: bool = False) -> None:
        """Add a new model specification to the registry."""
        if spec.name in self._models and not overwrite:
            raise ValueError(f"Model {spec.name!r} is already registered.")
        self._models[spec.name] = spec

    def get(self, name: str) -> ModelSpec:
        """Return the ModelSpec for `name`."""
        return self._models[name]

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered model names in insertion order."""
        return tuple(self._models.keys())

    def by_objective(self, objective: str) -> tuple[ModelSpec, ...]:
        """Filter registered models by pretraining objective."""
        return tuple(m for m in self._models.values() if m.objective == objective)

    def by_domain(self, domain: str) -> tuple[ModelSpec, ...]:
        """Filter registered models by pretraining data category."""
        return tuple(m for m in self._models.values() if m.domain == domain)


def default_model_registry() -> ModelRegistry:
    """Return a fresh ModelRegistry seeded with the 18 paper models."""
    return ModelRegistry(PANEL_18)
