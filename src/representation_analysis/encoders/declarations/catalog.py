#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Catalog of the declared encoders."""

from __future__ import annotations

from ...registry import encoders
from .base import CROP, Encoder, Family

ENCODERS: tuple[Encoder, ...] = (
    Encoder(
        "FetalCLIP",
        Family.LOCAL,
        "ViT-L-14",
        1024,
        CROP,
        options={"weights_env": "FETALCLIP_WEIGHTS", "visual_only": True},
        backbone="open_clip/ViT-L-14",
        architecture="ViT",
        objective="language-image",
        domain="fetal-ultrasound",
    ),
    Encoder(
        "BiomedCLIP",
        Family.OPEN_CLIP,
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        512,
        CROP,
        backbone="open_clip/vit_base_patch16_224",
        architecture="ViT",
        objective="language-image",
        domain="biomedical",
    ),
    Encoder(
        "CLIP-LAION-B",
        Family.OPEN_CLIP,
        "ViT-B-16",
        512,
        CROP,
        options={"pretrained": "laion2b_s34b_b88k"},
        backbone="open_clip/ViT-B-16",
        architecture="ViT",
        objective="language-image",
        domain="natural",
    ),
    Encoder(
        "RAD-DINO",
        Family.HUGGINGFACE,
        "microsoft/rad-dino",
        768,
        CROP,
        side=518,
        backbone="hf/dinov2-vit-base-patch14",
        architecture="ViT",
        objective="self-distillation",
        domain="biomedical",
    ),
    Encoder(
        "DINOv2",
        Family.TIMM,
        "hf-hub:timm/vit_small_patch14_dinov2.lvd142m",
        384,
        backbone="timm/vit_small_patch14_dinov2",
        architecture="ViT",
        objective="self-distillation",
        domain="natural",
    ),
    Encoder(
        "DINOv2-B",
        Family.TIMM,
        "hf-hub:timm/vit_base_patch14_dinov2.lvd142m",
        768,
        backbone="timm/vit_base_patch14_dinov2",
        architecture="ViT",
        objective="self-distillation",
        domain="natural",
    ),
    Encoder(
        "MAE-B",
        Family.TIMM,
        "hf-hub:timm/vit_base_patch16_224.mae",
        768,
        backbone="timm/vit_base_patch16_224",
        architecture="ViT",
        objective="masked-image",
        domain="natural",
    ),
    Encoder(
        "Sup-ViT-B",
        Family.TIMM,
        "hf-hub:timm/vit_base_patch16_224.augreg2_in21k_ft_in1k",
        768,
        backbone="timm/vit_base_patch16_224",
        architecture="ViT",
        objective="supervised-classification",
        domain="natural",
    ),
    Encoder(
        "ConvNeXt-B",
        Family.TIMM,
        "convnext_base.fb_in22k_ft_in1k",
        1024,
        options={"dynamic_img_size": False},
        backbone="timm/convnext_base",
        architecture="CNN",
        objective="supervised-classification",
        domain="natural",
    ),
    Encoder(
        "ResNet50",
        Family.TIMM,
        "resnet50.a1_in1k",
        2048,
        options={"dynamic_img_size": False},
        backbone="timm/resnet50",
        architecture="CNN",
        objective="supervised-classification",
        domain="natural",
    ),
    Encoder(
        "USFM",
        Family.LOCAL,
        "usfm-beit-base",
        768,
        options={"weights_env": "USFM_WEIGHTS"},
        backbone="local/beit-base",
        architecture="ViT",
        objective="masked-image",
        domain="ultrasound",
    ),
    Encoder(
        "UltraSAM",
        Family.LOCAL,
        "ultrasam-vit-base",
        256,
        side=1024,
        backbone="hf/sam-vit-base",
        architecture="ViT",
        objective="segmentation",
        domain="ultrasound",
        options={
            "weights_env": "ULTRASAM_WEIGHTS",
            "architecture": "facebook/sam-vit-base",
            "batch": 2,
            "finetune_batch": 1,
            "neck": True,
        },
    ),
    Encoder(
        "MOFO",
        Family.LOCAL,
        "mofo-cswin",
        512,
        options={
            "weights_env": "MOFO_WEIGHTS",
            "code_env": "MOFO_CODE",
            "normalise": False,
            "class_num": 10,
            "task_prompt": "word_embedding",
            "batch": 16,
        },
        backbone="local/cswin",
        architecture="ViT",
        objective="segmentation",
        domain="biomedical",
    ),
    Encoder(
        "SAM",
        Family.HUGGINGFACE,
        "facebook/sam-vit-base",
        256,
        side=1024,
        options={"neck": True, "finetune_batch": 1, "batch": 4},
        backbone="hf/sam-vit-base",
        architecture="ViT",
        objective="segmentation",
        domain="natural",
    ),
    Encoder(
        "MedSAM",
        Family.HUGGINGFACE,
        "flaviagiammarino/medsam-vit-base",
        256,
        side=1024,
        options={"neck": True, "finetune_batch": 1, "batch": 4},
        backbone="hf/sam-vit-base",
        architecture="ViT",
        objective="segmentation",
        domain="biomedical",
    ),
    Encoder(
        "SD-DIFT",
        Family.DIFFUSION,
        "stabilityai/sd-turbo",
        1280,
        side=512,
        options={
            "weights_env": "SD_DIFT_WEIGHTS",
            "timestep": 100,
            "block": "mid",
            "batch": 16,
        },
        backbone="diffusers/sd-turbo",
        architecture="UNet",
        objective="denoising",
        domain="natural",
        fine_tuned=False,
    ),
    Encoder(
        "PanEcho",
        Family.LOCAL,
        "panecho-convnext-tiny",
        768,
        options={"weights_env": "PANECHO_WEIGHTS"},
        backbone="local/convnext-tiny",
        architecture="CNN",
        objective="multi-task-supervised",
        domain="ultrasound",
    ),
    Encoder(
        "SonoCLIP",
        Family.LOCAL,
        "sonoclip-vit-l-14",
        1024,
        CROP,
        side=336,
        options={"weights_env": "SONOCLIP_WEIGHTS", "visual_only": True},
        backbone="open_clip/ViT-L-14-336",
        architecture="ViT",
        objective="language-image",
        domain="fetal-ultrasound",
    ),
)

for _declared in ENCODERS:
    encoders.add(_declared.name, _declared)

BY_NAME: dict[str, Encoder] = encoders.entries()


def register(encoder: Encoder) -> Encoder:
    """Add an encoder declared outside this module."""
    encoders.add(encoder.name, encoder)
    BY_NAME[encoder.name] = encoder
    return encoder


def get(name: str) -> Encoder:
    return encoders.get(name)


def names() -> list[str]:
    return sorted(BY_NAME)
