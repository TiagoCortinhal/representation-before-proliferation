# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Encoder records: weights, output width and input geometry.

Encoders use one of two transforms. ``stretch`` resizes to a square and keeps the whole frame.
``shorter_side_crop`` resizes the shorter side (224 or 518 pixels) and centre-crops the long axis.
Input pixel size therefore depends on the encoder (``Encoder.effective_spacing``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..registry import Registry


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
"""Placeholder for an unrecorded grouping field, skipped by groupings."""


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
    """The architecture this encoder actually is, as ``<library>/<identifier>``.

    Declared here rather than in a table beside the registry, which is where it was: a model added
    to ``ENCODERS`` and forgotten in that table had no architecture-matched untrained floor, and
    nothing failed. :meth:`__post_init__` refuses an empty value, so forgetting it is now a
    construction error at import.

    Neither ``architecture`` nor ``identifier`` can stand in for it, and both readings are wrong in
    the same place. ``architecture`` says only ViT, CNN or UNet, on which fourteen of the sixteen
    are identical; ``identifier`` is distinct for every encoder, so grouping by it finds no shared
    architecture at all and concludes a matched floor needs one network per encoder. The true
    groups are MAE-B with Sup-ViT-B (two pretrainings of ``vit_base_patch16_224``) and SAM with
    MedSAM and UltraSAM (three of ``sam-vit-base``), and those are exactly where a matched floor
    needs TWO untrained networks: pairing two encoders that share an architecture against a single
    untrained network of it compares a pair with itself.

    BiomedCLIP's visual tower is also a ViT-B/16 and is listed separately because ``open_clip``
    builds it, not ``timm``; the two differ in initialisation and in how the tower is wrapped, so
    treating them as one architecture would build the counterpart with the wrong library.
    """

    # Grouping labels.
    architecture: str = UNRECORDED
    objective: str = UNRECORDED
    domain: str = UNRECORDED
    fine_tuned: bool = True
    """False if the fine-tuning arm excludes this model."""

    def __post_init__(self) -> None:
        """Refuse a declaration that cannot support an architecture-matched floor.

        Here rather than in a check because the cost of the omission is not a failure: ten of the
        sixteen untrained counterparts once silently returned the PRETRAINED model, which is a
        floor of exactly 1.0 wearing a floor's name, and nothing downstream could see it. An
        encoder with no ``backbone`` cannot be grouped, so its floor would be built per encoder
        and the shared-architecture pairs would go unnoticed.
        """
        if not self.backbone:
            raise ValueError(
                "encoder %r declares no backbone. It is the architecture the untrained "
                "counterpart is built from, as '<library>/<identifier>'; without it this encoder "
                "cannot be grouped with the others that share its architecture and its floor "
                "would silently be unmatched." % self.name)

    def effective_spacing(self, spacing: float, width: int, height: int) -> tuple[float, float]:
        """Horizontal and vertical millimetres per input pixel."""
        if self.transform is Transform.STRETCH:
            return spacing * width / self.side, spacing * height / self.side
        resized = spacing * min(width, height) / self.side
        return resized, resized

    def kept_fraction(self, width: int, height: int) -> float:
        """Fraction of the frame's area kept by the transform."""
        if self.transform is Transform.STRETCH:
            return 1.0
        factor = self.side / min(width, height)
        return min(1.0, self.side / (width * factor)) * min(1.0, self.side / (height * factor))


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
)
"""The sixteen audited models (120 unordered pairs).

Eleven download from a hub. ``FetalCLIP``, ``USFM``, ``UltraSAM`` and ``SD-DIFT`` need a local
checkpoint named by an environment variable. ``MOFO`` needs a checkpoint (``MOFO_WEIGHTS``) and
the authors' code (``MOFO_CODE``).
"""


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
    # A BEiT, not a plain ViT; see _load_usfm.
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
    # Two ultrasound models from the Barrientos benchmark, loaded from local paths.
    Encoder(
        "UltraSAM",
        Family.LOCAL,
        "ultrasam-vit-base",
        256,
        side=1024,
        # Grouping label. options["architecture"] is the loader's model id.
        backbone="hf/sam-vit-base",
        architecture="ViT",
        objective="segmentation",
        domain="ultrasound",
        options={
            "weights_env": "ULTRASAM_WEIGHTS",
            "architecture": "facebook/sam-vit-base",
            "batch": 2,
            "finetune_batch": 1,
            # Matches the neck pooling in _load_ultrasam during fine-tuning.
            "neck": True,
        },
    ),
    # SAM-family entries fine-tune at batch 1 (larger batches exceed 32 GiB at 1024 pixels).
    # MOFO takes unnormalised ToTensor input, as in its authors' inference code.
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
        domain="fetal-ultrasound",
    ),
    # SAM and MedSAM pool the 256-channel neck.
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
    # sd-turbo mid block after one denoising step, at 512 pixels. The cache was written with
    # unseeded noise and this loader seeds it, so new embeddings differ from the cache.
    Encoder(
        "SD-DIFT",
        Family.DIFFUSION,
        "stabilityai/sd-turbo",
        1280,
        side=512,
        options={"weights_env": "SD_DIFT_WEIGHTS", "timestep": 100, "block": "mid", "batch": 16},
        backbone="diffusers/sd-turbo",
        architecture="UNet",
        objective="denoising",
        domain="natural",
        fine_tuned=False,
    ),
)
"""Every loadable encoder."""

encoders: Registry = Registry("encoder")
"""Every declared encoder, by name, and the way to add one from outside this file.

The registry was closed: ``ENCODERS`` is a module-level tuple and the ``register`` the released
code had was dropped, so nothing outside this module could contribute an encoder. Open now, with
the same refusal the other registries have -- a second declaration under a taken name is an error
rather than a silent winner chosen by import order.

A declaration, not a class: the entries are frozen :class:`Encoder` instances, because what an
encoder IS here is data. The loader that turns one into weights is selected by its
:class:`Family`.
"""

for _declared in ENCODERS:
    encoders.add(_declared.name, _declared)

BY_NAME: dict[str, Encoder] = encoders.entries()
"""Encoders by name, a view of :data:`encoders`."""


def register(encoder: Encoder) -> Encoder:
    """Add an encoder declared outside this module.

    Takes the instance rather than being a decorator, since an ``Encoder`` is a value and not a
    class. ``BY_NAME`` is refreshed so the two cannot disagree; it is a snapshot rather than a
    live view because callers iterate it.
    """
    encoders.add(encoder.name, encoder)
    BY_NAME[encoder.name] = encoder
    return encoder


def get(name: str) -> Encoder:
    return encoders.get(name)


def names() -> list[str]:
    return sorted(BY_NAME)
