# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Which encoders are audited, and how each one turns an image into a vector.

Every encoder is described by one ``Encoder`` record rather than by a branch in an embedding
script. That matters for more than tidiness: the encoders do NOT share a preprocessing transform,
and treating them alike silently changes what a pixel means.

Three transform geometries are present:

* ``stretch`` resizes to a fixed square, destroying aspect and discarding nothing;
* ``shorter_side_crop`` resizes the shorter side and centre-crops, preserving aspect and
  discarding the long axis;
* the same, at 518 pixels rather than 224.

A frame of L millimetres therefore lands at a different pixel size depending on which encoder
reads it, and ``Encoder.effective_spacing`` is the only correct way to ask what that size is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Transform(str, Enum):
    """How a native frame becomes an input tensor."""

    STRETCH = "stretch"
    SHORTER_SIDE_CROP = "shorter_side_crop"


class Family(str, Enum):
    """Where the weights come from, which decides how they are loaded."""

    TIMM = "timm"
    OPEN_CLIP = "open_clip"
    HUGGINGFACE = "huggingface"
    LOCAL = "local"
    DIFFUSION = "diffusion"


UNRECORDED = "unrecorded"
"""No claim, rather than a guess. A grouping skips a model whose field is this."""


@dataclass(frozen=True)
class Encoder:
    """One frozen encoder: its weights, its output width, and its input geometry."""

    name: str
    family: Family
    identifier: str
    dim: int
    transform: Transform = Transform.STRETCH
    side: int = 224
    options: dict = field(default_factory=dict)

    # What the model IS, as against how it is loaded. These used to live in three dicts in
    # `experiments/stitching.py` and a tuple in `scripts/summarise_phase2.py`, keyed by name, so a
    # model was described in four places and nothing kept them in agreement -- which is how MOFO
    # came to be labelled self-distillation in one of them while its authors call it a
    # segmentation model. One record per model, and adding a model is one entry.
    architecture: str = UNRECORDED
    objective: str = UNRECORDED
    domain: str = UNRECORDED
    fine_tuned: bool = True
    """False for a model the fine-tuning arm excludes, with the reason in its model card."""

    def effective_spacing(self, spacing: float, width: int, height: int) -> tuple[float, float]:
        """Millimetres per pixel of this encoder's input, horizontally and vertically.

        Equal for a shorter-side resize, unequal for a stretch.
        """
        if self.transform is Transform.STRETCH:
            return spacing * width / self.side, spacing * height / self.side
        resized = spacing * min(width, height) / self.side
        return resized, resized

    def kept_fraction(self, width: int, height: int) -> float:
        """The fraction of the frame's area that survives the transform."""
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
"""The set the audit covers, named once so a table cannot silently gain or lose a model.

**Sixteen models, because the paper reports sixteen.** Every count in it is tied to this tuple:
14/16, 15/16, 16/16, the 120 unordered pairs, the 0.88 retention, the 0.94-against-0.83 asymmetry.
The size series added for the scaling experiment brings the registry to 26, so anything feeding a
table in the paper restricts to this tuple and anything reported over the larger set says so.

Obtaining the weights. Eleven download themselves from a hub on first use. ``FetalCLIP``, ``USFM``,
``UltraSAM`` and ``SD-DIFT`` need a local checkpoint named by an environment variable. ``MOFO``
needs both a checkpoint (``MOFO_WEIGHTS``) and the authors' own model code (``MOFO_CODE``), because
its CSWin class is not vendorable here -- so it is the one model this package cannot make
self-contained, and README.md says what to fetch. It is audited all the same: dropping the single
model that breaks the pattern would be a selection, not a simplification. MOFO decodes the plane
better than the scanner and its neighbourhoods follow the plane, which is exactly why it stays in
every count.
"""

PAPER_SIXTEEN = PAPER_AUDIT
"""Kept as an alias: the earlier name is used by result files already written."""

ENCODERS: tuple[Encoder, ...] = (
    Encoder(
        "FetalCLIP",
        Family.LOCAL,
        "ViT-L-14",
        1024,
        CROP,
        options={"weights_env": "FETALCLIP_WEIGHTS", "visual_only": True},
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
        architecture="ViT",
        objective="self-distillation",
        domain="biomedical",
    ),
    Encoder(
        "DINOv2",
        Family.TIMM,
        "hf-hub:timm/vit_small_patch14_dinov2.lvd142m",
        384,
        architecture="ViT",
        objective="self-distillation",
        domain="natural",
    ),
    Encoder(
        "DINOv2-B",
        Family.TIMM,
        "hf-hub:timm/vit_base_patch14_dinov2.lvd142m",
        768,
        architecture="ViT",
        objective="self-distillation",
        domain="natural",
    ),
    Encoder(
        "MAE-B",
        Family.TIMM,
        "hf-hub:timm/vit_base_patch16_224.mae",
        768,
        architecture="ViT",
        objective="masked-image",
        domain="natural",
    ),
    Encoder(
        "Sup-ViT-B",
        Family.TIMM,
        "hf-hub:timm/vit_base_patch16_224.augreg2_in21k_ft_in1k",
        768,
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
        architecture="CNN",
        objective="supervised-classification",
        domain="natural",
    ),
    # A BEiT, not a plain ViT. The identifier said vit-base and the loader built one, which left
    # the positional embedding and every attention bias at random initialisation. See _load_usfm.
    Encoder(
        "USFM",
        Family.LOCAL,
        "usfm-beit-base",
        768,
        options={"weights_env": "USFM_WEIGHTS"},
        architecture="ViT",
        objective="masked-image",
        domain="ultrasound",
    ),
    # The two ultrasound models from the Barrientos benchmark that are neither on a hub nor a
    # plain checkpoint. Both need a path from the environment; neither is vendored here.
    Encoder(
        "UltraSAM",
        Family.LOCAL,
        "ultrasam-vit-base",
        256,
        side=1024,
        # NOTE the name clash: `options["architecture"]` below is the LOADER's identifier,
        # "facebook/sam-vit-base", and this `architecture` is what the model IS for grouping.
        architecture="ViT",
        objective="segmentation",
        domain="ultrasound",
        options={
            "weights_env": "ULTRASAM_WEIGHTS",
            "architecture": "facebook/sam-vit-base",
            "batch": 2,
            "finetune_batch": 1,
            # Declared, not inferred. _load_ultrasam already pools the 256-channel neck
            # with output.mean(dim=(2, 3)) -- the same depth as SAM and MedSAM -- but it
            # hardcoded that instead of reading the option, so the registry said dim 256
            # while anything keying on "neck" would have pooled the 768-wide trunk. The
            # embedding path is unchanged; this is what lets fine-tuning reproduce it.
            "neck": True,
        },
    ),
    # finetune_batch is 1 for all three SAM-family entries, and "batch" is 4. The claim that they
    # "embed fine at the default" was WRONG for the fine-tuning path: embed_cohort builds the
    # caches at its own batch, but training.embed_all re-embeds after adaptation and took 32, so
    # every SAM-family cell finished its epochs and died in the embedding pass. Embedding runs
    # under no_grad, so 4 is ample where training needs 1; a gradient step at a 1024-pixel input also keeps every
    # activation for the backward pass, and the decomposed relative-position attention then asks
    # for a 24 GiB tensor. Measured: every SAM, MedSAM and UltraSAM fold died of CUDA OOM on a
    # 32 GiB V100S before this was declared.
    # MOFO takes raw ToTensor input: its authors apply no ImageNet normalisation in their own
    # inference code, and adding it would embed the model differently from every published number.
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
        architecture="ViT",
        objective="segmentation",
        domain="fetal-ultrasound",
    ),
    # SAM is read at two depths and the two are NOT interchangeable. ``SAM`` and ``MedSAM`` take
    # the 256-channel neck output, the depth every SAM-family cache in this package uses and
    # number already in the paper describes. ``SAM-B`` below takes the trunk, because the neck
    # projects all three sizes to the same 256 channels and would flatten the size series. They
    # are separate names so a cache of one can never be scored as the other.
    Encoder(
        "SAM",
        Family.HUGGINGFACE,
        "facebook/sam-vit-base",
        256,
        side=1024,
        options={"neck": True, "finetune_batch": 1, "batch": 4},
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
        architecture="ViT",
        objective="segmentation",
        domain="biomedical",
    ),
    # One denoising step read at the mid block. The snapshot is populated out of band and named by
    # SD_DIFT_WEIGHTS rather than resolved from the hub.
    #
    # sd-turbo, NOT stable-diffusion-2-1-base. The script that wrote the cache defaults to
    # sd-turbo; its own docstring says 2-1-base, and this entry had copied the docstring. The two
    # are not interchangeable -- sd-turbo is adversarially distilled for one to four steps, so a
    # feature read at t=100 is not the same representation as 2-1-base would give at t=100.
    # Read at 512, which is what wrote the cache, not the 224 the default would give. The VAE
    # downsamples by eight, so the side decides the latent grid the mid block sees and is part of
    # the representation rather than a preprocessing detail.
    #
    # The cache itself is NOT reproducible: the script that wrote it drew the noise with an
    # unseeded randn_like, so those features are one sample from a distribution. This loader seeds
    # it, which makes future embeddings reproducible and by construction different from the cache.
    Encoder(
        "SD-DIFT",
        Family.DIFFUSION,
        "stabilityai/sd-turbo",
        1280,
        side=512,
        options={"weights_env": "SD_DIFT_WEIGHTS", "timestep": 100, "block": "mid", "batch": 16},
        architecture="UNet",
        objective="denoising",
        domain="natural",
        fine_tuned=False,
    ),
    # The size series experiment 7 needs. Listed here rather than in a separate table so that a
    # model used by two experiments is described once, and so the transform geometry of a larger
    # sibling cannot silently drift from its family.
    Encoder("DINOv2-L", Family.TIMM, "hf-hub:timm/vit_large_patch14_dinov2.lvd142m", 1024),
    Encoder(
        "CLIP-LAION-L",
        Family.OPEN_CLIP,
        "ViT-L-14",
        768,
        CROP,
        options={"pretrained": "laion2b_s32b_b82k"},
    ),
    Encoder("MAE-L", Family.TIMM, "hf-hub:timm/vit_large_patch16_224.mae", 1024),
    Encoder("MAE-H", Family.TIMM, "hf-hub:timm/vit_huge_patch14_224.mae", 1280),
    Encoder("SAM-B", Family.HUGGINGFACE, "facebook/sam-vit-base", 768, side=1024),
    Encoder("SAM-L", Family.HUGGINGFACE, "facebook/sam-vit-large", 1024, side=1024),
    Encoder("SAM-H", Family.HUGGINGFACE, "facebook/sam-vit-huge", 1280, side=1024),
    Encoder(
        "ConvNeXt-T",
        Family.TIMM,
        "convnext_tiny.fb_in22k_ft_in1k",
        768,
        options={"dynamic_img_size": False},
    ),
    Encoder(
        "ConvNeXt-S",
        Family.TIMM,
        "convnext_small.fb_in22k_ft_in1k",
        768,
        options={"dynamic_img_size": False},
    ),
    Encoder(
        "ConvNeXt-L",
        Family.TIMM,
        "convnext_large.fb_in22k_ft_in1k",
        1536,
        options={"dynamic_img_size": False},
    ),
)
"""Every encoder this package can load: the audited fifteen, then the size series.

The audited set is ``PAPER_AUDIT``, not this tuple. The extra entries here -- ``DINOv2-L``,
``CLIP-LAION-L``, ``MAE-L``, ``MAE-H``, ``SAM-B/L/H`` and ``ConvNeXt-T/S/L`` -- exist for the
scaling experiment, which asks whether the acquisition axis grows with capacity. They are
deliberately NOT in ``PAPER_AUDIT``: a count taken over this tuple would silently report 25.

Every loader is defined in this package, so a reader needs nothing but a checkpoint. ``register``
is the extension point for an encoder of your own; nothing in this package calls it.
"""

BY_NAME: dict[str, Encoder] = {encoder.name: encoder for encoder in ENCODERS}


def register(encoder: Encoder) -> None:
    """Add an encoder defined elsewhere, so an experiment can use it by name."""
    BY_NAME[encoder.name] = encoder


def get(name: str) -> Encoder:
    if name not in BY_NAME:
        raise KeyError(f"unknown encoder {name!r}; known: {sorted(BY_NAME)}")
    return BY_NAME[name]


def names() -> list[str]:
    return sorted(BY_NAME)
