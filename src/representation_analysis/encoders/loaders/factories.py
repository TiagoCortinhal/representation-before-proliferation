# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Load an ``Encoder`` record as a callable that embeds images.

Each weight family has a loader returning a callable from a list of PIL images
to one row per image. Torch and the model libraries are imported inside loaders.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..declarations.base import Encoder, Family
from .transforms import build_transform

EmbedFn = Callable[[Sequence], np.ndarray]
LoaderResult = tuple[EmbedFn, object]


@dataclass
class LoadedEncoder:
    """A loaded encoder, its record and the torch module behind it."""

    spec: Encoder
    embed: EmbedFn
    module: object | None = None
    transform: object | None = None
    """The loader's own input transform, when it cannot be restated."""

    def __call__(self, images: Sequence) -> np.ndarray:
        return self.embed(images)

    def trainable(self):
        """Module to fine-tune. Raises TypeError if the loader exposed none."""
        if self.module is None:
            raise TypeError(
                f"{self.spec.name} has no trainable module; its loader "
                f"returns an embedding function only"
            )
        return self.module


def _stack(transform, images, device):
    import torch

    return torch.stack([transform(image) for image in images]).to(device)


def untrained(encoder: Encoder) -> bool:
    """Whether this record asks for architecture without pretrained weights."""
    return bool(encoder.options.get("random_init"))


def seed_before_construction(encoder: Encoder) -> int:
    """Seed the global generator before building a model."""
    import torch

    seed = int(encoder.options.get("seed", 0))
    torch.manual_seed(seed)
    return seed


def _load_timm(encoder: Encoder, device: str) -> LoaderResult:
    import timm
    import torch

    random_init = untrained(encoder)
    if random_init:
        seed_before_construction(encoder)
    kwargs = {"pretrained": not random_init, "num_classes": 0}
    if encoder.options.get("dynamic_img_size", True):
        kwargs["dynamic_img_size"] = True
    model = timm.create_model(encoder.identifier, **kwargs).eval().to(device)
    transform = build_transform(encoder)

    def embed(images):
        with torch.no_grad():
            stacked = _stack(transform, images, device)
            return model(stacked).float().cpu().numpy()

    return embed, model


def _load_open_clip(encoder: Encoder, device: str) -> LoaderResult:
    import open_clip
    import torch

    if untrained(encoder):
        seed_before_construction(encoder)
        model, _, preprocess = open_clip.create_model_and_transforms(
            encoder.identifier, pretrained=None, load_weights=False
        )
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            encoder.identifier, pretrained=encoder.options.get("pretrained")
        )
    model = model.eval().to(device)

    def embed(images):
        with torch.no_grad():
            batch = torch.stack([preprocess(img) for img in images]).to(device)
            return model.encode_image(batch).float().cpu().numpy()

    return embed, model.visual, preprocess


def _load_huggingface(encoder: Encoder, device: str) -> LoaderResult:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(encoder.identifier)
    if untrained(encoder):
        from transformers import AutoConfig

        seed_before_construction(encoder)
        cfg = AutoConfig.from_pretrained(encoder.identifier)
        model = AutoModel.from_config(cfg)
        model = model.eval().to(device)
    else:
        model = AutoModel.from_pretrained(encoder.identifier).eval().to(device)

    def embed(images):
        with torch.no_grad():
            inputs = processor(
                images=list(images), return_tensors="pt"
            ).to(device)
            output = model(**inputs)
            pooled = getattr(output, "pooler_output", None)
            if pooled is None:
                pooled = output.last_hidden_state.mean(dim=1)
            return pooled.float().cpu().numpy()

    return embed, model


def _load_sam(encoder: Encoder, device: str) -> LoaderResult:
    """SAM vision tower, mean-pooled over space."""
    import torch
    from transformers import SamModel, SamProcessor

    processor = SamProcessor.from_pretrained(encoder.identifier)
    if untrained(encoder):
        from transformers import SamConfig

        seed_before_construction(encoder)
        vision = SamModel(SamConfig.from_pretrained(encoder.identifier))
        vision = vision.vision_encoder.eval().to(device)
    else:
        model = SamModel.from_pretrained(encoder.identifier)
        vision = model.vision_encoder.eval().to(device)
    batch_size = encoder.options.get("batch", 4)
    use_neck = encoder.options.get("neck", False)

    def embed(images):
        rows = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                block = list(images)[start : start + batch_size]
                inputs = processor(images=block, return_tensors="pt").to(device)
                output = vision(
                    inputs["pixel_values"], output_hidden_states=not use_neck
                )
                if use_neck:
                    pooled = output.last_hidden_state.mean(dim=(2, 3))
                else:
                    pooled = output.hidden_states[-1].mean(dim=(1, 2))
                rows.append(pooled.float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    return embed, vision


def _weights_path(encoder: Encoder) -> str:
    """Local checkpoint path from the encoder's ``weights_env`` variable."""
    variable = encoder.options.get("weights_env")
    path = os.environ.get(variable) if variable else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"{encoder.name} needs its weights; set {variable} to checkpoint"
        )
    return path


def _load_fetalclip(encoder: Encoder, device: str) -> LoaderResult:
    """Visual tower of a CLIP checkpoint without the projection."""
    import open_clip
    import torch

    if untrained(encoder):
        seed_before_construction(encoder)
    model, _, preprocess = open_clip.create_model_and_transforms(
        encoder.identifier,
        pretrained=None,
        **({"load_weights": False} if untrained(encoder) else {}),
    )
    visual = model.visual
    if not untrained(encoder):
        state = torch.load(
            _weights_path(encoder), map_location="cpu", weights_only=True
        )
        state = state.get("state_dict", state)
        state = {
            key.replace("module.", ""): value for key, value in state.items()
        }
        prefix = "visual."
        visual.load_state_dict(
            {
                key[len(prefix) :]: value
                for key, value in state.items()
                if key.startswith(prefix)
            },
            strict=False,
        )
    visual.proj = None
    visual = visual.eval().to(device)

    def embed(images):
        with torch.no_grad():
            batch = torch.stack([preprocess(img) for img in images]).to(device)
            output = visual(batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            return output.float().cpu().numpy()

    return embed, visual


CHECKPOINT_KEYS = ("model", "state_dict")
CHECKPOINT_PREFIXES = ("module.", "backbone.")
MAXIMUM_MISSING = 40


def _tensors_in(state: dict) -> dict:
    """Unwrap a checkpoint and strip prefixes from its tensor names."""
    for key in CHECKPOINT_KEYS:
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    unwrapped = {}
    for key, value in state.items():
        for prefix in CHECKPOINT_PREFIXES:
            key = key.replace(prefix, "")
        unwrapped[key] = value
    return unwrapped


def _load_checkpoint(encoder: Encoder, device: str) -> LoaderResult:
    """Plain ViT-B checkpoint in a timm skeleton."""
    import timm
    import torch

    if untrained(encoder):
        seed_before_construction(encoder)
    model = timm.create_model(
        "vit_base_patch16_224", pretrained=False, num_classes=0
    )
    if not untrained(encoder):
        tensors = _tensors_in(
            torch.load(
                _weights_path(encoder), map_location="cpu", weights_only=True
            )
        )
        report = model.load_state_dict(tensors, strict=False)
        if len(report.missing_keys) > MAXIMUM_MISSING:
            raise ValueError(
                f"{encoder.name}: {len(report.missing_keys)} parameters "
                "unmatched, so these weights do not map to vit_base_patch16_224"
            )
    model = model.eval().to(device)
    transform = build_transform(encoder)

    def embed(images):
        with torch.no_grad():
            stacked = _stack(transform, images, device)
            return model(stacked).float().cpu().numpy()

    return embed, model


def _load_ultrasam(encoder: Encoder, device: str) -> LoaderResult:
    """UltraSAM: SAM ViT-B with converted ultrasound weights."""
    import torch
    from transformers import SamModel

    if untrained(encoder):
        from transformers import SamConfig

        seed_before_construction(encoder)
        arch = encoder.options["architecture"]
        model = SamModel(SamConfig.from_pretrained(arch))
    else:
        model = SamModel.from_pretrained(encoder.options["architecture"])
        weights = torch.load(
            _weights_path(encoder), map_location="cpu", weights_only=True
        )
        model.vision_encoder.load_state_dict(weights, strict=True)
    vision = model.vision_encoder.eval().to(device)
    transform = build_transform(encoder)
    batch_size = encoder.options.get("batch", 2)

    def embed(images):
        rows = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                block = list(images)[start : start + batch_size]
                stacked = _stack(transform, block, device)
                output = vision(stacked)[0]
                rows.append(output.mean(dim=(2, 3)).float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    return embed, vision


def _required_path(encoder: Encoder, option: str, what: str) -> str:
    """Existing path named by the environment variable in options."""
    variable = encoder.options.get(option)
    path = os.environ.get(variable) if variable else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"{encoder.name} needs {what}; set {variable} to its path"
        )
    return path


def _load_mofo(encoder: Encoder, device: str) -> LoaderResult:
    """MOFO CSWin backbone, built with authors' code from MOFO_CODE."""
    import sys
    import torch

    code = _required_path(encoder, "code_env", "the MOFO repository")
    if code not in sys.path:
        sys.path.insert(0, code)
    from model.MOFO import MOFO

    if untrained(encoder):
        seed_before_construction(encoder)
    model = MOFO(
        class_num=encoder.options.get("class_num", 10),
        task_prompt=encoder.options.get("task_prompt", "word_embedding"),
    )
    if not untrained(encoder):
        weights = torch.load(
            _weights_path(encoder), map_location="cpu", weights_only=True
        )
        report = model.load_state_dict(weights, strict=False)
        if report.missing_keys:
            raise RuntimeError(
                f"MOFO weights missing {len(report.missing_keys)} backbone "
                "tensors; checkpoint does not match model code"
            )
    model = model.eval().to(device)
    transform = build_transform(encoder)
    batch_size = encoder.options.get("batch", 16)

    class PooledMofo(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, batch):
            return self.inner._backbone_encoder(batch)[-1].mean(dim=(2, 3))

    pooled = PooledMofo(model)

    def embed(images):
        rows = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                block = list(images)[start : start + batch_size]
                stacked = _stack(transform, block, device)
                rows.append(pooled(stacked).float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    return embed, pooled


USFM_SKELETON = "beit_base_patch16_224"
USFM_OPTIONS = {"use_rel_pos_bias": False, "use_shared_rel_pos_bias": True}
USFM_RENAME = {"norm.": "fc_norm."}
USFM_TOLERATED = ("mask_token",)
USFM_DERIVED = ("rel_pos_bias.relative_position_index",)


def _derived_match(model, tensors: dict, name: str) -> bool:
    import torch

    mine = dict(model.named_buffers()).get(name)
    theirs = tensors.get(name)
    if mine is None or theirs is None or mine.shape != theirs.shape:
        return False
    return bool(torch.equal(mine.cpu().to(theirs.dtype), theirs.cpu()))


def _rename(key: str, mapping: dict) -> str:
    for prefix, replacement in mapping.items():
        if key.startswith(prefix):
            return replacement + key[len(prefix) :]
    return key


def _load_usfm(encoder: Encoder, device: str) -> LoaderResult:
    """USFM as a BEiT. Any unmatched parameter or unused tensor raises."""
    import timm
    import torch

    if untrained(encoder):
        seed_before_construction(encoder)
    model = timm.create_model(
        USFM_SKELETON, pretrained=False, num_classes=0, **USFM_OPTIONS
    )
    if not untrained(encoder):
        raw_tensors = _tensors_in(
            torch.load(
                _weights_path(encoder), map_location="cpu", weights_only=True
            )
        )
        tensors = {
            _rename(key, USFM_RENAME): value
            for key, value in raw_tensors.items()
        }
        report = model.load_state_dict(tensors, strict=False)
        params = dict(model.named_parameters())
        unmatched = [k for k in report.missing_keys if k in params]
        if unmatched:
            raise ValueError(
                f"USFM: {len(unmatched)} parameters unmatched "
                f"({', '.join(unmatched[:5])})"
            )
        mismatched = [
            k
            for k in report.unexpected_keys
            if k in USFM_DERIVED and not _derived_match(model, tensors, k)
        ]
        if mismatched:
            raise ValueError(
                f"USFM: {len(mismatched)} derived buffers disagree with "
                f"model ({', '.join(mismatched[:5])})"
            )
        leftover = [
            k
            for k in report.unexpected_keys
            if k not in USFM_TOLERATED and k not in USFM_DERIVED
        ]
        if leftover:
            raise ValueError(
                f"USFM: checkpoint supplies {len(leftover)} unexpected tensors "
                f"({', '.join(leftover[:5])})"
            )
    model = model.eval().to(device)
    transform = build_transform(encoder)

    def embed(images):
        with torch.no_grad():
            stacked = _stack(transform, images, device)
            return model(stacked).float().cpu().numpy()

    return embed, model


LOCAL_LOADERS = {
    "FetalCLIP": _load_fetalclip,
    "UltraSAM": _load_ultrasam,
    "MOFO": _load_mofo,
    "USFM": _load_usfm,
}


def _load_local(encoder: Encoder, device: str) -> LoaderResult:
    """Dispatch to encoder's own local builder by its base name."""
    name = encoder.name
    random_suffix = "-random"
    if name.endswith(random_suffix):
        name = name[: -len(random_suffix)]
    return LOCAL_LOADERS.get(name, _load_checkpoint)(encoder, device)


def _load_diffusion(encoder: Encoder, device: str) -> LoaderResult:
    from ..custom.dift import build as build_dift

    return build_dift(encoder, device)


LOADERS = {
    Family.TIMM: _load_timm,
    Family.OPEN_CLIP: _load_open_clip,
    Family.HUGGINGFACE: _load_huggingface,
    Family.LOCAL: _load_local,
    Family.DIFFUSION: _load_diffusion,
}

SAM_CHECKPOINTS = (
    "facebook/sam-vit-base",
    "facebook/sam-vit-large",
    "facebook/sam-vit-huge",
    "flaviagiammarino/medsam-vit-base",
)


def load(encoder: Encoder, device: str = "cuda") -> LoadedEncoder:
    """Load one encoder."""
    loader = (
        _load_sam
        if encoder.identifier in SAM_CHECKPOINTS
        else LOADERS[encoder.family]
    )
    embed, module, *rest = loader(encoder, device)
    return LoadedEncoder(encoder, embed, module, rest[0] if rest else None)


REQUIRED_PATHS = ("weights_env", "code_env")


def missing_requirements(names: Sequence[str]) -> dict[str, str]:
    """What each encoder that cannot be loaded is missing."""
    from ..declarations.catalog import get

    missing = {}
    for name in names:
        spec = get(name)
        for option in REQUIRED_PATHS:
            variable = spec.options.get(option)
            if not variable:
                continue
            path = os.environ.get(variable)
            if not path:
                missing[name] = f"{variable} is not set"
            elif not os.path.exists(path):
                missing[name] = f"{variable}={path} does not exist"
        if name not in missing and not _hub_model_available(spec):
            missing[name] = (
                f"{spec.identifier} is not in local hub cache and host "
                "cannot reach hub"
            )
    return missing


def _hub_model_available(encoder: Encoder) -> bool:
    """False only if HF_HUB_OFFLINE is set and hub checkpoint is not cached."""
    if encoder.family not in (Family.HUGGINGFACE, Family.TIMM):
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return True

    repo = encoder.identifier.replace("hf-hub:", "")
    if "/" not in repo:
        return True
    if os.environ.get("HF_HUB_OFFLINE") not in (None, "", "0"):
        return try_to_load_from_cache(repo, "config.json") is not None
    return True


def require_loadable(names: Sequence[str]) -> None:
    """Exit if any encoder cannot be loaded, naming each."""
    missing = missing_requirements(names)
    if missing:
        lines = "\n".join(
            f"  {k:<12} {v}" for k, v in sorted(missing.items())
        )
        raise SystemExit(f"cannot load {len(missing)} encoder(s):\n{lines}")
