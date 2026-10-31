# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Turning an ``Encoder`` record into something that embeds images.

One loader per weight family, each returning the same thing: a callable taking a list of PIL
images and returning one row per image. The caller never learns which library produced it.

Torch and the model libraries are imported inside the loaders, so the registry and the experiment
plumbing import and test on a machine with no GPU stack.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .registry import Encoder, Family, Transform

EmbedFn = Callable[[Sequence], np.ndarray]
LoaderResult = tuple[EmbedFn, object]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(encoder: Encoder):
    """The torchvision transform matching this encoder's declared geometry.

    ``normalise`` is an option rather than a constant because it is not universal. Some authors
    feed raw ``ToTensor`` output in their own inference code, and applying ImageNet statistics to
    such a backbone embeds it differently from every published number for that model. ``MOFO`` is the
    one audited encoder whose authors do this, so it carries ``normalise: False``;
    ``tests/test_encoders.py`` also exercises the off case on a synthetic encoder, so the path is
    pinned even if MOFO were ever dropped.
    """
    import torchvision.transforms as T

    if encoder.transform is Transform.STRETCH:
        resize = [T.Resize((encoder.side, encoder.side))]
    else:
        resize = [T.Resize(encoder.side), T.CenterCrop(encoder.side)]
    steps = resize + [T.ToTensor()]
    if encoder.options.get("normalise", True):
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)


@dataclass
class LoadedEncoder:
    """A frozen encoder ready to embed, beside the record it came from.

    ``module`` is the torch module the embedding runs through, exposed so an experiment that needs
    to TRAIN the encoder can reach it. Without it the only route to the weights is the closure of
    ``embed``, which works by accident and breaks whenever a loader is rewritten.
    """

    spec: Encoder
    embed: EmbedFn
    module: object | None = None

    def __call__(self, images: Sequence) -> np.ndarray:
        return self.embed(images)

    def trainable(self):
        """The module to fine-tune, or a clear error saying which loader has not exposed one."""
        if self.module is None:
            raise TypeError(
                f"{self.spec.name} has no trainable module; its loader returns an "
                f"embedding function only"
            )
        return self.module


def _stack(transform, images, device):
    import torch

    return torch.stack([transform(image) for image in images]).to(device)


def _load_timm(encoder: Encoder, device: str) -> LoaderResult:
    import timm
    import torch

    # ``random_init`` builds the SAME architecture with the library's own initialisation and no
    # pretrained weights. It is the T2 control: the architecture, the input pipeline and the
    # pooling are whatever the counterpart uses, and the only thing that changes is whether the
    # model was ever trained. The seed is set before create_model because timm initialises inside
    # it, so seeding afterwards would leave every seed identical.
    random_init = bool(encoder.options.get("random_init"))
    if random_init:
        torch.manual_seed(int(encoder.options.get("seed", 0)))
    kwargs = {"pretrained": not random_init, "num_classes": 0}
    if encoder.options.get("dynamic_img_size", True):
        kwargs["dynamic_img_size"] = True  # a ViT-only argument; CNNs reject it
    model = timm.create_model(encoder.identifier, **kwargs).eval().to(device)
    transform = build_transform(encoder)

    def embed(images):
        with torch.no_grad():
            return model(_stack(transform, images, device)).float().cpu().numpy()

    return embed, model


def _load_open_clip(encoder: Encoder, device: str) -> LoaderResult:
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        encoder.identifier, pretrained=encoder.options.get("pretrained")
    )
    model = model.eval().to(device)

    def embed(images):
        with torch.no_grad():
            batch = torch.stack([preprocess(image) for image in images]).to(device)
            return model.encode_image(batch).float().cpu().numpy()

    return embed, model.visual


def _load_huggingface(encoder: Encoder, device: str) -> LoaderResult:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(encoder.identifier)
    model = AutoModel.from_pretrained(encoder.identifier).eval().to(device)

    def embed(images):
        with torch.no_grad():
            inputs = processor(images=list(images), return_tensors="pt").to(device)
            output = model(**inputs)
            pooled = getattr(output, "pooler_output", None)
            if pooled is None:
                pooled = output.last_hidden_state.mean(dim=1)
            return pooled.float().cpu().numpy()

    return embed, model


def _load_sam(encoder: Encoder, device: str) -> LoaderResult:
    """The SAM vision tower alone, spatially mean-pooled.

    ``AutoModel`` on a SAM checkpoint gives the whole segmentation model, whose forward wants
    prompts and whose output carries masks rather than a hidden state. Only the vision encoder is
    the frozen representation this audit is about, so it is taken directly.

    SAM reads at 1024 pixels, four times the side of every other encoder here. The batch is
    reduced accordingly, which is why the larger SAM sizes are the most expensive to cache.

    The depth is the caller's choice and the registry records it. With ``neck``, the 256-channel
    neck output, the depth at which ``SAM``, ``MedSAM`` and ``UltraSAM`` are cached. Without it,
    the trunk, because the neck gives every SAM size the same 256 channels and a size series needs
    the sizes to differ.
    """
    import torch
    from transformers import SamModel, SamProcessor

    processor = SamProcessor.from_pretrained(encoder.identifier)
    vision = SamModel.from_pretrained(encoder.identifier).vision_encoder.eval().to(device)
    batch_size = encoder.options.get("batch", 4)
    use_neck = encoder.options.get("neck", False)

    def embed(images):
        rows = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                block = list(images)[start : start + batch_size]
                inputs = processor(images=block, return_tensors="pt").to(device)
                output = vision(inputs["pixel_values"], output_hidden_states=not use_neck)
                if use_neck:
                    pooled = output.last_hidden_state.mean(dim=(2, 3))  # (batch, 256, g, g)
                else:
                    pooled = output.hidden_states[-1].mean(dim=(1, 2))  # (batch, g, g, width)
                rows.append(pooled.float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    return embed, vision


def _weights_path(encoder: Encoder) -> str:
    """Where a local checkpoint lives, named by an environment variable.

    Kept out of the registry so the package can be published without one machine's filesystem
    baked into it.
    """
    import os

    variable = encoder.options.get("weights_env")
    path = os.environ.get(variable) if variable else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"{encoder.name} needs its weights; set {variable} to the checkpoint path"
        )
    return path


def _load_fetalclip(encoder: Encoder, device: str) -> LoaderResult:
    """The visual tower of a CLIP checkpoint, with the projection removed."""
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        encoder.identifier, pretrained=None
    )
    state = torch.load(_weights_path(encoder), map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {key.replace("module.", ""): value for key, value in state.items()}

    visual, prefix = model.visual, "visual."
    visual.load_state_dict(
        {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)},
        strict=False,
    )
    visual.proj = None
    visual = visual.eval().to(device)

    def embed(images):
        with torch.no_grad():
            batch = torch.stack([preprocess(image) for image in images]).to(device)
            output = visual(batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            return output.float().cpu().numpy()

    return embed, visual


CHECKPOINT_KEYS = ("model", "state_dict")
"""Wrappers a checkpoint may nest its tensors under, in the order the caches were written with.

``model`` comes first because that is the order ``fp_embed_extra.py`` used when it wrote the
caches. Checking only ``state_dict`` hands the outer dictionary to ``load_state_dict``, which under
``strict=False`` loads a different subset and leaves the rest of the tower at its initialisation --
a loader that runs and returns plausible vectors that are not the cached ones.
"""

CHECKPOINT_PREFIXES = ("module.", "backbone.")
"""Prefixes stripped before matching, as the script that wrote the caches stripped them."""

MAXIMUM_MISSING = 40
"""Above this many unmatched parameters the checkpoint does not fit the skeleton at all."""


def _tensors_in(state: dict) -> dict:
    """The parameter dictionary itself, unwrapped and un-prefixed."""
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
    """A plain ViT-B checkpoint loaded into a timm skeleton, refusing a partial load.

    The counts are checked rather than trusted. ``strict=False`` is required because the released
    checkpoints carry heads the audit does not use, and it is also what lets a key-naming mismatch
    pass silently, so the two have to be separated by counting what matched.
    """
    import timm
    import torch

    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
    tensors = _tensors_in(torch.load(_weights_path(encoder), map_location="cpu", weights_only=True))
    report = model.load_state_dict(tensors, strict=False)
    if len(report.missing_keys) > MAXIMUM_MISSING:
        raise ValueError(
            "%s: %d parameters unmatched, so these weights do not map to "
            "vit_base_patch16_224" % (encoder.name, len(report.missing_keys))
        )
    print(
        "  %s loaded, %d missing, %d unexpected"
        % (encoder.name, len(report.missing_keys), len(report.unexpected_keys)),
        flush=True,
    )
    model = model.eval().to(device)
    transform = build_transform(encoder)

    def embed(images):
        with torch.no_grad():
            return model(_stack(transform, images, device)).float().cpu().numpy()

    return embed, model


def _load_ultrasam(encoder: Encoder, device: str) -> LoaderResult:
    """The UltraSAM vision tower: SAM ViT-B architecture with ultrasound-trained weights.

    The released checkpoint is an mmdet detector; what is loaded here is the vision encoder alone,
    converted tensor-for-tensor onto ``facebook/sam-vit-base`` and loaded ``strict=True`` so a
    silent partial load is impossible. Read at SAM's native 1024 pixels, and pooled from the
    256-channel neck output, which is the same depth as ``SAM`` and ``MedSAM`` in this registry.
    """
    import torch
    from transformers import SamModel

    model = SamModel.from_pretrained(encoder.options["architecture"])
    weights = torch.load(_weights_path(encoder), map_location="cpu", weights_only=True)
    model.vision_encoder.load_state_dict(weights, strict=True)
    vision = model.vision_encoder.eval().to(device)

    transform = build_transform(encoder)
    batch_size = encoder.options.get("batch", 2)

    def embed(images):
        rows = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                block = list(images)[start : start + batch_size]
                # (batch, 256, grid, grid): the neck output, pooled over the grid.
                output = vision(_stack(transform, block, device))[0]
                rows.append(output.mean(dim=(2, 3)).float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    return embed, vision


def _load_mofo(encoder: Encoder, device: str) -> LoaderResult:
    """MOFO's CSWin backbone, through the authors' own model code.

    There is no standalone checkpoint format for this one: the class must come from the released
    repository, whose path is given by an environment variable rather than vendored here. The
    state dict is loaded ``strict=False`` because the released weights carry the task heads this
    audit does not use; the loader reports what was left over rather than discarding it silently.
    """
    import sys

    import torch

    code = _required_path(encoder, "code_env", "the MOFO repository")
    if code not in sys.path:
        sys.path.insert(0, code)
    from model.MOFO import MOFO

    model = MOFO(
        class_num=encoder.options.get("class_num", 10),
        task_prompt=encoder.options.get("task_prompt", "word_embedding"),
    )
    report = model.load_state_dict(
        torch.load(_weights_path(encoder), map_location="cpu", weights_only=True), strict=False
    )
    if report.missing_keys:
        raise RuntimeError(
            f"MOFO weights are missing {len(report.missing_keys)} backbone tensors; "
            f"the checkpoint does not match the model code"
        )
    print("  MOFO loaded, %d unused head tensors" % len(report.unexpected_keys), flush=True)
    model = model.eval().to(device)

    transform = build_transform(encoder)
    batch_size = encoder.options.get("batch", 16)

    class PooledMofo(torch.nn.Module):
        """MOFO's trunk with the pooling its embedding applies.

        The raw model's forward is not the forward that produced the cache: the cache comes from
        the last stage of ``_backbone_encoder``, spatially averaged. Exposing the raw model as the
        trainable module handed fine-tuning a 501,760-wide flattened map where its head expected
        512, and a loader whose frozen and trainable paths disagree is the same fault twice.
        """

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
                rows.append(pooled(_stack(transform, block, device)).float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    return embed, pooled


def _required_path(encoder: Encoder, option: str, what: str) -> str:
    """A filesystem path this encoder needs, named by an environment variable."""
    import os

    variable = encoder.options.get(option)
    path = os.environ.get(variable) if variable else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"{encoder.name} needs {what}; set {variable} to its path")
    return path


USFM_SKELETON = "beit_base_patch16_224"
USFM_OPTIONS = {"use_rel_pos_bias": False, "use_shared_rel_pos_bias": True}
"""USFM is a BEiT, and its relative position bias is SHARED across blocks.

Loaded into ``vit_base_patch16_224`` -- which is what wrote the cached embeddings -- the checkpoint
leaves 13 tensors at random initialisation, including the whole positional embedding and every
attention bias, and 51 of its own tensors have no slot: the shared relative position bias, the
LayerScale pair on each block, and the separately stored q and v biases. The model those features
describe is not USFM.

The skeleton alone is not enough. timm builds a per-block bias table as well as the shared one
unless ``use_rel_pos_bias`` is off, which leaves twelve tables unfilled.
"""

USFM_RENAME = {"norm.": "fc_norm."}
"""The checkpoint calls the final norm ``norm``; timm's BEiT at ``num_classes=0`` calls it
``fc_norm``. That single mismatch shows up twice -- two parameters missing and two unexpected."""

USFM_TOLERATED = ("mask_token",)
"""Masked-image pretraining leftovers with no part in feature extraction."""


def _rename(key: str, mapping: dict) -> str:
    for prefix, replacement in mapping.items():
        if key.startswith(prefix):
            return replacement + key[len(prefix) :]
    return key


def _load_usfm(encoder: Encoder, device: str) -> LoaderResult:
    """USFM in the architecture its checkpoint was trained as, refusing any unmatched parameter."""
    import timm
    import torch

    model = timm.create_model(USFM_SKELETON, pretrained=False, num_classes=0, **USFM_OPTIONS)
    tensors = {
        _rename(key, USFM_RENAME): value
        for key, value in _tensors_in(
            torch.load(_weights_path(encoder), map_location="cpu", weights_only=True)
        ).items()
    }
    report = model.load_state_dict(tensors, strict=False)

    parameters = dict(model.named_parameters())
    unmatched = [key for key in report.missing_keys if key in parameters]
    if unmatched:
        raise ValueError(
            "USFM: %d parameters unmatched (%s). A partial load is what produced the "
            "cached embeddings and it must not happen silently."
            % (len(unmatched), ", ".join(unmatched[:5]))
        )
    leftover = [key for key in report.unexpected_keys if key not in USFM_TOLERATED]
    if leftover:
        raise ValueError(
            "USFM: checkpoint supplies %d tensors with no slot (%s)"
            % (len(leftover), ", ".join(leftover[:5]))
        )

    model = model.eval().to(device)
    transform = build_transform(encoder)

    def embed(images):
        with torch.no_grad():
            return model(_stack(transform, images, device)).float().cpu().numpy()

    return embed, model


LOCAL_LOADERS = {
    "FetalCLIP": _load_fetalclip,
    "UltraSAM": _load_ultrasam,
    "MOFO": _load_mofo,
    "USFM": _load_usfm,
}
"""Local encoders whose loading is specific enough to need its own function."""


def _load_local(encoder: Encoder, device: str) -> LoaderResult:
    return LOCAL_LOADERS.get(encoder.name, _load_checkpoint)(encoder, device)


def _load_diffusion(encoder: Encoder, device: str) -> LoaderResult:
    """A diffusion model read as an encoder; the settings that define the feature live in dift."""
    from .dift import build

    return build(encoder, device)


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
    """Build the embedding callable for one encoder, and the module behind it."""
    loader = _load_sam if encoder.identifier in SAM_CHECKPOINTS else LOADERS[encoder.family]
    embed, module = loader(encoder, device)
    return LoadedEncoder(encoder, embed, module)


REQUIRED_PATHS = ("weights_env", "code_env")
"""Options naming a filesystem path that must exist before an encoder can be loaded."""


def missing_requirements(names: Sequence[str]) -> dict[str, str]:
    """Which of these encoders cannot be loaded, and what each is missing.

    Checks only the cheap preconditions -- the environment variables naming local weights and
    code -- so it can run before anything expensive. It does not prove an encoder will load; it
    catches the failure that is knowable in advance.

    Worth calling first in any job whose expensive stage precedes its first encoder load. The
    translation experiment trains a CycleGAN for half an hour and only then embeds, so an unset
    variable cost the whole run rather than the first second of it.
    """
    import os

    from .registry import get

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
                f"{spec.identifier} is not in the local hub cache and this host "
                f"cannot reach the hub"
            )
    return missing


def _hub_model_available(encoder: Encoder) -> bool:
    """Whether a hub-hosted checkpoint can be obtained without network access.

    Compute nodes frequently have no egress, so a model absent from the local cache fails only
    when the loader reaches it -- which on a job whose expensive stage runs first means losing
    that work. Anything not hosted on a hub is treated as available; its own path check covers it.
    """
    import os

    if encoder.family not in (Family.HUGGINGFACE, Family.TIMM):
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return True

    repository = encoder.identifier.replace("hf-hub:", "")
    if "/" not in repository:
        return True  # a plain timm architecture name, resolved from timm's own registry
    if os.environ.get("HF_HUB_OFFLINE") not in (None, "", "0"):
        return try_to_load_from_cache(repository, "config.json") is not None
    return True


def require_loadable(names: Sequence[str]) -> None:
    """Fail now, naming every encoder that cannot be loaded, rather than on the first one."""
    missing = missing_requirements(names)
    if missing:
        raise SystemExit(
            "cannot load %d encoder(s) before starting:\n%s"
            % (len(missing), "\n".join("  %-12s %s" % item for item in sorted(missing.items())))
        )
