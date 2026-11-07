# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Load an ``Encoder`` record as a callable that embeds images.

Each weight family has a loader returning a callable from a list of PIL images to one row per
image. Torch and the model libraries are imported inside the loaders.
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
    """Torchvision transform for the encoder's geometry, with ImageNet normalisation by default.

    ``normalise: False`` (``MOFO``) skips the normalisation.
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
    """A loaded encoder, its record and the torch module behind it (for fine-tuning)."""

    spec: Encoder
    embed: EmbedFn
    module: object | None = None
    transform: object | None = None
    """The loader's OWN input transform, when it has one that ``build_transform`` cannot restate.

    Only open_clip sets this. Its preprocessing comes from the library, not from our geometry
    table, and it used to stay inside the loader's closure -- so anything that needed pixels
    outside ``embed`` rebuilt them with ``build_transform`` and got a DIFFERENT crop and
    normalisation than the embedding it was about to be compared with. A dense map computed that
    way is not the spatial form of its own pooled row.
    """

    def __call__(self, images: Sequence) -> np.ndarray:
        return self.embed(images)

    def trainable(self):
        """Module to fine-tune. Raises ``TypeError`` if the loader exposed none."""
        if self.module is None:
            raise TypeError(
                f"{self.spec.name} has no trainable module; its loader returns an "
                f"embedding function only"
            )
        return self.module


def _stack(transform, images, device):
    import torch

    return torch.stack([transform(image) for image in images]).to(device)


def untrained(encoder: Encoder) -> bool:
    """Whether this record asks for the architecture without its pretrained weights.

    Read by every loader, not only ``_load_timm``. It used to be read there alone, which meant
    ``EncoderZoo.random_spec`` produced a record the other eight loaders silently ignored: they
    constructed from pretrained weights and returned them without error, so an untrained floor was
    the encoder itself for ten of the sixteen. Measured before the fix, embedding one fixed image
    twice, ``SAM`` and ``BiomedCLIP`` were byte-identical with and without ``random_init`` while
    the timm control differed by 1.644.
    """
    return bool(encoder.options.get("random_init"))


def seed_before_construction(encoder: Encoder) -> int:
    """Seed the global generator and return the seed, to be called BEFORE building a model.

    Every library initialises inside its constructor, so seeding afterwards leaves two
    counterparts that differ only in their seed identical, which turns a two-seed floor back into
    a one-seed floor without any symptom. Two backbones in this registry are shared and depend on
    this: ``vit_base_patch16_224`` carries MAE-B and Sup-ViT-B, and ``sam-vit-base`` carries SAM,
    MedSAM and UltraSAM.
    """
    import torch

    seed = int(encoder.options.get("seed", 0))
    torch.manual_seed(seed)
    return seed


def _load_timm(encoder: Encoder, device: str) -> LoaderResult:
    import timm
    import torch

    # random_init: same architecture and pooling without pretrained weights (untrained control).
    # timm initialises inside create_model, so seed first.
    random_init = untrained(encoder)
    if random_init:
        seed_before_construction(encoder)
    kwargs = {"pretrained": not random_init, "num_classes": 0}
    if encoder.options.get("dynamic_img_size", True):
        kwargs["dynamic_img_size"] = True  # ViT only
    model = timm.create_model(encoder.identifier, **kwargs).eval().to(device)
    transform = build_transform(encoder)

    def embed(images):
        with torch.no_grad():
            return model(_stack(transform, images, device)).float().cpu().numpy()

    return embed, model


def _load_open_clip(encoder: Encoder, device: str) -> LoaderResult:
    import open_clip
    import torch

    # ``load_weights=False``, not ``pretrained=None``. For an ``hf-hub:`` identifier -- which is
    # what BiomedCLIP is -- open_clip resolves both the config AND the checkpoint from the hub, so
    # ``pretrained=None`` still returns the published weights: measured, two such calls agree on
    # all 151 visual tensors. ``load_weights=False`` randomises all 151 with keys and shapes
    # unchanged. This is the one family where the obvious spelling of "no weights" is wrong, and
    # it is wrong silently, which is how BiomedCLIP alone still failed the check after the first
    # pass of this fix. The preprocessing still comes from open_clip either way, so a counterpart
    # inherits whatever resize or crop the library applies rather than a restatement of it.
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
            batch = torch.stack([preprocess(image) for image in images]).to(device)
            return model.encode_image(batch).float().cpu().numpy()

    return embed, model.visual, preprocess


def _load_huggingface(encoder: Encoder, device: str) -> LoaderResult:
    import torch
    from transformers import AutoImageProcessor, AutoModel

    # The processor is taken from the hub in both cases: it carries the resize and normalisation,
    # which are preprocessing rather than weights, and a counterpart that preprocessed differently
    # from its trained twin would not be a floor for it.
    processor = AutoImageProcessor.from_pretrained(encoder.identifier)
    if untrained(encoder):
        from transformers import AutoConfig

        seed_before_construction(encoder)
        model = AutoModel.from_config(AutoConfig.from_pretrained(encoder.identifier))
        model = model.eval().to(device)
    else:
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
    """SAM vision tower, mean-pooled over space.

    With the ``neck`` option the 256-channel neck output is pooled, otherwise the trunk.
    """
    import torch
    from transformers import SamModel, SamProcessor

    processor = SamProcessor.from_pretrained(encoder.identifier)
    # Built from the config alone when untrained, so no checkpoint is read. Three encoders share
    # sam-vit-base, so their counterparts differ only by the seed set before construction.
    if untrained(encoder):
        from transformers import SamConfig

        seed_before_construction(encoder)
        vision = SamModel(SamConfig.from_pretrained(encoder.identifier))
        vision = vision.vision_encoder.eval().to(device)
    else:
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
    """Local checkpoint path from the encoder's ``weights_env`` variable."""
    import os

    variable = encoder.options.get("weights_env")
    path = os.environ.get(variable) if variable else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"{encoder.name} needs its weights; set {variable} to the checkpoint path"
        )
    return path


def _load_fetalclip(encoder: Encoder, device: str) -> LoaderResult:
    """Visual tower of a CLIP checkpoint without the projection."""
    import open_clip
    import torch

    # This loader already builds at open_clip's own initialisation and loads the checkpoint into
    # the result, so the untrained counterpart is this same path with the load skipped -- and it
    # needs no checkpoint, which is why it can be built on a machine that has none.
    if untrained(encoder):
        seed_before_construction(encoder)
    # load_weights=False only matters if this identifier ever becomes an hf-hub reference; for a
    # plain architecture name pretrained=None already randomises. Passed anyway so that the two
    # open_clip loaders say "no weights" the same way.
    model, _, preprocess = open_clip.create_model_and_transforms(
        encoder.identifier, pretrained=None,
        **({"load_weights": False} if untrained(encoder) else {}),
    )
    visual = model.visual
    if not untrained(encoder):
        state = torch.load(_weights_path(encoder), map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        state = {key.replace("module.", ""): value for key, value in state.items()}

        prefix = "visual."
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
"""Keys a checkpoint may nest its tensors under, tried in this order (it affects what loads)."""

CHECKPOINT_PREFIXES = ("module.", "backbone.")
"""Prefixes stripped from tensor names."""

MAXIMUM_MISSING = 40
"""Maximum unmatched parameters before a checkpoint is rejected."""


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
    """Plain ViT-B checkpoint in a timm skeleton.

    Loaded with ``strict=False`` (checkpoints carry unused heads) and capped at
    :data:`MAXIMUM_MISSING` unmatched parameters.
    """
    import timm
    import torch

    if untrained(encoder):
        seed_before_construction(encoder)
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
    if not untrained(encoder):
        tensors = _tensors_in(
            torch.load(_weights_path(encoder), map_location="cpu", weights_only=True)
        )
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
    """UltraSAM: SAM ViT-B with converted ultrasound weights, pooled from the 256-channel neck.

    The weights come from :mod:`acquisition_audit.encoders.ultrasam` and load with ``strict=True``.
    """
    import torch
    from transformers import SamModel

    if untrained(encoder):
        # From the architecture's config, so no converted checkpoint is needed. UltraSAM is the
        # third encoder on sam-vit-base, hence the third distinct seed.
        from transformers import SamConfig

        seed_before_construction(encoder)
        model = SamModel(SamConfig.from_pretrained(encoder.options["architecture"]))
    else:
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
                # Neck output (batch, 256, grid, grid), pooled over the grid.
                output = vision(_stack(transform, block, device))[0]
                rows.append(output.mean(dim=(2, 3)).float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    return embed, vision


def _load_mofo(encoder: Encoder, device: str) -> LoaderResult:
    """MOFO's CSWin backbone, built with the authors' code from ``MOFO_CODE``.

    Loaded with ``strict=False`` for the unused task heads. Any missing tensor raises.
    """
    import sys

    import torch

    code = _required_path(encoder, "code_env", "the MOFO repository")
    if code not in sys.path:
        sys.path.insert(0, code)
    from model.MOFO import MOFO

    # The counterpart needs the code but NOT the checkpoint: the class is constructed here and
    # tensors are loaded into it below, so skipping that load is the untrained twin.
    if untrained(encoder):
        seed_before_construction(encoder)
    model = MOFO(
        class_num=encoder.options.get("class_num", 10),
        task_prompt=encoder.options.get("task_prompt", "word_embedding"),
    )
    if not untrained(encoder):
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
        """Mean-pooled last ``_backbone_encoder`` stage, for embedding and fine-tuning."""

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
    """Existing path named by the environment variable in ``options[option]``."""
    import os

    variable = encoder.options.get(option)
    path = os.environ.get(variable) if variable else None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"{encoder.name} needs {what}; set {variable} to its path")
    return path


USFM_SKELETON = "beit_base_patch16_224"
USFM_OPTIONS = {"use_rel_pos_bias": False, "use_shared_rel_pos_bias": True}
"""USFM is a BEiT with one relative position bias shared across blocks.

A plain ``vit_base_patch16_224`` would leave 13 tensors random and 51 checkpoint tensors unused.
``use_rel_pos_bias`` is off since the checkpoint has no per-block bias tables.
"""

USFM_RENAME = {"norm.": "fc_norm."}
"""The final ``norm`` is ``fc_norm`` in timm's BEiT at ``num_classes=0``."""

USFM_TOLERATED = ("mask_token",)
"""Checkpoint tensors with no role in feature extraction, waved through by name.

``mask_token`` belongs to the masked-image pretraining objective and nothing downstream reads
it."""

USFM_DERIVED = ("rel_pos_bias.relative_position_index",)
"""Checkpoint tensors the model RECOMPUTES from its own geometry, checked rather than tolerated.

This key used to sit in :data:`USFM_TOLERATED`, which was enough to make the load succeed and
too weak to be worth much: tolerating a tensor says "ignore this", and a tolerated key hides a
genuine geometry mismatch just as effectively as it hides a harmless one. timm registers the
relative-position index with ``persistent=False`` and rebuilds the identical int64 (197, 197)
table from the window size, so the checkpoint's copy can be compared against the model's own.

Recomputing says "this is derivable AND the file agrees", which is the stronger claim. If the
checkpoint were for a different window size the index table would differ and the load would now
fail, where before it would have loaded a skeleton of the wrong geometry in silence.

Ported from an uncommitted parallel fix (`wip/usfm-derived-2026-10-27` in the repro_block_m
worktree); the rest of that line is not merged, because it predates both the tolerated-key fix
and the ``_load_local`` dispatch fix."""
"""Checkpoint tensors with no slot in the model that are not a sign of a wrong architecture.

Both are non-parameters. ``rel_pos_bias.relative_position_index`` is the integer lookup table a
relative-position bias uses to index its own learned parameters, and timm 1.0.30 registers it with
``persistent=False``, so it is absent from the model state dict and the checkpoint's copy lands in
``unexpected_keys``. Without this entry the published USFM checkpoint cannot be loaded at all under
the timm version ``envs/refactor.yml`` pins, which is to say the release could not reproduce its
own USFM column.

Tolerating it is verified rather than argued. The model's own buffer is int64 (197, 197) and
``torch.equal`` to the checkpoint's copy, the load is otherwise complete at 0 missing keys and 0
unmatched parameters, and ``out_controls/usfm_timm_check.json`` records 200 cohort frames embedded
under timm 1.0.30 at a maximum cosine distance of 2.5e-08 against the shipped cache, with
``reproduces_shipped_cache: true``. The guard itself stays: only these two keys are exempt, and the
error now prints the tolerated set so the next version-coupled buffer is diagnosable from the
message."""
"""Pretraining tensors unused for feature extraction."""


def _derived_match(model, tensors: dict, name: str) -> bool:
    """Whether ``tensors[name]`` equals the buffer ``model`` derived for itself under that name.

    Compared exactly, not approximately: these are integer index tables. A name the model carries
    no buffer for, or a buffer of a different shape or value, is not a match and so is not
    tolerated by the caller.
    """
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

    # The BEiT skeleton is built here and the checkpoint is loaded into it, so the untrained
    # counterpart is this path with the load skipped; it needs no checkpoint.
    if untrained(encoder):
        seed_before_construction(encoder)
    model = timm.create_model(USFM_SKELETON, pretrained=False, num_classes=0, **USFM_OPTIONS)
    if not untrained(encoder):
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
                "USFM: %d parameters unmatched (%s)" % (len(unmatched), ", ".join(unmatched[:5]))
            )
        mismatched = [
            key
            for key in report.unexpected_keys
            if key in USFM_DERIVED and not _derived_match(model, tensors, key)
        ]
        if mismatched:
            raise ValueError(
                "USFM: %d derived buffers disagree with the model's own (%s); the checkpoint's "
                "geometry is not this skeleton's" % (len(mismatched), ", ".join(mismatched[:5]))
            )
        leftover = [
            key
            for key in report.unexpected_keys
            if key not in USFM_TOLERATED and key not in USFM_DERIVED
        ]
        if leftover:
            raise ValueError(
                "USFM: checkpoint supplies %d tensors with no slot (%s); tolerated: %s; "
                "derived and checked: %s"
                % (len(leftover), ", ".join(leftover[:5]), ", ".join(USFM_TOLERATED),
                   ", ".join(USFM_DERIVED))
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
"""Local encoders with their own loader. Others use ``_load_checkpoint``."""


def _load_local(encoder: Encoder, device: str) -> LoaderResult:
    """Dispatch to the encoder's own local builder, by its BASE name.

    The suffix is stripped before the lookup, and that is not tidiness. ``random_spec`` renames
    the record to ``<name>-random``, so a lookup on the display name MISSES for every untrained
    LOCAL counterpart and falls through to ``_load_checkpoint``, a generic skeleton. Measured:
    FetalCLIP's untrained counterpart came out 768-wide where the encoder is a 1024-wide ViT-L,
    and MOFO's came out 768 where CSWin is 512. Both produced a full cache with no error.

    USFM is the dangerous one. Its BEiT-B is 768 and the fallback skeleton is also 768, so the
    width check that catches the other two cannot see it, and the cache looks correct.

    Dispatch must therefore not depend on a display label. ``check_untrained.py`` never saw this
    because it builds its random record with ``dataclasses.replace(spec, options=...)``, keeping
    the name, so it exercised the right loader while the build script exercised the wrong one.
    """
    from .zoo import RANDOM_SUFFIX

    name = encoder.name
    if name.endswith(RANDOM_SUFFIX):
        name = name[: -len(RANDOM_SUFFIX)]
    return LOCAL_LOADERS.get(name, _load_checkpoint)(encoder, device)


def _load_diffusion(encoder: Encoder, device: str) -> LoaderResult:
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
    """Load one encoder."""
    loader = _load_sam if encoder.identifier in SAM_CHECKPOINTS else LOADERS[encoder.family]
    # A loader may return two values or three. The third is its own transform, which only
    # open_clip has; unpacking with a star keeps every other loader untouched rather than
    # editing five signatures to carry a None.
    embed, module, *rest = loader(encoder, device)
    return LoadedEncoder(encoder, embed, module, rest[0] if rest else None)


REQUIRED_PATHS = ("weights_env", "code_env")
"""Options naming a path that must exist before loading."""


def missing_requirements(names: Sequence[str]) -> dict[str, str]:
    """What each encoder that cannot be loaded is missing.

    Checks only path variables and offline hub-cache availability, not a full load.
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
    """False only if ``HF_HUB_OFFLINE`` is set and a hub checkpoint is not cached."""
    import os

    if encoder.family not in (Family.HUGGINGFACE, Family.TIMM):
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return True

    repository = encoder.identifier.replace("hf-hub:", "")
    if "/" not in repository:
        return True  # plain timm model name
    if os.environ.get("HF_HUB_OFFLINE") not in (None, "", "0"):
        return try_to_load_from_cache(repository, "config.json") is not None
    return True


def require_loadable(names: Sequence[str]) -> None:
    """Exit if any encoder cannot be loaded, naming each."""
    missing = missing_requirements(names)
    if missing:
        raise SystemExit(
            "cannot load %d encoder(s) before starting:\n%s"
            % (len(missing), "\n".join("  %-12s %s" % item for item in sorted(missing.items())))
        )
