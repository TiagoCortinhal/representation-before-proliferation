# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Extract the SAM vision encoder from UltraSAM's published checkpoint.

The 177 ``backbone.`` tensors of the mmdet checkpoint ``UltraSam.pth`` are
renamed for the stock ``facebook/sam-vit-base`` vision encoder: 75 keep their
names, 48 are layer norms (``ln1``, ``ln2``), 48 the feed-forward block and
6 the neck. Loading needs ``weights_only=False``, so only a file with
sha256 :data:`DETECTOR_SHA256` is unpickled.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    import torch

DETECTOR_SHA256 = (
    "d7c223dd03f56b0b77cd246aa3edfae651e99f0ee2dde2e8c50eda7b21fa8a0c"
)
"""Digest of the published ``UltraSam.pth`` (381,156,023 bytes)."""

HASH_BLOCK = 1 << 20
"""Hashing block size in bytes."""

BACKBONE = "backbone."
"""Prefix of the vision-encoder tensors in the detector."""

EXPECTED_TENSORS = 177
"""Number of vision-encoder tensors."""

LAYER_NORMS = {"ln1": "layer_norm1", "ln2": "layer_norm2"}
"""mmdet layer-norm names to ``transformers`` names."""

FEED_FORWARD = {"ffn.layers.0.0": "mlp.lin1", "ffn.layers.1": "mlp.lin2"}
"""mmdet feed-forward Sequential entries to transformers names."""

NECK = {
    "channel_reduction.0.weight": "neck.conv1.weight",
    "channel_reduction.1.weight": "neck.layer_norm1.weight",
    "channel_reduction.1.bias": "neck.layer_norm1.bias",
    "channel_reduction.2.weight": "neck.conv2.weight",
    "channel_reduction.3.weight": "neck.layer_norm2.weight",
    "channel_reduction.3.bias": "neck.layer_norm2.bias",
}
"""Neck tensors, which mmdet indexes positionally."""


def rename(key: str) -> str:
    """Map one backbone tensor name to transformers, matching neck keys whole."""
    if key in NECK:
        return NECK[key]
    for mmdet, hugging_face in FEED_FORWARD.items():
        if f".{mmdet}." in f".{key}":
            return key.replace(mmdet, hugging_face)
    return re.sub(
        r"\.(ln1|ln2)\.",
        lambda match: f".{LAYER_NORMS[match.group(1)]}.",
        key,
    )


def backbone_tensors(state: dict[str, Any]) -> dict[str, Any]:
    """Vision-encoder tensors with the backbone. prefix removed."""
    return {
        key[len(BACKBONE) :]: value
        for key, value in state.items()
        if key.startswith(BACKBONE)
    }


def sha256_of(path: Path | str) -> str:
    """SHA-256 of a file, read in blocks."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_detector(
    detector: Path | str, expected: str = DETECTOR_SHA256
) -> str:
    """Return checkpoint digest, raising ValueError if not expected."""
    found = sha256_of(detector)
    if found != expected:
        raise ValueError(
            f"refusing to unpickle {detector}: sha256 is {found}, "
            f"expected {expected}. weights_only=False executes arbitrary code, "
            "so this module reads only the published UltraSAM detector."
        )
    return found


def extract_vision_encoder(
    detector: Path | str, expected_sha256: str = DETECTOR_SHA256
) -> dict[str, Any]:
    """Vision-encoder state_dict from detector checkpoint after check."""
    import torch

    verify_detector(detector, expected_sha256)
    payload = torch.load(
        Path(detector), map_location="cpu", weights_only=False
    )
    state = payload["state_dict"] if "state_dict" in payload else payload
    tensors = {
        rename(key): value for key, value in backbone_tensors(state).items()
    }
    if len(tensors) != EXPECTED_TENSORS:
        raise ValueError(
            f"expected {EXPECTED_TENSORS} vision-encoder tensors, converted "
            f"{len(tensors)}; checkpoint is not published UltraSAM detector"
        )
    return tensors


def load_onto_stock_encoder(
    tensors: dict[str, Any], architecture: str
) -> None:
    """Load converted tensors onto stock SAM encoder with strict=True."""
    from transformers import SamModel

    model = SamModel.from_pretrained(architecture)
    model.vision_encoder.load_state_dict(tensors, strict=True)


def differences(
    converted: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]
) -> list[str]:
    """Tensor-by-tensor differences between two state dicts."""
    import torch

    if set(converted) != set(reference):
        missing = sorted(set(reference) - set(converted))
        extra = sorted(set(converted) - set(reference))
        return (
            [
                f"key sets differ: {len(missing)} missing, "
                f"{len(extra)} unexpected"
            ]
            + [f"missing {key}" for key in missing[:5]]
            + [f"unexpected {key}" for key in extra[:5]]
        )
    reasons = []
    for key in reference:
        mine, theirs = converted[key], reference[key]
        if mine.shape != theirs.shape:
            reasons.append(
                f"{key}: shape {tuple(mine.shape)} against {tuple(theirs.shape)}"
            )
        elif mine.dtype != theirs.dtype:
            reasons.append(f"{key}: dtype {mine.dtype} against {theirs.dtype}")
        elif not torch.equal(mine, theirs):
            reasons.append(f"{key}: tensors differ")
    return reasons
