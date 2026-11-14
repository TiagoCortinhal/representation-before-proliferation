# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Fine-tune an encoder on the plane label with one machine held out, then re-embed every frame.

The adapted features are scored with the same probe as the frozen arm.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ...encoders.declarations import Encoder
from ...encoders.loaders import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_transform,
    load,
)

BATCH = 32
WORKERS = 4


@dataclass(frozen=True)
class Augmentation:
    """Batch augmentation of gain, gamma, centre zoom and speckle. There is no sector crop."""

    enabled: bool = False
    gain: tuple[float, float] = (0.75, 1.30)
    gamma: tuple[float, float] = (0.70, 1.40)
    zoom: tuple[float, float] = (0.80, 1.25)
    zoom_probability: float = 0.7
    speckle: tuple[float, float] = (0.02, 0.12)
    speckle_probability: float = 0.5
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    def for_encoder(self, encoder: Encoder) -> Augmentation:
        """This augmentation with the encoder's normalisation statistics."""
        if encoder.options.get("normalise", True):
            return self
        return replace(self, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))

    def _scale(self, batch):
        """Mean and std in 0-255 units, shaped to broadcast over a batch."""
        import torch

        mean = torch.tensor(self.mean, dtype=batch.dtype, device=batch.device)
        std = torch.tensor(self.std, dtype=batch.dtype, device=batch.device)
        return mean.view(1, -1, 1, 1) * 255.0, std.view(1, -1, 1, 1) * 255.0

    @staticmethod
    def _photometric(value, gain: float, gamma: float):
        """Gain then gamma on clipped 0-255 intensities, with a 1e-4 floor before ``pow``."""
        import torch

        value = torch.clamp(value * gain, 0, 255)
        return 255.0 * torch.clamp(value / 255.0, 1e-4, 1.0) ** gamma

    @staticmethod
    def _zoom_about_centre(value, scale: float):
        """Crop or pad about the centre and resize back to the original side."""
        import torch.nn.functional as F

        side = value.shape[-1]
        window = max(32, int(round(side / scale)))
        if window <= side:
            offset = (side - window) // 2
            value = value[:, :, offset : offset + window, offset : offset + window]
        else:
            pad = (window - side) // 2
            value = F.pad(value, (pad, pad, pad, pad), mode="replicate")
        return F.interpolate(value, size=(side, side), mode="bilinear", align_corners=False)

    @staticmethod
    def _speckle_noise(value, strength: float, seed: int):
        """Multiplicative Gaussian speckle."""
        import torch

        generator = torch.Generator(device=value.device).manual_seed(int(seed))
        noise = torch.randn(value.shape, generator=generator, device=value.device)
        return torch.clamp(value * (1.0 + strength * noise), 0, 255)

    def __call__(self, batch, seed: int):
        """Perturb one normalised NCHW batch with a single draw shared across it.

        Draw order is fixed: gain, gamma, zoom gate, zoom, speckle gate, speckle.
        """
        import torch

        if not self.enabled:
            return batch

        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        def draw(low, high):
            return float(torch.empty(1).uniform_(low, high, generator=generator))

        mean, std = self._scale(batch)
        value = batch * std + mean
        value = self._photometric(value, draw(*self.gain), draw(*self.gamma))

        if draw(0, 1) < self.zoom_probability:
            value = self._zoom_about_centre(value, draw(*self.zoom))
        if draw(0, 1) < self.speckle_probability:
            value = self._speckle_noise(value, draw(*self.speckle), seed + 1)

        return (value - mean) / std


class FrameDataset:
    """Frames on disk, read through one encoder's transform."""

    def __init__(
        self, paths: Sequence[str], labels: np.ndarray, encoder: Encoder, prepare=None
    ) -> None:
        self.paths = list(paths)
        self.labels = np.asarray(labels)
        self.transform = build_transform(encoder)
        self.prepare = prepare

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        from PIL import Image

        path = self.paths[index]
        image = Image.open(path).convert("RGB")
        if self.prepare is not None:
            image = self.prepare(image, path)
        return self.transform(image), int(self.labels[index])


@dataclass
class FineTuned:
    """An adapted encoder and its features on every frame."""

    encoder: Encoder
    recipe: object
    features: np.ndarray
    train_loss: list[float] = field(default_factory=list)


def _backbone(encoder: Encoder, device: str):
    return load(encoder, device).trainable()


def fine_tune(
    encoder: Encoder,
    paths: Sequence[str],
    plane: np.ndarray,
    train: np.ndarray,
    recipe,
    device: str = "cuda",
    augment: bool = False,
    seed: int = 0,
    prepare=None,
) -> FineTuned:
    """Train the whole encoder on the plane label, then embed every frame with it.

    Only rows selected by ``train`` are trained on. ``prepare(image, path)`` is applied before the
    encoder's transform in both training and embedding.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    backbone = _backbone(encoder, device).train()
    head = nn.Linear(encoder.dim, int(plane.max()) + 1).to(device)
    loader = _training_loader(paths, plane, train, encoder, prepare)
    perturb = Augmentation(augment).for_encoder(encoder)
    optimiser = _optimiser(backbone, head, recipe)

    losses = []
    for epoch in range(recipe.epochs):
        losses.append(
            _run_epoch(backbone, head, loader, perturb, optimiser, device, epoch, encoder)
        )
        print("    epoch %d/%d loss %.4f" % (epoch + 1, recipe.epochs, losses[-1]), flush=True)

    return FineTuned(encoder, recipe, embed_all(backbone, paths, encoder, device, prepare), losses)


def _training_loader(
    paths: Sequence[str], plane: np.ndarray, train: np.ndarray, encoder: Encoder, prepare=None
):
    """Shuffled loader over the training rows. Augmentation is applied later, per batch.

    Batch size is the registry's ``finetune_batch``, else ``batch``, capped at ``BATCH``.
    """
    from torch.utils.data import DataLoader

    declared = encoder.options.get("finetune_batch", encoder.options.get("batch", BATCH))
    batch = min(BATCH, int(declared))
    if batch != BATCH:
        print(
            "    batch %d for %s, from the registry rather than the default %d"
            % (batch, encoder.name, BATCH),
            flush=True,
        )
    indices = np.flatnonzero(train)
    return DataLoader(
        FrameDataset([paths[i] for i in indices], plane[indices], encoder, prepare),
        batch_size=batch,
        shuffle=True,
        num_workers=WORKERS,
        drop_last=True,
    )


def _optimiser(backbone, head, recipe):
    """AdamW with the recipe's rate for the encoder and 1e-3 for the head."""
    import torch

    return torch.optim.AdamW(
        [
            {"params": backbone.parameters(), "lr": recipe.learning_rate},
            {"params": head.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )


def _forward(backbone, batch, encoder: Encoder | None = None):
    """Pooled vector per image, pooled as the cached vectors were.

    A HuggingFace output without ``pooler_output`` raises ``TypeError``.
    """
    # SAM family: mean-pool the neck (B, 256, g, g) or the trunk (B, g, g, width), per
    # options["neck"], as in the embedding loader.
    if encoder is not None and "neck" in encoder.options:
        output = backbone(batch, output_hidden_states=not encoder.options["neck"])
        if encoder.options["neck"]:
            return output.last_hidden_state.mean(dim=(2, 3))
        return output.hidden_states[-1].mean(dim=(1, 2))

    output = backbone(batch)
    if isinstance(output, (tuple, list)):
        output = output[0]
    for field in ("pooler_output", "last_hidden_state"):
        if hasattr(output, field):
            pooled = getattr(output, field)
            if field == "last_hidden_state":
                if not hasattr(output, "pooler_output"):
                    raise TypeError(
                        "%s returns only last_hidden_state, so the pooling this run would apply "
                        "is a guess rather than the one the cache was written with; add it to the "
                        "loader instead" % type(backbone).__name__
                    )
            return pooled.flatten(1)
    if not hasattr(output, "flatten"):
        raise TypeError(
            "%s returned %s, which carries no pooled vector this code can use"
            % (type(backbone).__name__, type(output).__name__)
        )
    return output.flatten(1)


def _run_epoch(
    backbone,
    head,
    loader,
    perturb,
    optimiser,
    device: str,
    epoch: int,
    encoder: Encoder | None = None,
) -> float:
    """One pass over the training rows, returning the mean loss."""
    import torch.nn as nn

    criterion = nn.CrossEntropyLoss()
    running = 0.0
    for step, (batch, target) in enumerate(loader):
        batch, target = batch.to(device), target.to(device)
        batch = perturb(batch, seed=epoch * 10000 + step)
        optimiser.zero_grad(set_to_none=True)
        loss = criterion(head(_forward(backbone, batch, encoder)), target)
        loss.backward()
        optimiser.step()
        running += float(loss)
    return running / max(1, len(loader))


def embed_all(
    backbone, paths: Sequence[str], encoder: Encoder, device: str, prepare=None
) -> np.ndarray:
    """Embed every frame with the adapted backbone, in the given order.

    ``prepare`` must match the one used in training.
    """
    import torch
    from torch.utils.data import DataLoader

    backbone.eval()
    # The registry's batch caps BATCH, since the SAM family runs out of memory at 32.
    declared = int(encoder.options.get("batch", BATCH))
    batch = min(BATCH, declared)
    if batch != BATCH:
        print(
            "    embedding batch %d for %s, from the registry rather than the default %d"
            % (batch, encoder.name, BATCH),
            flush=True,
        )
    loader = DataLoader(
        FrameDataset(paths, np.zeros(len(paths), int), encoder, prepare),
        batch_size=batch,
        shuffle=False,
        num_workers=WORKERS,
    )
    rows = []
    with torch.no_grad():
        for batch, _ in loader:
            rows.append(_forward(backbone, batch.to(device), encoder).float().cpu().numpy())
    return np.concatenate(rows, axis=0).astype(np.float32)

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class TrainingAnalysis(Analysis):
    """Fine-tune an encoder on the plane label with one machine held out, then re-embed every frame."""
    name = "training"
    design = "Fine-tune an encoder on the plane label with one machine held out, then re-embed every frame."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=1,
        description="training needs plane/patient/machine for fine-tuning analysis"
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
    ) -> None:
        super().__init__(config)
        self.cohort = cohort

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": "FETAL_PLANES",
            "note": "Fine-tune encoder on plane label with one machine held out",
        }
