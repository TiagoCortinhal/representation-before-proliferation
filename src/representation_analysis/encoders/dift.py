# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Diffusion features (DIFT): one denoising step, read at an intermediate block.

The frozen denoiser runs once on the noised posterior-mean latent, and the chosen block's
activation is mean-pooled over space. Timestep, block, prompt and seed are encoder options, and
the seeded noise makes embeddings deterministic.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SNAPSHOT_VARIABLE = "SD_DIFT_WEIGHTS"
"""Environment variable naming a local diffusers snapshot (the checkpoint is gated)."""


@dataclass(frozen=True)
class DiftSettings:
    """Options defining one diffusion feature."""

    timestep: int = 100
    block: str = "mid"
    prompt: str = ""
    seed: int = 0

    @classmethod
    def from_options(cls, options: dict) -> DiftSettings:
        return cls(
            timestep=int(options.get("timestep", 100)),
            block=str(options.get("block", "mid")),
            prompt=str(options.get("prompt", "")),
            seed=int(options.get("seed", 0)),
        )


def snapshot_path(options: dict) -> str:
    """Snapshot directory named by the environment."""
    variable = options.get("weights_env", SNAPSHOT_VARIABLE)
    path = os.environ.get(variable)
    if not path:
        raise FileNotFoundError(f"{variable} is not set")
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{variable} does not name a directory: {path}")
    return path


class DiftExtractor:
    """Frozen denoiser with a hook on the selected block."""

    def __init__(self, snapshot: str, settings: DiftSettings, side: int, device: str,
                 untrained: bool = False, seed: int = 0) -> None:
        """``untrained`` randomises BOTH the VAE and the UNet, which is the declared counterpart.

        Randomising the UNet alone would leave a trained VAE encoding the image, so the floor
        would still read a learned image representation and would not be an untrained network.
        Randomising both is what ``EncoderZoo.ROUTES`` names for this family. The scheduler,
        tokenizer and text encoder stay as published: they carry no image information, and the
        conditioning is one fixed prompt embedding shared by every frame.
        """
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.settings = settings
        self.side = side
        self.device = device
        self.untrained = bool(untrained)

        if self.untrained:
            # Seeded before construction: diffusers initialises inside from_config.
            torch.manual_seed(int(seed))
            self.vae = AutoencoderKL.from_config(
                AutoencoderKL.load_config(snapshot, subfolder="vae")
            ).eval().to(device)
            self.unet = UNet2DConditionModel.from_config(
                UNet2DConditionModel.load_config(snapshot, subfolder="unet")
            ).eval().to(device)
        else:
            self.vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae").eval().to(device)
            self.unet = (
                UNet2DConditionModel.from_pretrained(snapshot, subfolder="unet").eval().to(device)
            )
        self.scheduler = DDIMScheduler.from_pretrained(snapshot, subfolder="scheduler")
        tokenizer = CLIPTokenizer.from_pretrained(snapshot, subfolder="tokenizer")
        text_encoder = (
            CLIPTextModel.from_pretrained(snapshot, subfolder="text_encoder").eval().to(device)
        )

        with torch.no_grad():
            tokens = tokenizer(
                [settings.prompt],
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            )
            self.conditioning = text_encoder(tokens.input_ids.to(device))[0]

        self.target = self._resolve_block()
        self.captured: list = []
        self.row_ids: list | None = None
        self.noise_mode: str = "per_batch"
        self.target.register_forward_hook(self._capture)

    def _resolve_block(self):
        """Module named by the ``block`` option."""
        name = self.settings.block
        if name == "mid":
            return self.unet.mid_block
        if name.startswith("up"):
            return self.unet.up_blocks[int(name[2:])]
        if name.startswith("down"):
            return self.unet.down_blocks[int(name[4:])]
        raise ValueError(f"unknown DIFT block {name!r}")

    def _capture(self, module, inputs, output) -> None:
        self.captured.append(output[0] if isinstance(output, (tuple, list)) else output)

    def _to_model_range(self, images: Sequence):
        """Resize PIL frames to a square and scale to [-1, 1]."""
        import torch
        import torchvision.transforms as transforms

        resize = transforms.Compose(
            [transforms.Resize((self.side, self.side)), transforms.ToTensor()]
        )
        batch = torch.stack([resize(image.convert("RGB")) for image in images])
        return (batch * 2.0 - 1.0).to(self.device)

    def _latents(self, batch):
        """Posterior-mean latent times the VAE scaling factor."""
        import torch

        with torch.no_grad():
            posterior = self.vae.encode(batch).latent_dist
        return posterior.mean * self.vae.config.scaling_factor

    def set_row_ids(self, ids) -> None:
        """Key the noise to these row ids for the next call, instead of to batch position.

        Call once per batch with that batch's row ids, in the batch's order. Passing ``None``
        restores the historical per-batch draw, which is what every cache written before
        28 October 2026 used and is therefore the only way to reproduce one.
        """
        self.row_ids = None if ids is None else [int(value) for value in ids]

    def _noised(self, latents):
        """Add seeded noise for the chosen timestep.

        TWO MODES, and the difference is not cosmetic.

        ``per_row`` (when :meth:`set_row_ids` has been given this batch's row ids) draws one
        ``(4, 64, 64)`` block per image from a generator seeded by that image's row id. A row's
        embedding is then a property of the row.

        ``per_batch`` (the historical behaviour, used when no row ids are supplied) re-seeds ONE
        generator with the same constant seed on every call and draws ``torch.randn(latents.shape)``
        for the whole batch at once. Because the stream restarts each call, the image at batch
        index k always receives the k-th ``(4, 64, 64)`` block -- so a row's embedding is a
        function of the image AND its position in its extraction batch. Measured 28 October 2026:
        the same frame at batch position 0 against position 2 differs by max abs 4.26 at cosine
        0.919, while a frame that keeps its position is byte-identical. Two runs agree only where
        a row's index modulo the batch size is unchanged, which was confirmed against the Task 1
        identity sweep on 200/200 rows in all three arms.

        The historical mode is kept, not deleted, because the stored SD-DIFT caches were written
        with it and they are the artefact of record. It must never be the silent default for new
        work, which is why the mode is recorded in the extraction provenance.
        """
        import torch

        count = len(latents)
        if self.row_ids is not None:
            if len(self.row_ids) != count:
                raise ValueError(
                    "set_row_ids was given %d ids for a batch of %d; a mismatch here would key "
                    "the noise to the wrong frames" % (len(self.row_ids), count)
                )
            blocks = []
            for row in self.row_ids:
                # Mixed with the encoder's own seed so that two counterparts at different seeds
                # do not share a noise draw, and taken modulo the generator's range.
                key = (int(self.settings.seed) * 1_000_003 + int(row)) % (2**63 - 1)
                generator = torch.Generator(device="cpu").manual_seed(key)
                blocks.append(torch.randn(tuple(latents.shape[1:]), generator=generator))
            noise = torch.stack(blocks).to(latents.device)
            self.noise_mode = "per_row"
        else:
            generator = torch.Generator(device="cpu").manual_seed(self.settings.seed)
            noise = torch.randn(latents.shape, generator=generator).to(latents.device)
            self.noise_mode = "per_batch"
        steps = torch.full(
            (count,), self.settings.timestep, device=latents.device, dtype=torch.long
        )
        return self.scheduler.add_noise(latents, noise, steps)

    def activation(self, images: Sequence):
        """The hooked block's output for one batch, ``(n, channels, height, width)``.

        This was the body of :meth:`__call__` up to its final mean. It is a method of its own
        because the pooled embedding is defined AS the spatial mean of this tensor, so the dense
        map is not a second extraction to be kept in step with the first -- it is the same forward
        pass read one line earlier. DIFT is a dense-correspondence method; the pooling is ours.
        """
        import torch

        batch = self._to_model_range(images)
        latents = self._noised(self._latents(batch))
        conditioning = self.conditioning.expand(len(latents), -1, -1)
        steps = torch.full(
            (len(latents),), self.settings.timestep, device=latents.device, dtype=torch.long
        )

        self.captured.clear()
        with torch.no_grad():
            self.unet(latents, steps, encoder_hidden_states=conditioning)
        if not self.captured:
            raise RuntimeError("the DIFT hook captured nothing; the block never ran")
        return self.captured[-1]

    def __call__(self, images: Sequence) -> np.ndarray:
        return self.activation(images).mean(dim=(2, 3)).float().cpu().numpy()

    def dense(self, images: Sequence) -> np.ndarray:
        """The same batch as ``(n, height, width, channels)``, for the spatial panel.

        Measured on a Tesla K80 with the registry's own settings (timestep 100, block ``mid``,
        side 512): the hooked module is ``UNetMidBlock2DCrossAttn`` and the grid is 8 x 8 with
        1,280 channels.

        The caller must still drive ``set_row_ids``: a DIFT row is a function of the image AND its
        position in its batch, so a dense map carries the same per-row requirement as the pooled
        row it belongs to.
        """
        activation = self.activation(images)
        return activation.permute(0, 2, 3, 1).float().cpu().numpy()


def build(encoder, device: str):
    """Return the embedding callable and the trainable UNet."""
    extractor = DiftExtractor(
        snapshot_path(encoder.options),
        DiftSettings.from_options(encoder.options),
        encoder.side,
        device,
        untrained=bool(encoder.options.get("random_init")),
        seed=int(encoder.options.get("seed", 0)),
    )
    return extractor, extractor.unet
