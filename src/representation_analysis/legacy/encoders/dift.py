# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Diffusion features: one denoising step, read at an intermediate block.

A diffusion model is not an encoder and has no embedding to take. DIFT makes one by running the
frozen denoiser a single step on a lightly noised latent and reading an internal activation, which
behaves like a representation because predicting the noise requires knowing what the image is.

Four settings define the feature and all four are recorded on the encoder rather than fixed here,
because a different timestep or block is a different representation and must not be mistaken for
the same one: the timestep the latent is noised to, the block the activation is taken from, the
prompt the denoiser is conditioned on, and the pooling over the spatial grid.

The latent is taken as the posterior mean rather than a sample, and the noise comes from a seeded
generator, so the same frame embeds to the same vector on every call. A sampled latent would make
the cache depend on when it was written.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SNAPSHOT_VARIABLE = "SD_DIFT_WEIGHTS"
"""Directory of a diffusers snapshot. A path rather than a hub id because the checkpoint is gated,
so the cache is populated out of band and may carry no resolvable branch."""


@dataclass(frozen=True)
class DiftSettings:
    """What makes one diffusion feature different from another."""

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
    """Where the diffusers snapshot lives, from the environment."""
    variable = options.get("weights_env", SNAPSHOT_VARIABLE)
    path = os.environ.get(variable)
    if not path:
        raise FileNotFoundError(f"{variable} is not set")
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{variable} does not name a directory: {path}")
    return path


class DiftExtractor:
    """The frozen denoiser, and the one activation this audit reads from it."""

    def __init__(self, snapshot: str, settings: DiftSettings, side: int, device: str) -> None:
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.settings = settings
        self.side = side
        self.device = device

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
        self.target.register_forward_hook(self._capture)

    def _resolve_block(self):
        """The module whose output is the feature, named by the encoder's ``block`` option."""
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
        """PIL frames as the VAE expects them: square, and in [-1, 1]."""
        import torch
        import torchvision.transforms as transforms

        resize = transforms.Compose(
            [transforms.Resize((self.side, self.side)), transforms.ToTensor()]
        )
        batch = torch.stack([resize(image.convert("RGB")) for image in images])
        return (batch * 2.0 - 1.0).to(self.device)

    def _latents(self, batch):
        """The posterior mean, scaled as the denoiser was trained to see it."""
        import torch

        with torch.no_grad():
            posterior = self.vae.encode(batch).latent_dist
        return posterior.mean * self.vae.config.scaling_factor

    def _noised(self, latents):
        """The latent carried to the chosen timestep, deterministically."""
        import torch

        generator = torch.Generator(device="cpu").manual_seed(self.settings.seed)
        noise = torch.randn(latents.shape, generator=generator).to(latents.device)
        steps = torch.full(
            (len(latents),), self.settings.timestep, device=latents.device, dtype=torch.long
        )
        return self.scheduler.add_noise(latents, noise, steps)

    def __call__(self, images: Sequence) -> np.ndarray:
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

        activation = self.captured[-1]
        return activation.mean(dim=(2, 3)).float().cpu().numpy()


def build(encoder, device: str):
    """The embedding callable and the module a fine-tuning run would update."""
    extractor = DiftExtractor(
        snapshot_path(encoder.options),
        DiftSettings.from_options(encoder.options),
        encoder.side,
        device,
    )
    return extractor, extractor.unet
