# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Diffusion features (DIFT): one denoising step at an intermediate block.

The frozen denoiser runs once on the noised posterior-mean latent, and
the chosen block activation is mean-pooled over space. Timestep, block,
prompt and seed are encoder options, and seeded noise makes embeddings
deterministic.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SNAPSHOT_VARIABLE = "SD_DIFT_WEIGHTS"
"""Environment variable naming a local diffusers snapshot."""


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

    def __init__(
        self,
        snapshot: str,
        settings: DiftSettings,
        side: int,
        device: str,
        untrained: bool = False,
        seed: int = 0,
    ) -> None:
        """``untrained`` randomises both the VAE and the UNet."""
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.settings = settings
        self.side = side
        self.device = device
        self.untrained = bool(untrained)

        if self.untrained:
            torch.manual_seed(int(seed))
            self.vae = AutoencoderKL.from_config(
                AutoencoderKL.load_config(snapshot, subfolder="vae")
            ).eval().to(device)
            self.unet = UNet2DConditionModel.from_config(
                UNet2DConditionModel.load_config(snapshot, subfolder="unet")
            ).eval().to(device)
        else:
            self.vae = AutoencoderKL.from_pretrained(
                snapshot, subfolder="vae"
            ).eval().to(device)
            self.unet = UNet2DConditionModel.from_pretrained(
                snapshot, subfolder="unet"
            ).eval().to(device)
        self.scheduler = DDIMScheduler.from_pretrained(
            snapshot, subfolder="scheduler"
        )
        tokenizer = CLIPTokenizer.from_pretrained(
            snapshot, subfolder="tokenizer"
        )
        text_encoder = CLIPTextModel.from_pretrained(
            snapshot, subfolder="text_encoder"
        ).eval().to(device)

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
        if isinstance(output, (tuple, list)):
            self.captured.append(output[0])
        else:
            self.captured.append(output)

    def _to_model_range(self, images: Sequence):
        """Resize PIL frames to a square and scale to [-1, 1]."""
        import torch
        import torchvision.transforms as transforms

        resize = transforms.Compose(
            [transforms.Resize((self.side, self.side)), transforms.ToTensor()]
        )
        batch = torch.stack([resize(img.convert("RGB")) for img in images])
        return (batch * 2.0 - 1.0).to(self.device)

    def _latents(self, batch):
        """Posterior-mean latent times the VAE scaling factor."""
        import torch

        with torch.no_grad():
            posterior = self.vae.encode(batch).latent_dist
        return posterior.mean * self.vae.config.scaling_factor

    def set_row_ids(self, ids) -> None:
        """Key noise to row ids for next call instead of batch position."""
        self.row_ids = None if ids is None else [int(v) for v in ids]

    def _noised(self, latents):
        """Add seeded noise for the chosen timestep."""
        import torch

        count = len(latents)
        if self.row_ids is not None:
            if len(self.row_ids) != count:
                raise ValueError(
                    f"set_row_ids was given {len(self.row_ids)} ids for a "
                    f"batch of {count}"
                )
            blocks = []
            for row in self.row_ids:
                key = (
                    int(self.settings.seed) * 1_000_003 + int(row)
                ) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(key)
                blocks.append(
                    torch.randn(tuple(latents.shape[1:]), generator=gen)
                )
            noise = torch.stack(blocks).to(latents.device)
            self.noise_mode = "per_row"
        else:
            gen = torch.Generator(device="cpu").manual_seed(self.settings.seed)
            noise = torch.randn(latents.shape, generator=gen).to(latents.device)
            self.noise_mode = "per_batch"
        steps = torch.full(
            (count,),
            self.settings.timestep,
            device=latents.device,
            dtype=torch.long,
        )
        return self.scheduler.add_noise(latents, noise, steps)

    def activation(self, images: Sequence):
        """The hooked block output for one batch, (n, channels, height, width)."""
        import torch

        batch = self._to_model_range(images)
        latents = self._noised(self._latents(batch))
        conditioning = self.conditioning.expand(len(latents), -1, -1)
        steps = torch.full(
            (len(latents),),
            self.settings.timestep,
            device=latents.device,
            dtype=torch.long,
        )

        self.captured.clear()
        with torch.no_grad():
            self.unet(latents, steps, encoder_hidden_states=conditioning)
        if not self.captured:
            raise RuntimeError("the DIFT hook captured nothing; block never ran")
        return self.captured[-1]

    def __call__(self, images: Sequence) -> np.ndarray:
        return self.activation(images).mean(dim=(2, 3)).float().cpu().numpy()

    def dense(self, images: Sequence) -> np.ndarray:
        """The same batch as (n, height, width, channels) for spatial panel."""
        act = self.activation(images)
        return act.permute(0, 2, 3, 1).float().cpu().numpy()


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
