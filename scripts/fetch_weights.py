#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Download the weights of the sixteen models from the links in ``configs/models.yaml``.

Run in the encoder environment (``pip install -e '.[encoders]' gdown``)::

    PYTHONPATH=src:scripts python scripts/fetch_weights.py --out weights
    source weights/weights.env

Hub models are loaded once on CPU, which puts exactly the files their loaders read in the Hugging
Face cache. The other five go to ``--out``: FetalCLIP and SD-Turbo from the hub, USFM and MOFO from
Google Drive (with ``gdown``), MOFO's code with ``git``, and UltraSAM's detector, which is converted
to its vision encoder. ``weights.env`` sets the variable each loader reads. Files already present
are kept.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import urllib.request
from pathlib import Path

import yaml

from representation_analysis.encoders import registry

SD_TURBO_FILES = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]
"""The fp32 files diffusers reads; the single-file checkpoint and fp16 copies are skipped."""


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--out", type=Path, default=Path("weights"))
    parser.add_argument("--models", nargs="*", default=None, help="default: all sixteen")
    return parser.parse_args()


def hub_model(name: str) -> None:
    from representation_analysis.encoders import loading

    loading.load(registry.get(name), device="cpu")


def from_hub(link: str, target: Path) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download

    repository, _, filename = link.split("huggingface.co/", 1)[1].partition("/blob/main/")
    if filename:
        return Path(hf_hub_download(repository, filename, local_dir=target))
    return Path(snapshot_download(repository, allow_patterns=SD_TURBO_FILES, local_dir=target))


def from_drive(link: str, target: Path) -> Path:
    import gdown

    file_id = re.search(r"/d/([\w-]+)", link).group(1)
    target.mkdir(parents=True, exist_ok=True)
    present = list(target.iterdir())
    if present:
        return present[0]
    return Path(gdown.download(id=file_id, output=str(target) + "/"))


def ultrasam(link: str, target: Path) -> Path:
    import torch

    from representation_analysis.encoders.ultrasam import extract_vision_encoder

    encoder = target / "ultrasam_vision_encoder.pt"
    if encoder.exists():
        return encoder
    target.mkdir(parents=True, exist_ok=True)
    detector = target / Path(link).name
    if not detector.exists():
        partial = detector.with_suffix(".part")
        urllib.request.urlretrieve(link, partial)
        partial.rename(detector)
    torch.save(extract_vision_encoder(detector), encoder)
    return encoder


def clone(link: str, target: Path) -> Path:
    if not target.exists():
        subprocess.run(["git", "clone", "--depth", "1", link, str(target)], check=True)
    return target


def main() -> None:
    args = parse()
    models = yaml.safe_load(args.config.read_text())["models"]
    if args.models:
        models = [model for model in models if model["name"] in args.models]

    exports = {}
    for model in models:
        name, link = model["name"], model["weights"]
        print("%-13s %s" % (name, link), flush=True)
        options = registry.get(name).options
        if "variable" not in model:
            hub_model(name)
            continue
        target = args.out / name
        if "huggingface.co" in link:
            path = from_hub(link, target)
        elif "drive.google.com" in link:
            path = from_drive(link, target)
        else:
            path = ultrasam(link, target)
        exports[options["weights_env"]] = path.resolve()
        if "code" in model:
            code = clone(model["code"], args.out / (name + "_code"))
            exports[options["code_env"]] = code.resolve()

    args.out.mkdir(parents=True, exist_ok=True)
    lines = ["export %s=%s" % (variable, path) for variable, path in exports.items()]
    (args.out / "weights.env").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote %s" % (args.out / "weights.env"))


if __name__ == "__main__":
    main()
