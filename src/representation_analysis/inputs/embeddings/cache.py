#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Frozen embedding cache storage, loading, and extraction."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from ...cohorts import Cohort, Frames
from ...encoders import loading, registry

DEFAULT_BATCH = 32
BATCHES = {"SAM": 4, "MedSAM": 4, "RAD-DINO": 8}
FRAMES_FILE = "frames.npz"


class EmbeddingCache:
    """One cohort's embedding directory: frame metadata and vector files."""

    def __init__(
        self, directory: Path | str, frames_file: str = FRAMES_FILE
    ) -> None:
        self.directory = Path(directory)
        self.frames_file = frames_file

    @property
    def frames_path(self) -> Path:
        return self.directory / self.frames_file

    def vectors_path(self, encoder: str) -> Path:
        return self.directory / f"E_{encoder}.npy"

    def cached(self) -> list[str]:
        """Names of encoders cached here."""
        return sorted(
            path.stem[2:] for path in self.directory.glob("E_*.npy")
        )

    def write_frames(self, frames: Frames) -> Path:
        """Store the frame list and metadata in vector order."""
        self.directory.mkdir(parents=True, exist_ok=True)
        columns = {
            "path": np.array([str(path) for path in frames.paths]),
            "patient": frames.patient,
            "plane": frames.plane,
        }
        for name in ("subplane", "machine", "operator", "centre", "spacing"):
            column = getattr(frames, name)
            if column is not None:
                columns[name] = column
        columns.update(frames.extra)
        self._save_atomically(self.frames_path, columns)
        return self.frames_path

    def read_frames(self) -> dict[str, np.ndarray]:
        """Stored frame metadata, loaded without pickle."""
        stored = np.load(self.frames_path, allow_pickle=False)
        return {key: stored[key] for key in stored.files}

    def write_vectors(
        self,
        encoder: registry.Encoder,
        paths: list[str],
        device: str,
        transform=None,
    ) -> Path:
        """Embed every frame with one encoder and store the vectors."""
        from PIL import Image

        embed = loading.load(encoder, device)
        batch = int(
            encoder.options.get(
                "batch", BATCHES.get(encoder.name, DEFAULT_BATCH)
            )
        )
        rows = np.zeros((len(paths), encoder.dim), np.float16)

        started = time.time()
        for start in range(0, len(paths), batch):
            block = [
                Image.open(path).convert("RGB")
                for path in paths[start : start + batch]
            ]
            if transform is not None:
                block = [
                    transform(image, path)
                    for image, path in zip(
                        block, paths[start : start + batch]
                    )
                ]
            vectors = embed(block)
            if vectors.shape[1] != encoder.dim:
                raise ValueError(
                    f"{encoder.name} produced width {vectors.shape[1]} but "
                    f"registry declares {encoder.dim}"
                )
            rows[start : start + len(block)] = vectors.astype(np.float16)

        path = self._save_atomically(self.vectors_path(encoder.name), rows)
        print(
            f"  {encoder.name} {rows.shape} in {time.time() - started:.0f}s",
            flush=True,
        )
        return path

    def read_vectors(self, encoder: str) -> np.ndarray:
        """One encoder's vectors, checked against stored frame count."""
        vectors = np.load(self.vectors_path(encoder))
        if self.frames_path.exists():
            expected = len(self.read_frames()["path"])
            if len(vectors) != expected:
                raise ValueError(
                    f"{encoder} holds {len(vectors)} rows but "
                    f"{self.frames_path.name} lists {expected} frames"
                )
        return vectors

    @staticmethod
    def _save_atomically(target: Path, payload):
        """Write to partial file beside target, then rename."""
        partial = target.with_name(f".{target.name}.partial")
        if isinstance(payload, dict):
            np.savez(partial.with_suffix(".npz"), **payload)
            partial = partial.with_suffix(".npz")
        else:
            np.save(partial.with_suffix(".npy"), payload)
            partial = partial.with_suffix(".npy")
        partial.rename(target)
        return target


def build(
    cohort: Cohort,
    cache: EmbeddingCache,
    encoders: list[str] | None = None,
    device: str = "cuda",
    transform=None,
    frames: Frames | None = None,
) -> dict[str, str]:
    """Cache each requested encoder not yet cached for one cohort."""
    frames = cohort.load() if frames is None else frames
    cache.write_frames(frames)
    paths = [str(path) for path in frames.paths]
    wanted = (
        encoders
        if encoders is not None
        else [e.name for e in registry.ENCODERS]
    )

    failures: dict[str, str] = {}
    for name in wanted:
        if cache.vectors_path(name).exists():
            continue
        try:
            encoder = registry.get(name)
            cache.write_vectors(
                encoder, paths, device=device, transform=transform
            )
        except Exception as error:
            failures[name] = f"{type(error).__name__}: {error}"
            print(f"  FAILED {name}: {failures[name]}", flush=True)
    return failures
