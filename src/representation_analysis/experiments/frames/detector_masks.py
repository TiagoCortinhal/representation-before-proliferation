# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Read the stored imaging-sector (cone) and burnt-in-text masks.

Each shard is one ``.npz`` with packed ``cone_%06d``, ``text_%06d`` and ``shape_%06d`` keys,
indexed by the frame listing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CONDITIONS: dict = {
    "full": (),
    "no-text": ("drop_text",),
    "cone-only": ("drop_text", "drop_outside_cone"),
    "outside-cone": ("keep_outside_cone",),
    "text-only": ("keep_text",),
    "sector-keep-text": ("drop_outside_cone",),
}
"""What each condition shows an encoder, in terms the two detectors can express.

``no-text`` is the input of every published result and for a long time it was the only entry
here, with every other name raising. That was safe and too narrow: ``sector_flat`` is
``cone-only``, and the robustness row is a 2x2 over the two interventions rather than a pair.

====================  =========  ==========
condition             text       margin
====================  =========  ==========
``full``              present    present
``no-text``           REMOVED    present
``sector-keep-text``  present    BLANKED
``cone-only``         REMOVED    BLANKED
====================  =========  ==========

Without ``sector-keep-text`` the margin's own contribution is never isolated: ``full`` to
``cone-only`` moves both factors at once and no pair of the remaining three separates them.

``text-only`` is the sharpest arm in the set. FETAL PLANES prints the scanner's own name,
"Voluson", "E6", "S10", in the caption, so if the machine decodes from the text boxes ALONE then
the margin result has an explanation owing nothing to acquisition physics."""


@dataclass(frozen=True)
class FrameMasks:
    """Cone and text masks for one frame, at the frame's shape."""

    cone: np.ndarray
    text: np.ndarray

    @property
    def outside_cone(self) -> np.ndarray:
        return ~self.cone

    def visible(self, condition: str) -> np.ndarray:
        """The boolean mask of pixels an encoder is shown under one condition."""
        if condition not in CONDITIONS:
            raise KeyError(condition)
        operations = CONDITIONS[condition]
        if "keep_text" in operations:
            return self.text
        if "keep_outside_cone" in operations:
            return self.outside_cone
        keep = np.ones(self.cone.shape, dtype=bool)
        if "drop_text" in operations:
            keep &= ~self.text
        if "drop_outside_cone" in operations:
            keep &= self.cone
        return keep


class MaskStore:
    """All mask shards of one cohort, indexed by frame."""

    def __init__(self, root: Path | str, cohort: str):
        self.root = Path(root) / cohort
        if not self.root.is_dir():
            raise FileNotFoundError(f"no masks for {cohort} under {self.root}")
        self._shards = sorted(self.root.glob("*_masks.npz"))
        if not self._shards:
            raise FileNotFoundError(f"no *_masks.npz in {self.root}")
        self._handles: list = []
        self._pid: int | None = None
        self._where: dict[int, int] = {}
        for position, handle in enumerate(self._open()):
            for key in handle.files:
                if key.startswith("shape_"):
                    self._where[int(key[6:])] = position

    def _open(self) -> list:
        """Return the shard handles, reopened once per process.

        Forked DataLoader workers sharing one zipfile descriptor raise ``BadZipFile``.
        """
        import os

        if self._pid != os.getpid():
            self._handles = [np.load(path) for path in self._shards]
            self._pid = os.getpid()
        return self._handles

    def __len__(self) -> int:
        return len(self._where)

    def indices(self) -> list[int]:
        return sorted(self._where)

    def __contains__(self, index: int) -> bool:
        return int(index) in self._where

    def __getitem__(self, index: int) -> FrameMasks:
        index = int(index)
        if index not in self._where:
            raise KeyError(
                f"frame {index} has no stored mask; the shard that owned it may have failed"
            )
        handle = self._open()[self._where[index]]
        shape = tuple(handle["shape_%06d" % index])
        count = int(np.prod(shape))
        return FrameMasks(
            cone=np.unpackbits(handle["cone_%06d" % index], count=count)
            .astype(bool)
            .reshape(shape),
            text=np.unpackbits(handle["text_%06d" % index], count=count)
            .astype(bool)
            .reshape(shape),
        )


def fill_flat(array: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Keep the visible pixels and fill the rest with their per-channel mean."""
    if array.shape[:2] != visible.shape:
        raise ValueError("mask is %s but the image is %s" % (visible.shape, array.shape[:2]))
    if not visible.any():
        raise ValueError("the frame would be entirely masked away")
    fill = array[visible].mean(axis=0)
    out = np.broadcast_to(fill, array.shape).astype(np.float32).copy()
    out[visible] = array[visible]
    return out.astype(array.dtype)


def masking_transform(store: MaskStore, index_of: dict, condition: str = "no-text") -> Callable:
    """Return a transform that masks each frame by ``condition`` using :func:`fill_flat`."""

    def apply_to(image: Image.Image, path: str) -> Image.Image:
        key = index_of.get(str(path))
        if key is None:
            raise KeyError(
                "no frame index for %s; the mask build and this frame list disagree" % path
            )
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        try:
            return Image.fromarray(fill_flat(array, store[key].visible(condition)))
        except ValueError as why:
            raise ValueError("frame %d: %s" % (key, why)) from why

    return apply_to

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource

@analyses.register()
class DetectorMasksAnalysis(Analysis):
    """Read the stored imaging-sector (cone) and burnt-in-text masks."""
    name = "detector_masks"
    design = "Read the stored imaging-sector (cone) and burnt-in-text masks."
    requires = Requirements(
        columns=("machine", "operator"),
        min_encoders=1,
        description="detector masks need machine/operator for condition testing"
    )

    def __init__(
        self,
        config: Config | None = None,
        masks_root: Path | None = None,
        cohort: str = "FETAL_PLANES",
        condition: str = "no-text",
    ) -> None:
        super().__init__(config)
        self.masks_root = masks_root
        self.cohort = cohort
        self.condition = condition

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--masks-root", type=Path,
                            help="Root directory of mask shards")
        parser.add_argument("--condition", default="no-text",
                            choices=["full", "no-text", "cone-only", "outside-cone", 
                                     "text-only", "sector-keep-text"],
                            help="Mask condition (default: no-text)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        import json
        from ...inputs import FrameSource

        masks_root = self.masks_root or (self.config.paths.data / "detector_masks")
        cohort_dir = Path(masks_root) / self.cohort
        if cohort_dir.is_dir() and any(cohort_dir.glob("*_masks.npz")):
            store = MaskStore(masks_root, self.cohort)
            listing = Path(masks_root) / "frame_listing.json"
            index_of = {}
            if listing.exists():
                for row in json.loads(listing.read_text()):
                    if row["cohort"] == self.cohort:
                        index_of[str(row["path"])] = int(row["index"])
            source = FrameSource(self.config)
            transform = masking_transform(store, index_of, self.condition)
            _ = (source, transform)
            n_frames = len(store)
        else:
            n_frames = int(getattr(labels, "n_frames", len(labels) if labels is not None else 0))

        return {
            "cohort": self.cohort,
            "condition": self.condition,
            "n_frames": n_frames,
            "conditions_available": list(CONDITIONS.keys()),
        }
