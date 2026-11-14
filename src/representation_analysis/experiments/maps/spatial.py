# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Dense feature maps at each model's OWN token grid, with the transform back to frame coordinates.

The global caches are one vector per image, so nothing in them can say where in a frame the
encoders agree or where the scanner is read. This builds the spatial version. It is ported from
``scratch_midl/i1_dense_maps.py`` with one deliberate change: **nothing is pooled onto a common
7 x 7 grid.**

Why that change matters. The earlier figures pooled every model onto 7 x 7 in SCREEN coordinates,
and the centre of the screen is the fetal head in some frames and background in others, so a
7 x 7 cell is not a comparable place across frames. Task 2 instead places every sample point
relative to the head, using the Brain mask, which needs the finest grid each model actually has:
pooling to 7 x 7 first would throw away the resolution the radial bins are supposed to resolve.
DINOv2-B gives 16 x 16, ResNet50's third stage 14 x 14, SAM's neck 64 x 64, and all of that
survives here.

**The three models do not see the same pixels in the same places**, which is the whole difficulty:

* DINOv2-B and ResNet50 carry ``Transform.STRETCH``, so the entire frame is squashed to 224 x 224.
  Every cell covers a fixed rectangle of the original frame and nothing is cropped or padded away;
* SAM goes through ``SamProcessor``, which resizes the LONGEST edge to 1024 and pads the rest of
  the square with zeros. A non-square frame reaches SAM with a band of padding, part of its 64 x 64
  neck grid sees only that padding, and those cells carry no image content. The padded share
  depends on the aspect ratio, which **differs by scanner**, so it is a confound to measure rather
  than a detail to smooth over. :meth:`Spatial.outside_frame_content` is where that is reported.

What this can and cannot show, stated here because it belongs in every caption: patch tokens have
already seen the whole image, through attention in a ViT and through large receptive fields in a
CNN. A profile over these maps shows where a signal is EXPRESSED in the token map, not where it
comes from. The causal question is the head-only control's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...config import Config

PILOT = ("DINOv2-B", "ResNet50", "SAM")
"""The three the pilot reports. Extending beyond these needs Tiago's approval."""

STRETCH_KIND = "stretch"
PAD_KIND = "longest-edge-pad"


def stretch_edges(grid_h: int, grid_w: int) -> tuple:
    """Cell edges for a squashed frame, in normalised original-frame coordinates.

    The whole image maps onto the square, so the edges are uniform and nothing falls outside.
    """
    return np.linspace(0.0, 1.0, grid_w + 1), np.linspace(0.0, 1.0, grid_h + 1)


def padded_edges(grid: int, visible_w: int, visible_h: int, canvas: int) -> tuple:
    """Cell edges for a longest-edge resize with padding.

    Returned UNCLIPPED, unlike the pooled version this is ported from. The pooled version clipped
    to [0, 1] because it only needed overlap weights, and clipping made cells beyond the image
    collapse to zero width. Here the edges are the lookup used to decide which cell contains a
    sample point, and a clipped edge would silently assign a point in the padding to the last real
    cell. An edge above 1 is how a caller can tell padding from image.
    """
    canvas_edges = np.linspace(0.0, 1.0, grid + 1) * canvas
    return canvas_edges / max(visible_w, 1), canvas_edges / max(visible_h, 1)


@dataclass
class DenseMap:
    """One model's dense features over a set of frames, at the model's own grid.

    ``features`` is ``(n_frames, grid_h, grid_w, channels)`` in float16. ``visible`` is the size
    in the model's input canvas that actually carries image content, per frame, which is the
    model's input side for a stretch and the resized frame for a padded one.
    """

    model: str
    layer: str
    grid: tuple
    stride: tuple
    input_side: int
    transform: str
    features: np.ndarray
    visible: np.ndarray
    canvas: int = 0
    note: str = ""

    @property
    def channels(self) -> int:
        return int(self.features.shape[-1])

    def edges(self, row: int) -> tuple:
        """The cell edges for one frame, in normalised original-frame coordinates.

        This is the token-to-frame transform R2 needs, per frame because a padded model's cells
        cover a different share of the frame depending on its aspect ratio.
        """
        if self.transform == STRETCH_KIND:
            return stretch_edges(self.grid[0], self.grid[1])
        height, width = int(self.visible[row][0]), int(self.visible[row][1])
        return padded_edges(self.grid[0], width, height, self.canvas)

    def cell_of(self, row: int, x: float, y: float) -> tuple:
        """Which cell contains a normalised point, or ``None`` if it is outside frame content.

        Nearest containing cell, no interpolation, as the specification requires. ``None`` means
        the point is in the model's padding, which is the per-model outside-frame-content case.
        """
        xs, ys = self.edges(row)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None
        column = int(np.searchsorted(xs, x, side="right") - 1)
        line = int(np.searchsorted(ys, y, side="right") - 1)
        if not (0 <= column < self.grid[1] and 0 <= line < self.grid[0]):
            return None
        return line, column

    def describe(self) -> dict:
        return {"model": self.model, "layer": self.layer,
                "grid": [int(g) for g in self.grid],
                "stride": [float(s) for s in self.stride],
                "input_side": int(self.input_side), "transform": self.transform,
                "canvas": int(self.canvas), "channels": self.channels,
                "n_frames": int(self.features.shape[0]), "dtype": str(self.features.dtype),
                "note": self.note,
                "token_to_frame": (
                    "uniform cell edges over the whole frame; nothing cropped or padded"
                    if self.transform == STRETCH_KIND else
                    "longest edge resized to the canvas and the remainder zero-padded; cell "
                    "edges are canvas_edge / visible_extent per frame, and an edge above 1 is "
                    "padding rather than image")}


@dataclass
class Spatial:
    """Dense maps for the pilot models, and the geometry that places their cells in the frame."""

    config: Config = field(default_factory=Config)

    # ---- the maps ---------------------------------------------------------------------------

    @staticmethod
    def timm_map(module, batch, stage: str = "final") -> tuple:
        """``forward_features`` for a timm model: tokens for a ViT, a feature map for a CNN.

        ``stage`` selects ResNet50's third stage as well as its final one. The third stage is
        14 x 14 at 224 against the final stage's 7 x 7, and 7 x 7 is too coarse for radial bins
        of width 0.25, so both are extracted and the finer one is the one the figure is likely to
        use. Taken with a forward hook rather than by slicing the module, because slicing a timm
        ResNet means reimplementing its stem and that is a second thing to get wrong.
        """
        import torch

        if stage != "final":
            # ``layer3`` is a torchvision-style ResNet name and nothing else in timm uses it.
            # ConvNeXt, Swin and the other staged backbones expose ``stages``, so the lookup tries
            # the ResNet name first and falls back to the stage index. Measured on this host:
            # ConvNeXt-B has ``stages`` of length 4 and no ``layer3``, so ``--stage third`` raised
            # KeyError and the model was wrongly reported as needing no code.
            index = {"third": 2, "second": 1}[stage]
            wanted = {"third": "layer3", "second": "layer2"}[stage]
            target = getattr(module, wanted, None)
            if target is None:
                stages = getattr(module, "stages", None)
                if stages is not None and len(stages) > index:
                    target, wanted = stages[index], "stages[%d]" % index
            if target is None:
                raise KeyError("%s has neither %s nor stages[%d]; it has no %s stage this code "
                               "can hook" % (type(module).__name__, wanted, index, stage))
            captured = {}

            def hook(_module, _inputs, output):
                captured["out"] = output

            handle = target.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    module.forward_features(batch)
            finally:
                handle.remove()
            out = captured["out"]
            maps = out.permute(0, 2, 3, 1)
            return (maps.float().cpu().numpy(), (out.shape[2], out.shape[3]),
                    "%s stage map (forward hook on %s)" % (stage, wanted))

        with torch.no_grad():
            out = module.forward_features(batch)
        if out.ndim == 4:
            maps = out.permute(0, 2, 3, 1)
            return (maps.float().cpu().numpy(), (out.shape[2], out.shape[3]),
                    "final stage map")

        prefix = int(getattr(module, "num_prefix_tokens", 1))
        tokens = out[:, prefix:, :]
        # patch_embed.grid_size is the grid of the model's DEFAULT input size, which for
        # vit_base_patch14_dinov2 is 518 and so 37 x 37. These encoders are read at 224 with
        # dynamic_img_size=True, giving 16 x 16, so the recorded grid is trusted only when it
        # matches the token count actually returned; otherwise the token count decides.
        grid = getattr(getattr(module, "patch_embed", None), "grid_size", None)
        count = int(tokens.shape[1])
        if grid is None or int(grid[0]) * int(grid[1]) != count:
            side = int(round(float(count) ** 0.5))
            if side * side != count:
                raise ValueError("%d patch tokens is not a square grid and patch_embed.grid_size "
                                 "(%s) does not match it" % (count, grid))
            grid = (side, side)
        maps = tokens.reshape(tokens.shape[0], int(grid[0]), int(grid[1]), tokens.shape[2])
        return (maps.float().cpu().numpy(), (int(grid[0]), int(grid[1])),
                "patch tokens before the head, %d prefix token(s) dropped" % prefix)

    @staticmethod
    def dense_branch(spec) -> str:
        """Which extraction path a model takes: ``sam``, ``hf_tokens`` or ``timm``.

        **Keyed on the model, not on the weight source.** The first version of this test was
        ``spec.family.name == "HUGGINGFACE"``, which is a statement about where the checkpoint is
        downloaded from and says nothing about what the module is. Two models break it in opposite
        directions and both were silently wrong:

        * **RAD-DINO** is ``HUGGINGFACE`` and is a DINOv2 ViT at 518, not a SAM. The family test
          sent it to ``SamProcessor.from_pretrained("microsoft/rad-dino")``. Measured on this
          host: it loads as ``Dinov2Model``, with no ``layer3``, no ``stages`` and no
          ``forward_features``, so neither of the two original branches could have produced a map
          for it. It needs its own.
        * **UltraSAM** is ``LOCAL`` and *is* a SAM, so the family test would have sent it to the
          timm branch, which cannot read a SAM neck.

        ``options["neck"]`` is the property that actually decides the first branch: it is set by
        SAM, MedSAM and UltraSAM, which are the three models whose dense map is the neck output,
        and by nothing else. The second branch is for a transformers vision model that returns
        tokens on ``last_hidden_state``; everything left is timm.
        """
        from ...encoders.declarations import Family

        if bool(spec.options.get("neck")):
            return "sam"
        if spec.family is Family.HUGGINGFACE:
            return "hf_tokens"
        return "timm"

    @staticmethod
    def hf_token_map(module, batch) -> tuple:
        """Patch tokens from a transformers vision model, prefix tokens dropped.

        Separate from :meth:`timm_map` because the two libraries disagree about the one thing
        this needs: timm exposes ``forward_features`` and declares ``num_prefix_tokens``, while a
        transformers model returns ``last_hidden_state`` and declares neither. Inferring the
        prefix from the token count is the only route available, and it is safe here because the
        grid is square and a square number plus a small prefix is unambiguous for any patch count
        these models produce.
        """
        import torch

        with torch.no_grad():
            out = module(pixel_values=batch).last_hidden_state
        count = int(out.shape[1])
        side = int(round(count ** 0.5))
        prefix = count - side * side
        while prefix < 0 or side * side + prefix != count:
            side -= 1
            prefix = count - side * side
            if side < 1:
                raise ValueError("%d tokens is not a square grid plus a prefix" % count)
        if prefix > 8:
            raise ValueError("%d tokens implies a %d-token prefix on a %dx%d grid, which is more "
                             "prefix than any model here has; the grid inference is wrong"
                             % (count, prefix, side, side))
        tokens = out[:, prefix:, :]
        maps = tokens.reshape(tokens.shape[0], side, side, tokens.shape[2])
        return (maps.float().cpu().numpy(), (side, side),
                "patch tokens from last_hidden_state, %d prefix token(s) dropped" % prefix)

    def dense(self, name: str, spec, loaded, paths, masked, device: str = "cuda",
              batch: int = 8, stage: str = "final", progress: int = 0) -> DenseMap:
        """Every frame's dense map for one model, at the model's own grid.

        ``loaded`` is passed in rather than loaded here, so that an untrained counterpart arrives
        through :meth:`EncoderZoo.counterpart_pair` and the fingerprint has already been checked.
        A loader call inside this method would be a second path to the same object, which is the
        mistake the same-path rule exists to prevent.
        """
        import torch
        from PIL import Image

        from ...encoders import loading

        module = loaded.module
        if module is None:
            raise ValueError("%s exposes no torch module, so it has no dense map" % name)

        branch = self.dense_branch(spec)
        sam = branch == "sam"
        processor, transform, canvas = None, None, 0
        if sam:
            from transformers import SamProcessor

            # UltraSAM is a SAM checkpoint under a local name, so the processor comes from the
            # architecture it declares rather than from its own identifier, which is not a hub id.
            processor = SamProcessor.from_pretrained(
                spec.options.get("architecture", spec.identifier))
            canvas = int(processor.image_processor.size["longest_edge"])
            batch = min(batch, int(spec.options.get("batch", 4)))
        else:
            transform = loading.build_transform(spec)

        features = None
        visible = np.zeros((len(paths), 2), dtype=np.int64)
        grid, layer = None, None
        for start in range(0, len(paths), batch):
            block = paths[start:start + batch]
            images = [masked(Image.open(path).convert("RGB"), path) for path in block]
            if sam:
                inputs = processor(images=images, return_tensors="pt").to(device)
                with torch.no_grad():
                    maps = module(inputs["pixel_values"]).last_hidden_state
                maps = maps.permute(0, 2, 3, 1).float().cpu().numpy()
                shapes = np.asarray(inputs["reshaped_input_sizes"].cpu().numpy())
                grid, layer = (maps.shape[1], maps.shape[2]), "SAM neck output"
                for offset in range(len(block)):
                    visible[start + offset] = (int(shapes[offset][0]), int(shapes[offset][1]))
            elif branch == "hf_tokens":
                stacked = torch.stack([transform(image) for image in images]).to(device)
                maps, grid, layer = self.hf_token_map(module, stacked)
                for offset in range(len(block)):
                    visible[start + offset] = (spec.side, spec.side)
            else:
                stacked = torch.stack([transform(image) for image in images]).to(device)
                maps, grid, layer = self.timm_map(module, stacked, stage)
                for offset in range(len(block)):
                    visible[start + offset] = (spec.side, spec.side)

            if features is None:
                features = np.zeros((len(paths), grid[0], grid[1], maps.shape[3]),
                                    dtype=np.float16)
            features[start:start + len(block)] = maps.astype(np.float16)
            if progress and (start // batch) % progress == 0:
                print("  %s %s: %d/%d frames" % (name, stage, start + len(block), len(paths)),
                      flush=True)

        side = canvas if sam else int(spec.side)
        return DenseMap(
            model=name, layer=layer, grid=(int(grid[0]), int(grid[1])),
            stride=(side / float(grid[0]), side / float(grid[1])),
            input_side=side, transform=PAD_KIND if sam else STRETCH_KIND,
            features=features, visible=visible, canvas=canvas,
            note=("longest edge resized to %d and the remainder zero-padded" % canvas) if sam
            else "whole frame squashed to %d x %d" % (spec.side, spec.side))

    # ---- the confound the padding creates ------------------------------------------------------

    @staticmethod
    def outside_frame_content(dense: DenseMap, scanner: np.ndarray) -> dict:
        """Per scanner, the share of this model's cells that carry no image content.

        Zero for a stretch model by construction, and that zero is reported rather than skipped:
        the comparison between models is only readable if the stretch models are on the same
        table as SAM.
        """
        scanner = np.asarray(scanner)
        total = int(dense.grid[0] * dense.grid[1])
        per_frame = np.zeros(len(scanner), dtype=np.float64)
        if dense.transform == PAD_KIND:
            for row in range(len(scanner)):
                xs, ys = dense.edges(row)
                columns = int(np.sum(xs[:-1] < 1.0))
                lines = int(np.sum(ys[:-1] < 1.0))
                per_frame[row] = 1.0 - (columns * lines) / float(total)
        return {"model": dense.model, "grid": [int(g) for g in dense.grid],
                "transform": dense.transform,
                "share_outside_frame_content": float(per_frame.mean()),
                "per_scanner": {
                    str(value): {"n_frames": int((scanner == value).sum()),
                                 "share_outside_frame_content": float(
                                     per_frame[scanner == value].mean())}
                    for value in sorted(set(scanner.tolist()))},
                "why": "SAM resizes the longest edge to the canvas and zero-pads the rest, so a "
                       "non-square frame has cells with no image in them. The padded share "
                       "depends on the aspect ratio, which differs by scanner, so it is a "
                       "scanner-correlated exclusion and has to be quoted per scanner."}

    # ---- the localisation check, numeric rather than visual -------------------------------------

    @staticmethod
    def check_edges(dense: DenseMap, row: int = 0) -> dict:
        """Whether the reconstructed cell edges are the ones the model's geometry implies.

        For a stretch model the edges must be exactly ``k / grid``. For a padded model the first
        edge is 0, the edges are increasing, and the number of edges at or below 1 must equal the
        visible extent divided by the stride, to within one cell. Numeric because an overlay can
        look right while being half a cell out.
        """
        xs, ys = dense.edges(row)
        out = {"model": dense.model, "row": int(row),
               "monotone": bool(np.all(np.diff(xs) > 0) and np.all(np.diff(ys) > 0)),
               "starts_at_zero": bool(xs[0] == 0.0 and ys[0] == 0.0)}
        if dense.transform == STRETCH_KIND:
            out["max_deviation_from_uniform"] = float(max(
                np.abs(xs - np.linspace(0, 1, dense.grid[1] + 1)).max(),
                np.abs(ys - np.linspace(0, 1, dense.grid[0] + 1)).max()))
        else:
            height, width = int(dense.visible[row][0]), int(dense.visible[row][1])
            out["visible"] = [height, width]
            out["cells_with_content"] = [int(np.sum(ys[:-1] < 1.0)),
                                         int(np.sum(xs[:-1] < 1.0))]
            out["expected_cells_with_content"] = [
                int(np.ceil(height / (dense.canvas / dense.grid[0]))),
                int(np.ceil(width / (dense.canvas / dense.grid[1])))]
            out["within_one_cell"] = bool(
                abs(out["cells_with_content"][0] - out["expected_cells_with_content"][0]) <= 1
                and abs(out["cells_with_content"][1]
                        - out["expected_cells_with_content"][1]) <= 1)
        return out

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class SpatialAnalysis(Analysis):
    """Dense feature maps at each model's OWN token grid, with the transform back to frame coordinates."""
    name = "spatial"
    design = "Dense feature maps at each model's OWN token grid, with the transform back to frame coordinates."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=1,
        description="spatial needs plane/patient/machine for sub-plane and scanner analysis"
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
            "cohort": self.cohort,
            "note": "Dense feature maps at each model's own token grid",
            "pilot_models": list(PILOT),
        }
