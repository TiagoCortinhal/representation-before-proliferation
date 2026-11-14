# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""CNN and linear segmentation head training on frozen dense feature maps."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ...config import Config
from ..capacity.resnet_series import PANEL_ENCODERS
from .common import (
    DEFAULT_VIEW_SIDE,
    FP_18_POSITIONS,
    SegmentationCohortLoader,
    ViewCoordinateMapper,
)
from .masks import SegmentationMaskPreparer

DEFAULT_EPOCHS: int = 30
DEFAULT_BATCH_SIZE: int = 16
GRID_LR: tuple[float, ...] = (1e-3, 3e-4)
GRID_WD: tuple[float, ...] = (1e-4, 1e-2)
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)


def _build_segmentation_head(kind: str, in_channels: int) -> Any:
    """Construct CNN (1x1 -> 2x[3x3, BN, ReLU] -> 1x1) or linear 1x1 head."""
    import torch.nn as nn

    if kind == "cnn":
        return nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
    return nn.Conv2d(in_channels, 1, kernel_size=1)


def _bce_plus_soft_dice_loss(
    logits: Any, target: Any, valid: Any, view_side: int = DEFAULT_VIEW_SIDE
) -> Any:
    """Compute valid-pixel masked BCE + soft Dice loss on upsampled logits."""
    import torch
    import torch.nn.functional as F

    upsampled = F.interpolate(
        logits,
        size=(view_side, view_side),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    weights = valid.float()
    bce_raw = F.binary_cross_entropy_with_logits(
        upsampled, target.float(), reduction="none"
    )
    bce = (bce_raw * weights).sum() / weights.sum().clamp(min=1.0)
    probs = torch.sigmoid(upsampled) * weights
    inter = (probs * target).sum((1, 2))
    denom = probs.sum((1, 2)) + (target.float() * weights).sum((1, 2))
    soft_dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return bce + soft_dice


class SegmentationHeadTrainer:
    """Trains and evaluates out-of-fold and cross-cohort segmentation heads.

    Operates directly on saved native dense feature maps without re-running
    encoder backbones. Standardises channels on non-padding training tokens.
    """

    def __init__(
        self,
        config: Config | None = None,
        loader: SegmentationCohortLoader | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self.config = config or Config()
        self.loader = loader or SegmentationCohortLoader(
            self.config, encoders=encoders
        )
        self.mapper: ViewCoordinateMapper = self.loader.mapper
        self.encoders = encoders
        self.epochs = epochs
        self.batch_size = batch_size

    @staticmethod
    def standardise_features(
        feats: np.ndarray, train_idx: np.ndarray, pad_mask: np.ndarray
    ) -> np.ndarray:
        """Standardise (N, gh, gw, C) float16 features using train non-padding."""
        _, gh, gw, channels = feats.shape
        sel = feats[train_idx].reshape(len(train_idx), gh * gw, channels)
        keep = ~pad_mask.reshape(-1)
        sub = sel[:, keep, :].astype(np.float32).reshape(-1, channels)
        mu = sub.mean(0)
        sd = sub.std(0)
        sd[sd == 0.0] = 1.0
        normed = ((feats.astype(np.float32) - mu) / sd).astype(np.float16)
        return np.ascontiguousarray(normed.transpose(0, 3, 1, 2))

    def token_pad_mask(
        self,
        kind: str,
        gh: int,
        gw: int,
        sizes: list[tuple[int, int]],
    ) -> np.ndarray:
        """Return (gh, gw) bool mask of tokens that are padding in all frames."""
        if kind != "longest_edge_pad":
            return np.zeros((gh, gw), dtype=bool)
        pm = np.ones((gh, gw), dtype=bool)
        for width, height in sizes:
            boxes = self.mapper.aligner.token_boxes(
                kind, gh, gw, float(width), float(height)
            )
            pm &= np.array(
                [[boxes[(r, c)] is None for c in range(gw)] for r in range(gh)]
            )
        return pm

    def train_single_head(
        self,
        kind: str,
        x_tensor: Any,
        t_tensor: Any,
        v_tensor: Any,
        train_idx: np.ndarray,
        lr: float,
        weight_decay: float,
        seed: int,
        device: Any,
    ) -> Any:
        """Train one CNN or linear head on the specified training indices."""
        import torch

        torch.manual_seed(seed)
        np.random.seed(seed)
        head = _build_segmentation_head(kind, int(x_tensor.shape[1])).to(device)
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=lr, weight_decay=weight_decay
        )
        rng = np.random.default_rng(seed)
        head.train()
        view_side = self.mapper.view_side
        for _ in range(self.epochs):
            perm = rng.permutation(train_idx)
            for start in range(0, len(perm), self.batch_size):
                batch_indices = torch.as_tensor(
                    perm[start : start + self.batch_size], device=device
                )
                if len(batch_indices) < 2 and kind == "cnn":
                    continue
                loss = _bce_plus_soft_dice_loss(
                    head(x_tensor[batch_indices].float()),
                    t_tensor[batch_indices],
                    v_tensor[batch_indices],
                    view_side=view_side,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        head.eval()
        return head

    def predict_view_probabilities(
        self, head: Any, x_tensor: Any, eval_idx: np.ndarray, device: Any
    ) -> np.ndarray:
        """Predict upsampled (N, VIEW, VIEW) probabilities on evaluation rows."""
        import torch
        import torch.nn.functional as F

        view_side = self.mapper.view_side
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(eval_idx), 64):
                batch_indices = torch.as_tensor(
                    eval_idx[start : start + 64], device=device
                )
                logits = F.interpolate(
                    head(x_tensor[batch_indices].float()),
                    size=(view_side, view_side),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                outputs.append(torch.sigmoid(logits).cpu().numpy())
        if not outputs:
            return np.zeros((0, view_side, view_side), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def to_original_coordinates(
        self,
        prob_view: np.ndarray,
        kind: str,
        width: int,
        height: int,
        device: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map view probability (VIEW, VIEW) back to original (height, width)."""
        import torch
        import torch.nn.functional as F

        xs = (np.arange(width) + 0.5) / width
        ys = (np.arange(height) + 0.5) / height
        x_grid, y_grid = np.meshgrid(xs, ys)
        u_grid, v_grid, seen = self.mapper.orig_to_view(
            kind, float(width), float(height), x_grid, y_grid
        )
        sample_grid = torch.as_tensor(
            np.stack([u_grid * 2.0 - 1.0, v_grid * 2.0 - 1.0], axis=-1)[None],
            dtype=torch.float32,
            device=device,
        )
        prob_orig = F.grid_sample(
            torch.as_tensor(prob_view[None, None], device=device),
            sample_grid,
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return prob_orig.cpu().numpy() * seen, seen

    @staticmethod
    def dice_and_iou(
        pred_mask: np.ndarray, true_mask: np.ndarray, region: np.ndarray
    ) -> tuple[float, float]:
        """Compute binary Dice and IoU restricted to a boolean region mask."""
        p_reg = pred_mask & region
        t_reg = true_mask & region
        inter = int((p_reg & t_reg).sum())
        sum_areas = int(p_reg.sum() + t_reg.sum())
        union = int((p_reg | t_reg).sum())
        dice = 2.0 * inter / sum_areas if sum_areas > 0 else 1.0
        iou = inter / float(union) if union > 0 else 1.0
        return float(dice), float(iou)

    def cell_fraction(self, mask: np.ndarray) -> np.ndarray:
        """Compute positive pixel fraction inside each cell of the 7x7 grid."""
        g = self.mapper.grid_size
        height, width = mask.shape
        out = np.zeros((g, g))
        for i in range(g):
            for j in range(g):
                block = mask[
                    int(i * height / g) : int((i + 1) * height / g),
                    int(j * width / g) : int((j + 1) * width / g),
                ]
                out[i, j] = float(block.mean()) if block.size else 0.0
        return out

    def region_from_cells(
        self, cells_mask: np.ndarray, height: int, width: int
    ) -> np.ndarray:
        """Expand a (7, 7) boolean cell mask to a full-resolution (H, W) mask."""
        g = self.mapper.grid_size
        region = np.zeros((height, width), dtype=bool)
        for i in range(g):
            for j in range(g):
                if cells_mask[i, j]:
                    region[
                        int(i * height / g) : int((i + 1) * height / g),
                        int(j * width / g) : int((j + 1) * width / g),
                    ] = True
        return region

    def evaluate_cross_cohort_transfer(
        self,
        source_cohort: dict[str, Any],
        target_cohort: dict[str, Any],
        dense_root: str | Path,
        lr: float,
        weight_decay: float,
        out_path: str | Path,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Train CNN heads on all source images and evaluate on target cohort."""
        import torch

        t0 = time.time()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_src = len(source_cohort["paths"])
        n_tgt = len(target_cohort["paths"])
        sizes_src = [Image.open(p).size for p in source_cohort["paths"]]
        sizes_tgt = [Image.open(p).size for p in target_cohort["paths"]]
        masks_src = [source_cohort["mask_of"](i) for i in range(n_src)]
        masks_tgt = [target_cohort["mask_of"](i) for i in range(n_tgt)]

        kinds_grids_tgt = [
            (
                self.mapper.aligner.encoder_transform_kind(e),
                *self.mapper.aligner.native_grid_shape(
                    self.loader.dense_files(
                        e, target_cohort["cohort"], dense_root
                    )[1]
                ),
            )
            for e in self.encoders
        ]
        common_tgt = self.mapper.common_cells(
            sizes_tgt, kinds_grids_tgt, positions=FP_18_POSITIONS
        )

        per_encoder: dict[str, Any] = {}
        for enc in self.encoders:
            kind = self.mapper.aligner.encoder_transform_kind(enc)
            fa, _ = self.loader.load_dense_rows(
                enc, source_cohort["cohort"], source_cohort["paths"], dense_root
            )
            fb, _ = self.loader.load_dense_rows(
                enc, target_cohort["cohort"], target_cohort["paths"], dense_root
            )
            if fa.ndim == 3:
                side = int(round(np.sqrt(fa.shape[1])))
                fa = fa.reshape(len(fa), side, side, -1)
                fb = fb.reshape(len(fb), side, side, -1)
            gh, gw = fa.shape[1], fa.shape[2]
            pm = self.token_pad_mask(kind, gh, gw, sizes_src)
            keep = ~pm.reshape(-1)
            s_sub = (
                fa.reshape(n_src, gh * gw, -1)[:, keep, :]
                .astype(np.float32)
                .reshape(-1, fa.shape[3])
            )
            mu = s_sub.mean(0)
            sd = s_sub.std(0)
            sd[sd == 0.0] = 1.0
            xa = torch.as_tensor(
                np.ascontiguousarray(
                    ((fa.astype(np.float32) - mu) / sd)
                    .astype(np.float16)
                    .transpose(0, 3, 1, 2)
                ),
                device=device,
            )
            xb = torch.as_tensor(
                np.ascontiguousarray(
                    ((fb.astype(np.float32) - mu) / sd)
                    .astype(np.float16)
                    .transpose(0, 3, 1, 2)
                ),
                device=device,
            )
            tv = [self.mapper.mask_to_view(masks_src[i], kind) for i in range(n_src)]
            ta = torch.as_tensor(
                np.stack([t for t, _ in tv]), device=device
            )
            va = torch.as_tensor(
                np.stack([v for _, v in tv]), device=device
            )

            head = self.train_single_head(
                "cnn", xa, ta, va, np.arange(n_src), lr, weight_decay, seed, device
            )
            prob = self.predict_view_probabilities(
                head, xb, np.arange(n_tgt), device
            )
            d_own = np.zeros(n_tgt)
            d_com = np.zeros(n_tgt)
            for i in range(n_tgt):
                width, height = sizes_tgt[i]
                po, seen = self.to_original_coordinates(
                    prob[i], kind, width, height, device
                )
                d_own[i], _ = self.dice_and_iou(po > 0.5, masks_tgt[i], seen)
                d_com[i], _ = self.dice_and_iou(
                    po > 0.5,
                    masks_tgt[i],
                    self.region_from_cells(common_tgt[i], height, width),
                )
            per_encoder[enc] = {
                "dice_own_mean": float(d_own.mean()),
                "dice_own_median": float(np.median(d_own)),
                "dice_common_mean": float(d_com.mean()),
                "dice_common_median": float(np.median(d_com)),
            }
            del xa, xb, ta, va, head
            if device.type == "cuda":
                torch.cuda.empty_cache()

        record: dict[str, Any] = {
            "mode": "transfer",
            "source": source_cohort["cohort"],
            "target": target_cohort["cohort"],
            "n_source": n_src,
            "n_target": n_tgt,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "head": "cnn",
            "per_encoder": per_encoder,
            "seconds": round(time.time() - t0, 1),
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(record, indent=1))
        return record
