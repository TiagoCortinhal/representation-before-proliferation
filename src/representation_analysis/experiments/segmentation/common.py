# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Shared cohort loaders, view coordinate transforms, and fold maps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ...config import Config
from ...inputs.selection import frame_lists
from ..capacity.resnet_series import (
    PANEL_ENCODERS,
    compute_patient_fold_assignment,
)
from ..patches.alignment import (
    COVERAGE_TOLERANCE,
    DEFAULT_GRID_SIZE,
    PatchGridAligner,
    _sha256_file,
)

DEFAULT_VIEW_SIDE: int = 224
PATIENT_FOLD_ASSIGNMENT_PREFIX: str = "be05ed29"
FP_18_POSITIONS: list[tuple[int, int]] = [
    (r, c) for r in range(6) for c in (2, 3, 4)
]


class ViewCoordinateMapper:
    """Maps coordinates and masks between original frames and encoder views."""

    def __init__(
        self,
        view_side: int = DEFAULT_VIEW_SIDE,
        grid_size: int = DEFAULT_GRID_SIZE,
        cov_tol: float = COVERAGE_TOLERANCE,
    ) -> None:
        self.view_side = view_side
        self.grid_size = grid_size
        self.cov_tol = cov_tol
        self.aligner = PatchGridAligner(grid_size=grid_size, cov_tol=cov_tol)
        self._weight_cache: dict[tuple[Any, ...], np.ndarray] = {}

    @staticmethod
    def view_to_orig(
        kind: str,
        width: float,
        height: float,
        u_coord: np.ndarray,
        v_coord: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map (u, v) in [0, 1] over encoder square input to original (x, y)."""
        if kind == "stretch":
            return u_coord, v_coord, np.ones_like(u_coord, dtype=bool)
        if kind == "shorter_side_crop":
            if width >= height:
                x0 = (1.0 - height / width) / 2.0
                x1 = (1.0 + height / width) / 2.0
                y0, y1 = 0.0, 1.0
            else:
                x0, x1 = 0.0, 1.0
                y0 = (1.0 - width / height) / 2.0
                y1 = (1.0 + width / height) / 2.0
            return (
                x0 + u_coord * (x1 - x0),
                y0 + v_coord * (y1 - y0),
                np.ones_like(u_coord, dtype=bool),
            )
        max_side = float(max(width, height))
        cw, ch = width / max_side, height / max_side
        content = (u_coord <= cw) & (v_coord <= ch)
        return (
            np.clip(u_coord / cw, 0.0, 1.0),
            np.clip(v_coord / ch, 0.0, 1.0),
            content,
        )

    @staticmethod
    def orig_to_view(
        kind: str,
        width: float,
        height: float,
        x_coord: np.ndarray,
        y_coord: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map original (x, y) in [0, 1] to encoder view (u, v) and seen mask."""
        if kind == "stretch":
            return x_coord, y_coord, np.ones_like(x_coord, dtype=bool)
        if kind == "shorter_side_crop":
            if width >= height:
                x0 = (1.0 - height / width) / 2.0
                x1 = (1.0 + height / width) / 2.0
                y0, y1 = 0.0, 1.0
            else:
                x0, x1 = 0.0, 1.0
                y0 = (1.0 - width / height) / 2.0
                y1 = (1.0 + width / height) / 2.0
            u_coord = (x_coord - x0) / (x1 - x0)
            v_coord = (y_coord - y0) / (y1 - y0)
            seen = (
                (u_coord >= 0.0)
                & (u_coord <= 1.0)
                & (v_coord >= 0.0)
                & (v_coord <= 1.0)
            )
            return u_coord, v_coord, seen
        max_side = float(max(width, height))
        return (
            x_coord * (width / max_side),
            y_coord * (height / max_side),
            np.ones_like(x_coord, dtype=bool),
        )

    def mask_to_view(
        self, mask: np.ndarray, kind: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample true mask (H, W) into (VIEW, VIEW) target and valid map."""
        height, width = mask.shape
        centers = (np.arange(self.view_side) + 0.5) / self.view_side
        u_grid, v_grid = np.meshgrid(centers, centers)
        x_orig, y_orig, ok_mask = self.view_to_orig(
            kind, float(width), float(height), u_grid, v_grid
        )
        xi = np.clip((x_orig * width).astype(int), 0, width - 1)
        yi = np.clip((y_orig * height).astype(int), 0, height - 1)
        return (mask[yi, xi] & ok_mask).astype(np.uint8), ok_mask

    def cell_coverage(
        self, kind: str, gh: int, gw: int, width: float, height: float
    ) -> np.ndarray:
        """Fraction of each 7x7 cell covered by non-padding native tokens."""
        g = self.grid_size
        cov = np.zeros((g, g))
        cell = 1.0 / g
        for box in self.aligner.token_boxes(
            kind, gh, gw, width, height
        ).values():
            if box is None:
                continue
            bx0, bx1, by0, by1 = box
            for i in range(g):
                oy = max(0.0, min(by1, (i + 1) * cell) - max(by0, i * cell))
                if oy <= 0.0:
                    continue
                for j in range(g):
                    ox = max(
                        0.0, min(bx1, (j + 1) * cell) - max(bx0, j * cell)
                    )
                    if ox > 0.0:
                        cov[i, j] += ox * oy
        return cov / (cell * cell)

    def common_cells(
        self,
        sizes: list[tuple[int, int]],
        kinds_grids: list[tuple[str, int, int]],
        positions: list[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        """Return (n_img, 7, 7) bool mask of cells cover-complete across all."""
        g = self.grid_size
        out = np.ones((len(sizes), g, g), dtype=bool)
        cache: dict[tuple[Any, ...], np.ndarray] = {}
        for t_idx, (width, height) in enumerate(sizes):
            for kind, gh, gw in kinds_grids:
                key = (kind, gh, gw, width, height)
                if key not in cache:
                    cache[key] = (
                        self.cell_coverage(
                            kind, gh, gw, float(width), float(height)
                        )
                        >= self.cov_tol
                    )
                out[t_idx] &= cache[key]
        if positions is not None:
            pm = np.zeros((g, g), dtype=bool)
            for r_idx, c_idx in positions:
                pm[r_idx, c_idx] = True
            out &= pm[None]
        return out

    def pool_weights(
        self, kind: str, gh: int, gw: int, width: float, height: float
    ) -> np.ndarray:
        """Return (49, gh * gw) normalised area-weighted pooling matrix."""
        g = self.grid_size
        key = (kind, gh, gw, width, height)
        if key in self._weight_cache:
            return self._weight_cache[key]
        w_mat = np.zeros((g * g, gh * gw))
        cell = 1.0 / g
        for (r, c), box in self.aligner.token_boxes(
            kind, gh, gw, width, height
        ).items():
            if box is None:
                continue
            bx0, bx1, by0, by1 = box
            for i in range(g):
                oy = max(0.0, min(by1, (i + 1) * cell) - max(by0, i * cell))
                if oy <= 0.0:
                    continue
                for j in range(g):
                    ox = max(
                        0.0, min(bx1, (j + 1) * cell) - max(bx0, j * cell)
                    )
                    if ox > 0.0:
                        w_mat[i * g + j, r * gw + c] += ox * oy
        row_sums = w_mat.sum(1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        self._weight_cache[key] = w_mat / row_sums
        return self._weight_cache[key]


class SegmentationCohortLoader:
    """Loads segmentation cohorts, dense feature rows by path, and folds."""

    def __init__(
        self,
        config: Config | None = None,
        mapper: ViewCoordinateMapper | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.mapper = mapper or ViewCoordinateMapper()
        self.encoders = encoders

    @staticmethod
    def dense_files(
        encoder_name: str, cohort: str, dense_root: str | Path
    ) -> tuple[Path, Path]:
        """Locate geometry `.npz` and dense `.npy` files for an encoder."""
        root = Path(dense_root)
        if cohort == "HC18":
            sub = root / "dense_hc18_v2"
            if not sub.exists():
                sub = root / "dense_hc18"
            geom = sub / f"{encoder_name}.geometry.npz"
            arr = sub / f"E_{encoder_name}.npy"
        else:
            sub = root / "dense_full_v2"
            if not sub.exists():
                sub = root / "dense_full"
            geom = sub / f"{encoder_name}_final.geometry.npz"
            arr = sub / f"{encoder_name}_final.npy"
        for fpath in (geom, arr):
            if not fpath.exists():
                raise FileNotFoundError(f"Dense input missing: {fpath}")
        return geom, arr

    def load_dense_rows(
        self,
        encoder_name: str,
        cohort: str,
        image_paths: list[str],
        dense_root: str | Path,
    ) -> tuple[np.ndarray, dict[str, str]]:
        """Load dense feature maps joined strictly by image path."""
        geom_path, arr_path = self.dense_files(
            encoder_name, cohort, dense_root
        )
        geo = np.load(geom_path, allow_pickle=True)
        geo_paths = [str(p) for p in geo["paths"]]
        pos = {p: idx for idx, p in enumerate(geo_paths)}
        missing = [p for p in image_paths if p not in pos]
        if missing:
            raise KeyError(
                f"{encoder_name}: {len(missing)} paths missing in dense geometry"
            )
        idx = np.array([pos[p] for p in image_paths], dtype=int)
        arr = np.load(arr_path, mmap_mode="r")
        order = np.argsort(idx)
        feats = np.empty(
            (len(idx),) + tuple(arr.shape[1:]), dtype=np.float16
        )
        feats[order] = np.asarray(arr[idx[order]], dtype=np.float16)
        meta = {
            "geometry_file": str(geom_path),
            "array_file": str(arr_path),
            "geometry_sha256": _sha256_file(geom_path),
        }
        return feats, meta

    def pooled_cells(
        self,
        encoder_name: str,
        cohort: str,
        image_paths: list[str],
        sizes: list[tuple[int, int]],
        dense_root: str | Path,
    ) -> tuple[np.ndarray, dict[str, str]]:
        """Compute (n, 7, 7, C) float32 area-weighted pooled features."""
        feats, meta = self.load_dense_rows(
            encoder_name, cohort, image_paths, dense_root
        )
        if feats.ndim == 3:
            side = int(round(np.sqrt(feats.shape[1])))
            feats = feats.reshape(len(feats), side, side, -1)
        n_img, gh, gw, channels = feats.shape
        kind = self.mapper.aligner.encoder_transform_kind(encoder_name)
        g = self.mapper.grid_size
        out = np.zeros((n_img, g, g, channels), dtype=np.float32)
        for t_idx in range(n_img):
            w_mat = self.mapper.pool_weights(
                kind, gh, gw, float(sizes[t_idx][0]), float(sizes[t_idx][1])
            )
            flat_feat = (
                feats[t_idx].reshape(gh * gw, channels).astype(np.float64)
            )
            out[t_idx] = (w_mat @ flat_feat).reshape(g, g, channels)
        return out, meta

    @staticmethod
    def assign_folds(
        cohort_dict: dict[str, Any],
        fp_frame_list_path: str | Path | None = None,
        fold_record_path: str | Path | None = None,
        n_folds: int = 5,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Assign patient/fetus-grouped folds (verifying digest for FP)."""
        groups = np.asarray(cohort_dict["groups"])
        if cohort_dict["cohort"] == "FETAL_PLANES" and fp_frame_list_path:
            _, _, _, pat4632, _ = frame_lists.read(str(fp_frame_list_path))
            pat4632_arr = np.asarray(pat4632)
            fa = compute_patient_fold_assignment(pat4632_arr, n_folds, 0)
            f4632 = np.asarray(fa.pop("_fold_of_row"))
            if fold_record_path and Path(fold_record_path).exists():
                ref_fa = json.loads(Path(fold_record_path).read_text())[
                    "fold_assignment"
                ]
                for key in (
                    "assignment_sha256",
                    "row_membership_sha256",
                    "patient_order_sha256",
                ):
                    if fa[key] != ref_fa[key]:
                        raise ValueError(
                            f"Reconstructed {key} does not match reference."
                        )
            pat_to_fold = {
                int(p): int(f) for p, f in zip(pat4632_arr, f4632)
            }
            fold = np.array([pat_to_fold.get(int(p), -1) for p in groups])
            outside = fold < 0
            if outside.any():
                fb = compute_patient_fold_assignment(
                    groups[outside], n_folds, 0
                )["_fold_of_row"]
                fold[outside] = np.asarray(fb)
            return fold, {
                "method": (
                    "patient->fold map "
                    f"(digest {PATIENT_FOLD_ASSIGNMENT_PREFIX}* checked)"
                ),
                "grouping": "patient",
                "n_outside_reference": int(outside.sum()),
            }

        fa = compute_patient_fold_assignment(groups, n_folds, 0)
        return np.asarray(fa["_fold_of_row"]), {
            "method": "GroupKFold over fetus/patient",
            "grouping": "fetus_or_patient",
            "n_groups": int(len(set(groups.tolist()))),
        }
