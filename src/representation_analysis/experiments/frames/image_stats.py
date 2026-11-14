# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>
"""Seven low-level image statistics inside the ultrasound cone mask.

Computes per-frame summary statistics on ``[0, 1]`` grayscale ultrasound frames
inside the ``rev8`` cone mask:

1. ``mean_brightness``
2. ``contrast_sd``
3. ``skewness``
4. ``entropy_64bin``
5. ``sobel_edge_energy``
6. ``laplacian_energy``
7. ``cone_area_fraction``
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import laplace, sobel
from scipy.stats import skew

from representation_analysis.config import Config
from representation_analysis.inputs.sources.frames import FrameSource

STAT_NAMES: tuple[str, ...] = (
    "mean_brightness",
    "contrast_sd",
    "skewness",
    "entropy_64bin",
    "sobel_edge_energy",
    "laplacian_energy",
    "cone_area_fraction",
)


def seven_stats(gray01: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Compute the 7 cone-interior image statistics for a single frame."""
    img = np.asarray(gray01, dtype=np.float64)
    m = np.asarray(mask_bool, dtype=bool)
    if m.shape != img.shape:
        pil_m = Image.fromarray(m.astype(np.uint8) * 255).resize(
            (img.shape[1], img.shape[0]), resample=Image.NEAREST
        )
        m = np.asarray(pil_m) > 127
    pix = img[m]
    if pix.size < 16:
        pix = img.ravel()
        m = np.ones_like(img, dtype=bool)

    mean_b = float(pix.mean())
    sd_b = float(pix.std(ddof=1)) if pix.size > 1 else 0.0
    sk = float(skew(pix, bias=False)) if sd_b > 1e-9 else 0.0
    if not np.isfinite(sk):
        sk = 0.0

    hist, _ = np.histogram(pix, bins=64, range=(0.0, 1.0))
    p = hist.astype(np.float64)
    tot = p.sum()
    if tot > 0:
        p = p / tot
        nz = p[p > 0]
        ent = float(-np.sum(nz * np.log(nz)))
    else:
        ent = 0.0

    gx = sobel(img, axis=1, mode="reflect")
    gy = sobel(img, axis=0, mode="reflect")
    grad = np.hypot(gx, gy)
    edge_e = float(grad[m].mean())

    lap = laplace(img, mode="reflect")
    lap_e = float(np.mean(lap[m] ** 2))

    area_frac = float(m.mean())
    return np.array([mean_b, sd_b, sk, ent, edge_e, lap_e, area_frac], dtype=np.float64)


def compute_cohort_image_stats(
    cohort: str = "FETAL_PLANES",
    rows: np.ndarray | None = None,
    cfg: Config | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Compute the ``(N, 7)`` matrix of cone-interior image statistics for ``cohort``."""
    cfg = cfg or Config()
    cache = cfg.paths.cohort_cache_v2(cohort)
    src = FrameSource.from_cache(cache)
    idx = (
        np.arange(len(src.frames), dtype=np.int64)
        if rows is None
        else np.asarray(rows, dtype=np.int64)
    )
    out = np.zeros((idx.size, len(STAT_NAMES)), dtype=np.float64)
    for out_i, r in enumerate(idx):
        key = str(src.frames[int(r)])
        local_p = cfg.paths.local_frame(key)
        rgb = src.frame(local_p, masked=False, key=key)
        gray = np.asarray(rgb, dtype=np.float64).mean(axis=2) / 255.0
        m = src.mask(key) if src.masks is not None else np.ones(gray.shape, dtype=bool)
        out[out_i] = seven_stats(gray, m)
    return out, list(STAT_NAMES)


def build_masked_pixel_reference(
    cohort: str = "FETAL_PLANES",
    rows: np.ndarray | None = None,
    size: int = 64,
    cfg: Config | None = None,
) -> np.ndarray:
    """Build the ``64x64`` cone-masked per-frame z-scored flattened pixel matrix ``(N, 4096)``."""
    cfg = cfg or Config()
    cache = cfg.paths.cohort_cache_v2(cohort)
    src = FrameSource.from_cache(cache)
    idx = (
        np.arange(len(src.frames), dtype=np.int64)
        if rows is None
        else np.asarray(rows, dtype=np.int64)
    )
    dim = int(size) * int(size)
    X_pix = np.zeros((idx.size, dim), dtype=np.float64)
    for out_i, r in enumerate(idx):
        key = str(src.frames[int(r)])
        local_p = cfg.paths.local_frame(key)
        rgb = src.frame(local_p, masked=True, key=key)
        pil_g = Image.fromarray(rgb).convert("L").resize(
            (int(size), int(size)), resample=Image.BILINEAR
        )
        vec = np.asarray(pil_g, dtype=np.float64).ravel()
        if src.masks is not None:
            m = src.mask(key)
            pil_m = Image.fromarray(m.astype(np.uint8) * 255).resize(
                (int(size), int(size)), resample=Image.NEAREST
            )
            mb = (np.asarray(pil_m) > 127).ravel()
        else:
            mb = np.ones(dim, dtype=bool)
        if mb.any():
            mu = float(vec[mb].mean())
            sd = float(vec[mb].std(ddof=1)) if int(mb.sum()) > 1 else 1.0
            sd = sd if sd > 1e-9 else 1.0
            z = np.where(mb, (vec - mu) / sd, 0.0)
        else:
            mu = float(vec.mean())
            sd = float(vec.std(ddof=1)) or 1.0
            z = (vec - mu) / sd
        X_pix[out_i] = z
    return X_pix
