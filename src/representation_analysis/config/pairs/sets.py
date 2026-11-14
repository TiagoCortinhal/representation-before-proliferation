# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""16-encoder panel, 120 pair sets, lineage exclusions, and pair-matrix inference.

Defines the 16-encoder panel ``PANEL``, all 120 unordered encoder pairs,
the 3 lineage pairs (``DINOv2``-``DINOv2-B``, ``DINOv2-B``-``RAD-DINO``,
``SAM``-``MedSAM``), the 117 non-lineage pairs, encoder-level bootstrap
and leave-one-encoder-out jackknife for pair statistics, and matrix-level
permutation tests for Spearman rank correlation across pair tables.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from ..frozen import LINEAGE_PAIRS as _LINEAGE, SPEC

PANEL: list[str] = list(SPEC["panel"]["encoders"])
assert len(PANEL) == 16, f"expected 16 encoders in panel, got {len(PANEL)}"

FAMILY_ARCH: dict[str, str] = {
    "DINOv2": "ViT",
    "DINOv2-B": "ViT",
    "MAE-B": "ViT",
    "Sup-ViT-B": "ViT",
    "CLIP-LAION-B": "ViT",
    "ConvNeXt-B": "CNN",
    "ResNet50": "CNN",
    "BiomedCLIP": "ViT",
    "RAD-DINO": "ViT",
    "SAM": "ViT",
    "MedSAM": "ViT",
    "FetalCLIP": "ViT",
    "USFM": "ViT",
    "UltraSAM": "ViT",
    "MOFO": "ViT",
    "SD-DIFT": "UNet_Diffusion",
}

FAMILY_OBJ: dict[str, str] = {
    "DINOv2": "SSL_vision",
    "DINOv2-B": "SSL_vision",
    "MAE-B": "MIM",
    "Sup-ViT-B": "Supervised",
    "CLIP-LAION-B": "Vision_Language",
    "ConvNeXt-B": "Supervised",
    "ResNet50": "Supervised",
    "BiomedCLIP": "Vision_Language",
    "RAD-DINO": "SSL_vision",
    "SAM": "Promptable_Seg",
    "MedSAM": "Promptable_Seg",
    "FetalCLIP": "Vision_Language",
    "USFM": "MIM",
    "UltraSAM": "Promptable_Seg",
    "MOFO": "SSL_vision",
    "SD-DIFT": "Diffusion",
}

FAMILY_DOM: dict[str, str] = {
    "DINOv2": "Natural",
    "DINOv2-B": "Natural",
    "MAE-B": "Natural",
    "Sup-ViT-B": "Natural",
    "CLIP-LAION-B": "Natural",
    "ConvNeXt-B": "Natural",
    "ResNet50": "Natural",
    "BiomedCLIP": "Biomedical",
    "RAD-DINO": "Radiology",
    "SAM": "Natural",
    "MedSAM": "Biomedical",
    "FetalCLIP": "Ultrasound",
    "USFM": "Ultrasound",
    "UltraSAM": "Ultrasound",
    "MOFO": "Ultrasound",
    "SD-DIFT": "Natural",
}


def _canon(a: str, b: str) -> tuple[str, str]:
    ia = PANEL.index(a) if a in PANEL else 999
    ib = PANEL.index(b) if b in PANEL else 999
    if (ia, a) <= (ib, b):
        return (a, b)
    return (b, a)


LINEAGE_PAIRS: list[tuple[str, str]] = [_canon(a, b) for a, b in _LINEAGE]
ALL_PAIRS: list[tuple[str, str]] = list(combinations(PANEL, 2))
assert len(ALL_PAIRS) == 120
WITHOUT_LINEAGE: list[tuple[str, str]] = [
    p for p in ALL_PAIRS if p not in set(LINEAGE_PAIRS)
]
assert len(WITHOUT_LINEAGE) == 117


def all_120() -> list[tuple[str, str]]:
    """Return all 120 unordered pairs of the 16-encoder panel."""
    return list(ALL_PAIRS)


def lineage() -> list[tuple[str, str]]:
    """Return the 3 direct-lineage encoder pairs."""
    return list(LINEAGE_PAIRS)


def without_lineage_117() -> list[tuple[str, str]]:
    """Return the 117 encoder pairs after excluding the 3 lineage pairs."""
    return list(WITHOUT_LINEAGE)


def partition(
    pair_values: dict[tuple[str, str] | str, float],
    *,
    key_sep: str = "__",
) -> dict[str, dict[str, float]]:
    """Partition a ``{pair: value}`` map into 120, 117, and lineage 3."""
    norm: dict[tuple[str, str], float] = {}
    for k, v in pair_values.items():
        if isinstance(k, tuple):
            a, b = k
        elif key_sep in str(k):
            a, b = str(k).split(key_sep, 1)
        elif "/" in str(k):
            a, b = str(k).split("/", 1)
        else:
            raise ValueError(f"cannot parse pair key {k!r}")
        norm[_canon(a, b)] = float(v)

    def _stats(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        vals = np.array([norm[p] for p in pairs if p in norm], dtype=np.float64)
        if vals.size == 0:
            return {"n_pairs": 0, "mean": 0.0, "sd": 0.0, "median": 0.0, "iqr": 0.0}
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        return {
            "n_pairs": int(vals.size),
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "median": float(np.median(vals)),
            "iqr": float(q75 - q25),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    return {
        "all_120": _stats(ALL_PAIRS),
        "without_lineage_117": _stats(WITHOUT_LINEAGE),
        "lineage_3": _stats(LINEAGE_PAIRS),
    }


def same_family(
    family_of: dict[str, str],
    *,
    exclude_lineage: bool = False,
) -> list[tuple[str, str]]:
    """Return pairs sharing the same family label in ``family_of``."""
    base = WITHOUT_LINEAGE if exclude_lineage else ALL_PAIRS
    return [(a, b) for (a, b) in base if family_of.get(a) == family_of.get(b)]


def cross_family(
    family_of: dict[str, str],
    *,
    exclude_lineage: bool = False,
) -> list[tuple[str, str]]:
    """Return pairs from distinct family labels in ``family_of``."""
    base = WITHOUT_LINEAGE if exclude_lineage else ALL_PAIRS
    return [(a, b) for (a, b) in base if family_of.get(a) != family_of.get(b)]


def _lookup(pair_values: dict[Any, float], a: str, b: str) -> float:
    p = _canon(a, b)
    if p in pair_values:
        return float(pair_values[p])
    if (b, a) in pair_values:
        return float(pair_values[(b, a)])
    for sep in ("__", "/", "|", " vs "):
        k1, k2 = f"{p[0]}{sep}{p[1]}", f"{p[1]}{sep}{p[0]}"
        if k1 in pair_values:
            return float(pair_values[k1])
        if k2 in pair_values:
            return float(pair_values[k2])
    raise KeyError(f"pair {p} not found")


def pair_bootstrap(
    pair_values: dict[Any, float],
    group_a: list[tuple[str, str]],
    group_b: list[tuple[str, str]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap difference in means ``mean(group_a) - mean(group_b)``."""
    va = np.array([_lookup(pair_values, a, b) for (a, b) in group_a], dtype=np.float64)
    vb = np.array([_lookup(pair_values, a, b) for (a, b) in group_b], dtype=np.float64)
    point_a = float(va.mean())
    point_b = float(vb.mean())
    point_diff = point_a - point_b
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, va.size, size=(n_boot, va.size))
    ib = rng.integers(0, vb.size, size=(n_boot, vb.size))
    diffs = va[ia].mean(axis=1) - vb[ib].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_a": int(va.size),
        "n_b": int(vb.size),
        "mean_a": point_a,
        "sd_a": float(va.std(ddof=1)) if va.size > 1 else 0.0,
        "mean_b": point_b,
        "sd_b": float(vb.std(ddof=1)) if vb.size > 1 else 0.0,
        "diff": point_diff,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(diffs.std(ddof=1)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def encoder_bootstrap(
    pair_values: dict[Any, float],
    group_a: list[tuple[str, str]],
    group_b: list[tuple[str, str]],
    *,
    encoders: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Cluster bootstrap at encoder level for ``mean(group_a) - mean(group_b)``."""
    enc = list(PANEL if encoders is None else encoders)
    m = len(enc)
    idx_of = {e: i for i, e in enumerate(enc)}
    set_a = {_canon(a, b) for (a, b) in group_a}
    set_b = {_canon(a, b) for (a, b) in group_b}
    mat_val = np.zeros((m, m), dtype=np.float64)
    mat_in_a = np.zeros((m, m), dtype=bool)
    mat_in_b = np.zeros((m, m), dtype=bool)
    for i in range(m):
        for j in range(i + 1, m):
            p = _canon(enc[i], enc[j])
            try:
                v = _lookup(pair_values, enc[i], enc[j])
            except KeyError:
                continue
            mat_val[i, j] = mat_val[j, i] = v
            if p in set_a:
                mat_in_a[i, j] = mat_in_a[j, i] = True
            if p in set_b:
                mat_in_b[i, j] = mat_in_b[j, i] = True

    va0 = np.array(
        [_lookup(pair_values, a, b) for (a, b) in group_a], dtype=np.float64
    )
    vb0 = np.array(
        [_lookup(pair_values, a, b) for (a, b) in group_b], dtype=np.float64
    )
    point_diff = float(va0.mean() - vb0.mean())

    rng = np.random.default_rng(seed)
    draws: list[float] = []
    iu, ju = np.triu_indices(m, k=1)
    for _ in range(n_boot):
        pick = rng.integers(0, m, size=m)
        ii, jj = pick[iu], pick[ju]
        neq = ii != jj
        ii, jj = ii[neq], jj[neq]
        in_a = mat_in_a[ii, jj]
        in_b = mat_in_b[ii, jj]
        if not in_a.any() or not in_b.any():
            continue
        vals = mat_val[ii, jj]
        draws.append(float(vals[in_a].mean() - vals[in_b].mean()))
    arr = np.asarray(draws, dtype=np.float64)
    lo, hi = (
        np.percentile(arr, [2.5, 97.5])
        if arr.size
        else (float("nan"), float("nan"))
    )
    _ = idx_of
    return {
        "diff": point_diff,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n_valid_draws": int(arr.size),
        "n_boot": int(n_boot),
        "unit": "encoder",
        "seed": int(seed),
    }


def leave_one_encoder_out(
    pair_values: dict[Any, float],
    group_a: list[tuple[str, str]],
    group_b: list[tuple[str, str]],
    *,
    encoders: list[str] | None = None,
) -> dict[str, Any]:
    """Leave-one-encoder-out jackknife for ``mean(group_a) - mean(group_b)``."""
    enc = list(PANEL if encoders is None else encoders)
    per_dropped: dict[str, dict[str, float]] = {}
    diffs: list[float] = []
    for drop in enc:
        ga = [(a, b) for (a, b) in group_a if a != drop and b != drop]
        gb = [(a, b) for (a, b) in group_b if a != drop and b != drop]
        if not ga or not gb:
            continue
        va = np.array(
            [_lookup(pair_values, a, b) for (a, b) in ga], dtype=np.float64
        )
        vb = np.array(
            [_lookup(pair_values, a, b) for (a, b) in gb], dtype=np.float64
        )
        d = float(va.mean() - vb.mean())
        per_dropped[drop] = {
            "mean_a": float(va.mean()),
            "mean_b": float(vb.mean()),
            "diff": d,
            "n_a": int(va.size),
            "n_b": int(vb.size),
        }
        diffs.append(d)
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "min_diff": float(arr.min()) if arr.size else 0.0,
        "max_diff": float(arr.max()) if arr.size else 0.0,
        "mean_diff": float(arr.mean()) if arr.size else 0.0,
        "all_same_sign": (
            bool(np.all(arr > 0) or np.all(arr < 0)) if arr.size else False
        ),
        "per_dropped_encoder": per_dropped,
    }


def spearman_with_permutation(
    values_x: dict[Any, float],
    values_y: dict[Any, float],
    pairs: list[tuple[str, str]] | None = None,
    *,
    encoders: list[str] | None = None,
    n_perm: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Spearman rank correlation over pairs with a 16-encoder permutation test."""
    ps = ALL_PAIRS if pairs is None else list(pairs)
    enc = list(PANEL if encoders is None else encoders)
    m = len(enc)
    idx = {e: i for i, e in enumerate(enc)}
    x = np.array([_lookup(values_x, a, b) for (a, b) in ps], dtype=np.float64)
    y = np.array([_lookup(values_y, a, b) for (a, b) in ps], dtype=np.float64)
    rho, p_indep = spearmanr(x, y)
    rho = float(rho)

    mat_y = np.full((m, m), np.nan, dtype=np.float64)
    for a, b in ALL_PAIRS:
        if a in idx and b in idx:
            try:
                v = _lookup(values_y, a, b)
                mat_y[idx[a], idx[b]] = mat_y[idx[b], idx[a]] = v
            except KeyError:
                pass
    pair_i = np.array([idx[a] for (a, _) in ps], dtype=np.int64)
    pair_j = np.array([idx[b] for (_, b) in ps], dtype=np.int64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    rx -= rx.mean()
    rx_norm = float(np.linalg.norm(rx))

    rng = np.random.default_rng(seed)
    ge = 0
    valid = 0
    for _ in range(n_perm):
        perm = rng.permutation(m)
        yp = mat_y[perm[pair_i], perm[pair_j]]
        if np.isnan(yp).any():
            continue
        ry = np.argsort(np.argsort(yp)).astype(np.float64)
        ry -= ry.mean()
        denom = rx_norm * float(np.linalg.norm(ry))
        r_p = float(rx @ ry / denom) if denom > 0 else 0.0
        valid += 1
        if abs(r_p) >= abs(rho) - 1e-12:
            ge += 1
    p_perm = (ge + 1) / (valid + 1) if valid else 1.0
    return {
        "n_pairs": int(len(ps)),
        "spearman_rho": rho,
        "p_independent_reference": float(p_indep),
        "p_encoder_permutation": float(p_perm),
        "n_perm": int(valid),
        "seed": int(seed),
    }
