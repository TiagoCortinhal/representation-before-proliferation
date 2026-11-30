#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Cohort and biometric frame list builders and readers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ...cohorts import COHORTS as _COHORT_REGISTRY
from ...config import Config
from ..sources.frames import FrameSource

COHORTS: tuple[str, ...] = ("FETAL_PLANES", "UCL", "HC18", "AFRICAN")
BIOMETRIC: tuple[str, ...] = ("Fetal brain", "Fetal abdomen", "Fetal femur")
SUBPLANE_COLUMN: str = "Brain_plane"


def _default_out_dir(out_dir: str | Path | None = None) -> Path:
    if out_dir is not None:
        return Path(out_dir)
    return Config().paths.frame_lists_root()


def _str_arr(values: list[Any] | np.ndarray) -> np.ndarray:
    s = [str(v) for v in values]
    width = max((len(x) for x in s), default=1)
    return np.asarray(s, dtype=f"<U{max(width, 1)}")


def build(cohort: str, cfg: Config | None = None) -> dict[str, np.ndarray]:
    """Build canonical frame-list arrays for ``cohort`` from cache and CSVs."""
    cfg = cfg or Config()
    cache = cfg.paths.cohort_cache_v2(cohort)
    src = FrameSource.from_cache(cache)
    frames = np.asarray(src.frames)
    n = int(frames.shape[0])
    idx = np.arange(n, dtype=np.int64)
    stems = _str_arr([Path(str(p)).stem for p in frames])

    if cohort == "FETAL_PLANES":
        raw_lbl = (
            cfg.paths.data
            / "embeddings"
            / "pooled"
            / "fp_emb"
            / "fp_labels.npz"
        )
        if not raw_lbl.exists():
            raw_lbl = cfg.paths.data / "metadata" / "labels" / "fp_labels.npz"
        z = np.load(raw_lbl, allow_pickle=False)
        plane = _str_arr(z["plane"])
        machine = _str_arr(z["machine"])
        operator = _str_arr(z["operator"])
        patient = _str_arr([f"FP_P{int(p):04d}" for p in z["patient"]])
        csv_path = (
            cfg.paths.cohort_root("FETAL_PLANES") / "FETAL_PLANES_DB_data.csv"
        )
        sub_by_stem: dict[str, str] = {}
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh, delimiter=";")
                for r in reader:
                    sub_by_stem[r["Image_name"].strip()] = r[
                        SUBPLANE_COLUMN
                    ].strip()
        sub_plane = _str_arr(
            [sub_by_stem.get(str(s), "Unknown") for s in stems]
        )
        return {
            "row_index": idx,
            "frame_id": stems,
            "frame_path": _str_arr(frames),
            "patient_id": patient,
            "plane": plane,
            "sub_plane": sub_plane,
            "scanner": machine,
            "operator": operator,
        }

    cohort_obj = _COHORT_REGISTRY[cohort]
    labels = cohort_obj.load_labels(cfg.paths.cohort_root(cohort), frames)
    plane = _str_arr(labels.get("plane", ["Unknown"] * n))
    patient_raw = labels.get(
        "patient",
        labels.get("patient_id", [f"{cohort}_{i}" for i in range(n)]),
    )
    patient = _str_arr([f"{cohort}_{p}" for p in patient_raw])
    scanner = _str_arr(
        labels.get("scanner", labels.get("machine", ["Unknown"] * n))
    )
    operator = _str_arr(labels.get("operator", ["Unknown"] * n))
    sub_plane = _str_arr(labels.get("sub_plane", ["Unknown"] * n))
    return {
        "row_index": idx,
        "frame_id": stems,
        "frame_path": _str_arr(frames),
        "patient_id": patient,
        "plane": plane,
        "sub_plane": sub_plane,
        "scanner": scanner,
        "operator": operator,
    }


def write(
    cohort: str,
    out_dir: str | Path | None = None,
    cfg: Config | None = None,
) -> Path:
    """Build and write ``<cohort>.npz`` to ``out_dir``."""
    base = _default_out_dir(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    data = build(cohort, cfg=cfg)
    p = base / f"{cohort}.npz"
    np.savez_compressed(p, **data)
    return p


def read(
    cohort: str,
    out_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Read frame list by name."""
    base = _default_out_dir(out_dir)
    p = base / (cohort if str(cohort).endswith(".npz") else f"{cohort}.npz")
    if not p.exists():
        if cohort in COHORTS:
            write(cohort, out_dir=base)
        else:
            raise FileNotFoundError(f"Frame list not found: {p}")
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _subset(
    data: dict[str, np.ndarray], keep_pos: np.ndarray
) -> dict[str, np.ndarray]:
    pos = np.sort(np.asarray(keep_pos, dtype=np.int64))
    return {k: np.asarray(v)[pos] for k, v in data.items()}


def african_unique(
    out_dir: str | Path | None = None,
    dup_json: str | Path | None = None,
) -> Path:
    """Write ``AFRICAN_unique403.npz`` deduplicating frames."""
    base = _default_out_dir(out_dir)
    afr = read("AFRICAN", out_dir=base)
    n = int(afr["row_index"].shape[0])
    drop: set[int] = set()
    if dup_json is not None and Path(dup_json).exists():
        rec = json.loads(Path(dup_json).read_text())
        for grp in rec.get("duplicate_groups", []):
            rows = sorted(int(r) for r in grp.get("rows", []))
            for r in rows[1:]:
                drop.add(r)
    keep = np.array(
        [i for i in range(n) if int(afr["row_index"][i]) not in drop],
        dtype=np.int64,
    )
    sub = _subset(afr, keep)
    out = base / "AFRICAN_unique403.npz"
    np.savez_compressed(out, **sub)
    return out


def build_biometric(
    out_dir: str | Path | None = None,
    *,
    n_per_plane: int = 354,
    n_draws: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Build biometric frame lists and 20 patient-level balanced draws."""
    base = _default_out_dir(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    fp = read("FETAL_PLANES", out_dir=base)
    bio_mask = np.isin(fp["plane"], BIOMETRIC)
    bio_pos = np.nonzero(bio_mask)[0]
    fp_bio = _subset(fp, bio_pos)
    p_nat = base / "FP_BIOMETRIC_natural.npz"
    np.savez_compressed(p_nat, **fp_bio)

    bal_dir = base / "FP_BIOMETRIC_balanced"
    bal_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    draws_written: list[str] = []
    for d in range(1, n_draws + 1):
        picked: list[int] = []
        for pl in BIOMETRIC:
            pl_pos = np.nonzero(fp["plane"] == pl)[0]
            pats = np.unique(fp["patient_id"][pl_pos])
            order = rng.permutation(pats.size)
            bag: list[int] = []
            for idx_p in order:
                pat = pats[idx_p]
                rows_p = pl_pos[fp["patient_id"][pl_pos] == pat]
                bag.extend(int(r) for r in rows_p)
                if len(bag) >= n_per_plane:
                    break
            picked.extend(sorted(bag[:n_per_plane]))
        sub = _subset(fp, np.array(sorted(picked), dtype=np.int64))
        dp = bal_dir / f"draw_{d:02d}.npz"
        np.savez_compressed(dp, **sub)
        draws_written.append(str(dp))

    for ext in ("UCL", "HC18"):
        ext_data = read(ext, out_dir=base)
        m = np.isin(ext_data["plane"], BIOMETRIC)
        np.savez_compressed(
            base / f"{ext}_BIOMETRIC.npz",
            **_subset(ext_data, np.nonzero(m)[0]),
        )

    afr_u = base / "AFRICAN_unique403.npz"
    if afr_u.exists():
        au = read("AFRICAN_unique403", out_dir=base)
        m = np.isin(au["plane"], BIOMETRIC)
        np.savez_compressed(
            base / "AFRICAN_BIOMETRIC_unique.npz",
            **_subset(au, np.nonzero(m)[0]),
        )

    return {
        "FP_BIOMETRIC_natural": str(p_nat),
        "n_natural": int(bio_pos.size),
        "n_balanced_draws": len(draws_written),
        "n_per_plane": int(n_per_plane),
    }


def matched_draws(
    out_dir: str | Path | None = None,
    *,
    n_draws: int = 20,
    seed: int = 0,
) -> list[Path]:
    """Build 20 patient-level brain subsamples matching UCL and HC18."""
    base = _default_out_dir(out_dir)
    fp = read("FETAL_PLANES", out_dir=base)
    brain_pos = np.nonzero(fp["plane"] == "Fetal brain")[0]
    pats = np.unique(fp["patient_id"][brain_pos])
    m_dir = base / "matched_brain"
    m_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target_name, target_n in (("UCL808", 808), ("HC18_999", 999)):
        rng = np.random.default_rng(seed)
        for d in range(1, n_draws + 1):
            order = rng.permutation(pats.size)
            bag: list[int] = []
            for idx_p in order:
                pat = pats[idx_p]
                rows_p = brain_pos[fp["patient_id"][brain_pos] == pat]
                bag.extend(int(r) for r in rows_p)
                if len(bag) >= target_n:
                    break
            sub = _subset(fp, np.array(sorted(bag[:target_n]), dtype=np.int64))
            p = m_dir / f"FP_brain_{target_name}_draw{d:02d}.npz"
            np.savez_compressed(p, **sub)
            written.append(p)
    return written
