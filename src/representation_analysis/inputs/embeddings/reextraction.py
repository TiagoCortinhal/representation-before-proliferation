# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""SD-DIFT per-row-keyed ensemble re-extraction and device gate arbitration."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ...config import Config

DRAW_STRIDE: int = 1_000_003


def _checksum_short(values: np.ndarray) -> str:
    """Return 16-char SHA-256 prefix of a contiguous numpy array."""
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()[
        :16
    ]


class SDDIFTEnsembleExtractor:
    """Manages N=16 per-row-keyed SD-DIFT dense ensemble extraction and pooling.

    Ensures deterministic noise draws keyed by `row + draw * DRAW_STRIDE` and
    derives global-pooled features directly as the spatial mean of the dense
    ensemble so dense and pooled caches are consistent by construction.
    """

    def __init__(
        self,
        config: Config | None = None,
        n_draws: int = 16,
        draw_stride: int = DRAW_STRIDE,
    ) -> None:
        self.config = config or Config()
        self.n_draws = n_draws
        self.draw_stride = draw_stride

    def combine_partials(
        self,
        partials_dir: str | Path,
        out_dense_path: str | Path | None = None,
        out_pooled_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Combine sliced draw-sum partials into dense and pooled float16 caches."""
        partials_root = Path(partials_dir)
        found: dict[int, str] = {}
        covered: list[tuple[Path, list[int]]] = []

        for path in sorted(partials_root.glob("partial_*.npz")):
            with np.load(path) as store:
                ids = [int(d) for d in store["draws"]]
                for draw in ids:
                    if draw in found:
                        raise ValueError(
                            f"Draw {draw} duplicated in {found[draw]} and {path.name}"
                        )
                    found[draw] = path.name
                covered.append((path, ids))

        wanted = set(range(self.n_draws))
        if set(found) != wanted:
            missing = sorted(wanted - set(found))
            raise ValueError(
                f"Partials missing draws {missing} for N={self.n_draws}"
            )

        total: np.ndarray | None = None
        for path, _ in covered:
            with np.load(path) as store:
                block = np.asarray(store["sum"], dtype=np.float64)
            total = block if total is None else total + block
            del block
            gc.collect()

        if total is None:
            raise ValueError("No partial blocks loaded.")

        mean = total / float(self.n_draws)
        del total
        gc.collect()

        dense = mean.astype(np.float16)
        pooled = mean.mean(axis=(1, 2)).astype(np.float16)

        if out_dense_path:
            Path(out_dense_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(out_dense_path, dense)
        if out_pooled_path:
            Path(out_pooled_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(out_pooled_path, pooled)

        return {
            "n_draws": self.n_draws,
            "n_frames": int(dense.shape[0]),
            "draw_stride": self.draw_stride,
            "dense_shape": list(dense.shape),
            "pooled_shape": list(pooled.shape),
            "dense_checksum": _checksum_short(dense),
            "pooled_checksum": _checksum_short(pooled),
            "pooled_construction": (
                "spatial mean of the dense ensemble; exact because both "
                "the draw average and the spatial mean are linear"
            ),
        }


class MedSAMDeviceArbiter:
    """Validates device-equivalence gates and promotes staging cache files."""

    REQUIRED_FILES: tuple[str, ...] = (
        "E_MedSAM.npy",
        "MedSAM.geometry.npz",
        "MedSAM.provenance.json",
    )

    @classmethod
    def check_gate(
        cls, cache_dir: str | Path, expected_job_id: str | None = None
    ) -> tuple[bool, str]:
        """Verify complete MedSAM files and passing device-check record."""
        root = Path(cache_dir)
        try:
            for fname in cls.REQUIRED_FILES:
                fpath = root / fname
                if not fpath.exists() or fpath.stat().st_size == 0:
                    return False, f"file missing or empty: {fname}"
            devcheck = json.loads(
                (root / "devcheck" / "MedSAM.json").read_text()
            )
            prov = json.loads((root / "MedSAM.provenance.json").read_text())
        except Exception as exc:
            return False, f"unreadable: {exc}"

        if devcheck.get("passes") is not True:
            return False, f"devcheck passes={devcheck.get('passes')}"
        if expected_job_id is not None:
            if str(devcheck.get("slurm_job_id")) != str(expected_job_id):
                return False, "devcheck job_id mismatch"
            if str(prov.get("slurm_job_id")) != str(expected_job_id):
                return False, "provenance job_id mismatch"
        detail = (
            f"max_norm_rel={devcheck.get('max_norm_rel_err'):.3g} "
            f"min_cos={devcheck.get('min_cosine'):.8f}"
        )
        return True, detail
