# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representation Topology Divergence (RTD) on the CPU ripser backend."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import pairwise_distances

from ...config import Config, frozen
from ...measures import ReleaseSpace
from ..capacity.resnet_series import PANEL_ENCODERS

RTD_COMMIT: str = "f47c99e"
RIPSER_VERSION_PINNED: str = "0.6.15"
RTD_BACKEND_DESC: str = "ripser 0.6.15 (CPU), in place of ripserplusplus"


def _sha256_file(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RepresentationTopologyDivergenceAnalyzer:
    """Computes symmetric H1 cross-barcode length (RTD) across 120 encoder pairs.

    Implements Barannikov et al. (2022) Representation Topology Divergence on
    the CPU `ripser` backend over 500-frame subsampled trials with synchronized
    per-trial index sets, shuffled null controls, and Spearman correlation
    against the primary alignment measures.
    """

    def __init__(
        self,
        config: Config | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
        trials: int = 10,
        batch_size: int = 500,
        trial_seed_start: int = 1,
    ) -> None:
        self.config = config or Config()
        self.encoders = encoders
        self.trials = trials
        self.batch_size = batch_size
        self.trial_seed_start = trial_seed_start

    @staticmethod
    def rtd_identity(
        ripser_version: str = RIPSER_VERSION_PINNED,
        backend: str = RTD_BACKEND_DESC,
    ) -> dict[str, str]:
        """Return the provenance identity block stamped into every RTD record."""
        return {
            "label": (
                "RTD (Barannikov et al. 2022) computed with the CPU ripser backend"
            ),
            "method": (
                "Representation Topology Divergence (Barannikov et al. 2022): "
                "the symmetric mean of the H1 cross-barcode total length in "
                "both directions (rtd1), averaged over trials of 500-frame subsamples"
            ),
            "rtd_source_repo": "IlyaTrofimov/RTD",
            "rtd_commit": RTD_COMMIT,
            "ripser_version": ripser_version,
            "ripser_version_pinned": RIPSER_VERSION_PINNED,
            "backend": backend,
            "backend_substitution_method": (
                "barcodes computed with the CPU `ripser` package in place of "
                "the CUDA-only `ripserplusplus`; same lower-distance input, "
                "same {dimension: Nx2 birth/death} barcode structure, no "
                "downstream RTD math changed."
            ),
        }

    @staticmethod
    def calc_embed_dist_cpu(
        cloud_a: np.ndarray,
        cloud_b: np.ndarray,
        dim: int = 1,
        norm: str = "quantile",
        metric: str = "euclidean",
    ) -> dict[int, np.ndarray]:
        """Compute cross-barcode persistence diagrams for two point clouds."""
        from ripser import ripser as ripser_cpu

        n_pts = cloud_a.shape[0]
        r1 = pairwise_distances(cloud_a, cloud_a, metric=metric)
        r2 = pairwise_distances(cloud_b, cloud_b, metric=metric)

        if norm == "median":
            r1 = r1 / np.median(r1)
            r2 = r2 / np.median(r2)
        elif norm == "quantile":
            r1 = r1 / np.quantile(r1, 0.9)
            r2 = r2 / np.quantile(r2, 0.9)
        elif norm == "mean":
            r1 = r1 / np.mean(r1)
            r2 = r2 / np.mean(r2)
        else:
            raise ValueError(f"Unknown norm type: {norm}")

        dist_2n = np.zeros((2 * n_pts, 2 * n_pts), dtype=np.float64)
        dist_2n[n_pts:, :n_pts] = r1
        dist_2n[:n_pts, n_pts:] = r1.T
        dist_2n[n_pts:, n_pts:] = np.minimum(r1, r2)

        mean_r1 = r1.mean()
        dist_2n[dist_2n < mean_r1 * 1e-6] = 0.0
        dgms = ripser_cpu(dist_2n, maxdim=dim, distance_matrix=True)["dgms"]
        return {
            d: np.asarray(dgms[d], dtype=np.float64).reshape(-1, 2)
            for d in range(len(dgms))
        }

    @classmethod
    def rtd1_cpu(cls, cloud_a: np.ndarray, cloud_b: np.ndarray) -> float:
        """Compute symmetric H1 cross-barcode total length between two clouds."""
        barc_ab = cls.calc_embed_dist_cpu(cloud_a, cloud_b, dim=1)
        barc_ba = cls.calc_embed_dist_cpu(cloud_b, cloud_a, dim=1)
        h1_ab = (
            float(np.sum(barc_ab[1][:, 1] - barc_ab[1][:, 0]))
            if 1 in barc_ab and len(barc_ab[1]) > 0
            else 0.0
        )
        h1_ba = (
            float(np.sum(barc_ba[1][:, 1] - barc_ba[1][:, 0]))
            if 1 in barc_ba and len(barc_ba[1]) > 0
            else 0.0
        )
        return 0.5 * (h1_ab + h1_ba)

    @staticmethod
    def trial_index_sets(
        n_rows: int, batch_size: int, seeds: list[int]
    ) -> list[np.ndarray]:
        """Generate synchronized per-trial frame index sets using legacy RNG."""
        index_sets: list[np.ndarray] = []
        for seed in seeds:
            np.random.seed(int(seed))
            order = list(range(n_rows))
            np.random.shuffle(order)
            index_sets.append(np.asarray(order[:batch_size], dtype=int))
        return index_sets

    def load_scores(
        self, space_path: str | Path, want_pixels: bool = False
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None, int]:
        """Load E_<Encoder> scores (and optionally E_pixels) from `.npz`."""
        store = np.load(space_path, allow_pickle=True)
        scores: dict[str, np.ndarray] = {}
        for name in self.encoders:
            key = f"E_{name}"
            if key not in store:
                raise KeyError(f"{space_path} carries no {key}")
            scores[name] = np.ascontiguousarray(
                np.asarray(store[key], dtype=np.float64)
            )
        pixels = None
        if want_pixels:
            if "E_pixels" not in store:
                raise KeyError(f"{space_path} carries no E_pixels")
            pixels = np.ascontiguousarray(
                np.asarray(store["E_pixels"], dtype=np.float64)
            )
        n_rows = int(scores[self.encoders[0]].shape[0])
        return scores, pixels, n_rows

    def rtd_over_trials(
        self,
        scores: dict[str, np.ndarray],
        pairs: list[tuple[str, str]],
        index_sets: list[np.ndarray],
    ) -> tuple[
        dict[tuple[str, str], float], dict[tuple[str, str], list[float]]
    ]:
        """Compute RTD per pair averaged across trials on shared frame subsets."""
        per_trial: dict[tuple[str, str], list[float]] = {
            pair: [] for pair in pairs
        }
        for idx in index_sets:
            sub = {name: block[idx] for name, block in scores.items()}
            for enc_a, enc_b in pairs:
                per_trial[(enc_a, enc_b)].append(
                    self.rtd1_cpu(sub[enc_a], sub[enc_b])
                )
        means = {
            pair: float(np.mean(values)) for pair, values in per_trial.items()
        }
        return means, per_trial

    def pixel_reference(
        self,
        scores: dict[str, np.ndarray],
        pixels: np.ndarray,
        index_sets: list[np.ndarray],
    ) -> tuple[dict[str, float], dict[str, list[float]]]:
        """Compute RTD of each encoder against the raw-image pixel cloud."""
        per_trial: dict[str, list[float]] = {name: [] for name in scores}
        for idx in index_sets:
            px = pixels[idx]
            for name, block in scores.items():
                per_trial[name].append(self.rtd1_cpu(block[idx], px))
        means = {
            name: float(np.mean(values)) for name, values in per_trial.items()
        }
        return means, per_trial

    def rtd_null(
        self,
        scores: dict[str, np.ndarray],
        pairs: list[tuple[str, str]],
        n_rows: int,
        shuffles: int = 10,
        seed: int = 0,
    ) -> tuple[np.ndarray, dict[tuple[str, str], dict[str, Any]]]:
        """Break frame correspondence by permuting one encoder's rows."""
        np.random.seed(int(seed))
        order = list(range(n_rows))
        np.random.shuffle(order)
        idx = np.asarray(order[: self.batch_size], dtype=int)
        rng = np.random.default_rng(seed)
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for enc_a, enc_b in pairs:
            left, right = scores[enc_a][idx], scores[enc_b][idx]
            values: list[float] = []
            for _ in range(shuffles):
                perm = rng.permutation(len(idx))
                values.append(self.rtd1_cpu(left[perm], right))
            out[(enc_a, enc_b)] = {
                "shuffled_rtd": values,
                "mean": float(np.mean(values)),
                "std": (
                    float(np.std(values, ddof=1))
                    if len(values) > 1
                    else float("nan")
                ),
                "n_shuffles": int(shuffles),
                "shuffled_encoder": enc_a,
            }
        return idx, out

    @staticmethod
    def build_matrix(
        values_by_pair: dict[tuple[str, str], float], order: list[str]
    ) -> np.ndarray:
        """Assemble symmetric MxM matrix from pairwise dictionary."""
        index = {name: i for i, name in enumerate(order)}
        size = len(order)
        out = np.full((size, size), np.nan)
        for (enc_a, enc_b), value in values_by_pair.items():
            i, j = index[enc_a], index[enc_b]
            out[i, j] = out[j, i] = value
        return out

    @classmethod
    def correlate_with_measure(
        cls,
        rtd_by_pair: dict[tuple[str, str], float],
        other_by_pair: dict[tuple[str, str], float],
        order: list[str],
        pairs: list[tuple[str, str]],
        n_perm: int = 2000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Compute Spearman rho, encoder-permutation p-value, and LOEO range."""
        index = {name: i for i, name in enumerate(order)}
        rtd_vec = np.asarray([rtd_by_pair[p] for p in pairs], dtype=float)
        other_vec = np.asarray([other_by_pair[p] for p in pairs], dtype=float)
        rho_obs = float(spearmanr(rtd_vec, other_vec).correlation)

        rtd_mat = cls.build_matrix(rtd_by_pair, order)
        rng = np.random.default_rng(seed)
        count = 0
        for _ in range(int(n_perm)):
            perm = rng.permutation(len(order))
            permuted = rtd_mat[np.ix_(perm, perm)]
            relabelled = np.asarray(
                [permuted[index[a], index[b]] for a, b in pairs], dtype=float
            )
            rho = float(spearmanr(relabelled, other_vec).correlation)
            if abs(rho) >= abs(rho_obs):
                count += 1
        p_value = (count + 1) / (int(n_perm) + 1)

        loeo: dict[str, float] = {}
        for encoder in order:
            kept = [p for p in pairs if encoder not in p]
            r_sub = np.asarray([rtd_by_pair[p] for p in kept], dtype=float)
            o_sub = np.asarray([other_by_pair[p] for p in kept], dtype=float)
            loeo[encoder] = float(spearmanr(r_sub, o_sub).correlation)
        loeo_values = np.asarray(list(loeo.values()), dtype=float)
        return {
            "spearman_rho": rho_obs,
            "n_pairs": len(pairs),
            "permutation_p_value": float(p_value),
            "permutation_draws": int(n_perm),
            "leave_one_encoder_out_rho": loeo,
            "leave_one_encoder_out_range": [
                float(np.min(loeo_values)),
                float(np.max(loeo_values)),
            ],
        }


class ByPathPixelRTDAnalyzer:
    """Rebuilds and evaluates the RTD pixel reference row strictly by path."""

    def __init__(
        self,
        config: Config | None = None,
        rtd_analyzer: RepresentationTopologyDivergenceAnalyzer | None = None,
    ) -> None:
        self.config = config or Config()
        self.rtd_analyzer = (
            rtd_analyzer
            or RepresentationTopologyDivergenceAnalyzer(self.config)
        )

    def build_bypath_pixel_export(
        self,
        pin_space_path: str | Path,
        dense_geometry_path: str | Path,
        cache_frames_path: str | Path,
        frame_list_path: str | Path,
        masks_dir: str | Path,
        listing_path: str | Path,
        export_out_path: str | Path,
    ) -> dict[str, Any]:
        """Build 150-d standardised raw-image pixel cloud joined by path."""
        from ...experiments.frames.pixels import (
            detector_transform,
            pixel_matrices,
        )
        from ...inputs.sources import FrameSource

        sp = np.load(pin_space_path, allow_pickle=True)
        rows = np.asarray(sp["rows"]).astype(int)
        order = [str(x) for x in sp["encoder_order"]]
        canon = hashlib.sha256(
            np.ascontiguousarray(np.sort(np.unique(rows))).tobytes()
        ).hexdigest()

        geo = np.load(dense_geometry_path, allow_pickle=True)
        gpos = {
            int(r): i
            for i, r in enumerate(np.asarray(geo["rows"]).astype(int))
        }
        gpaths = [str(p) for p in geo["paths"]]
        paths = [gpaths[gpos[int(r)]] for r in rows]

        fr = np.load(cache_frames_path, allow_pickle=True)
        cpos = {str(p): i for i, p in enumerate(fr["path"])}
        hit = sum(1 for p in paths if p in cpos)
        if hit != len(rows):
            raise ValueError(f"Pin paths in frames.npz: {hit}/{len(rows)}")

        source = FrameSource(self.config, condition="no-text")
        cohort = frozen.cohort_of(str(frame_list_path))
        store = source.masks(Path(masks_dir), cohort)
        index_of = source.frame_index(str(listing_path), cohort)
        prepare = detector_transform(store, index_of, "no-text")
        flat = pixel_matrices(list(paths), [64], prepare=prepare)[64]

        builder = ReleaseSpace(
            self.config, width=150, prescale="standardise"
        )
        pix = builder.build(
            "pixels", np.asarray(flat, dtype=np.float64)
        ).unwhitened

        payload: dict[str, Any] = {
            f"E_{enc}": np.asarray(sp[f"E_{enc}"], dtype=np.float64)
            for enc in order
        }
        payload.update(
            {
                "E_pixels": pix,
                "rows": rows,
                "paths": np.array(paths),
                "encoder_order": np.array(order),
            }
        )
        np.savez(export_out_path, **payload)
        return {
            "pin_space_path": str(pin_space_path),
            "pin_space_sha256": _sha256_file(pin_space_path),
            "pin_rows_sha256": canon,
            "export_path": str(export_out_path),
            "export_sha256": _sha256_file(export_out_path),
            "cohort": cohort,
            "pixel_width": int(pix.shape[1]),
            "n_rows": len(rows),
            "encoder_order": order,
        }
