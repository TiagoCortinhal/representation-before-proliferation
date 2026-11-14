# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Patch-level 7x7 representational agreement and neighbour exclusion."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from ...config import Config
from ...config.frozen import (
    CANONICAL_K_FRACTION,
    check_neighbourhood_rule,
    measure_neighbourhood,
)
from ...config.runtime import realised_threads, thread_pool_value
from ...measures.alignment import (
    cknna_sparse,
    debiased_cka_features,
    mutual_knn_score,
    procrustes_similarity,
    top_k_indices,
)
from ..capacity.resnet_series import MEASURES, PANEL_ENCODERS
from .alignment import (
    COVERAGE_TOLERANCE,
    PatchGridAligner,
)

K_RULE_FRAC: float = CANONICAL_K_FRACTION


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Normalise rows of a 2D array to unit L2 norm."""
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)


def _overlap_rows(
    indices_a: np.ndarray, indices_b: np.ndarray, k: int
) -> np.ndarray:
    """Vectorised row-wise neighbour set intersection divided by k."""
    concat = np.sort(np.concatenate([indices_a, indices_b], axis=1), axis=1)
    duplicates = (concat[:, 1:] == concat[:, :-1]) & (concat[:, 1:] >= 0)
    return duplicates.sum(axis=1) / float(k)


class PatchAgreementAnalyzer:
    """Evaluates patch-level representational agreement on the common 7x7 grid.

    Supports FETAL_PLANES and HC18 cohorts, rule-based neighbourhood sizing,
    same-image and same-position neighbour exclusions, per-position centring,
    shuffled null controls, and patch-level raw-image references.
    """

    def __init__(
        self,
        config: Config | None = None,
        aligner: PatchGridAligner | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
    ) -> None:
        self.config = config or Config()
        self.aligner = aligner or PatchGridAligner(self.config)
        self.encoders = encoders

    @property
    def grid_size(self) -> int:
        """Grid resolution per axis (default 7)."""
        return self.aligner.grid_size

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

    def dense_index_map(
        self, encoder_name: str, cohort: str, dense_root: str | Path
    ) -> dict[str, int]:
        """Map original image path strings to row indices in the dense array."""
        geom_path, _ = self.dense_files(encoder_name, cohort, dense_root)
        geo = np.load(geom_path, allow_pickle=True)
        paths = [str(p) for p in geo["paths"]]
        return {p: idx for idx, p in enumerate(paths)}

    def knn_indices(
        self, features: np.ndarray, k: int, extra: int = 0
    ) -> np.ndarray:
        """Compute Euclidean kNN indices on L2-normalised rows (self excluded)."""
        normed = _l2_normalise(features.astype(np.float64))
        nn_k = min(normed.shape[0], k + 1 + extra)
        nbrs = NearestNeighbors(
            n_neighbors=nn_k, algorithm="brute", metric="euclidean"
        ).fit(normed)
        ind = nbrs.kneighbors(normed, return_distance=False)
        return ind[:, 1:]

    def build_patch_universe(
        self,
        image_paths: list[str],
        cohort: str,
        dense_root: str | Path,
        n_patches: int = 20000,
        components: int = 150,
        seed: int = 0,
        positions_filter: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Pool all encoders onto 7x7 cells, intersect coverage, and fit 150-d PCA."""
        n_img = len(image_paths)
        g = self.grid_size
        idx_maps = {
            enc: self.dense_index_map(enc, cohort, dense_root)
            for enc in self.encoders
        }
        arrays = {
            enc: np.load(
                self.dense_files(enc, cohort, dense_root)[1], mmap_mode="r"
            )
            for enc in self.encoders
        }
        sizes: list[tuple[int, int]] = []
        for path in image_paths:
            with Image.open(path) as img:
                sizes.append(img.size)

        pooled: dict[str, np.ndarray] = {}
        covmask: dict[str, np.ndarray] = {}
        covfrac_mean: dict[str, np.ndarray] = {}

        for enc in self.encoders:
            _, arr_path = self.dense_files(enc, cohort, dense_root)
            gh, gw = self.aligner.native_grid_shape(arr_path)
            arr = arrays[enc]
            channels = (
                int(arr.shape[3])
                if arr.ndim == 4
                else int(np.asarray(arr[0]).reshape(gh, gw, -1).shape[2])
            )
            p_grid = np.zeros((n_img, g, g, channels), dtype=np.float32)
            m_grid = np.zeros((n_img, g, g), dtype=bool)
            cf_sum = np.zeros((g, g), dtype=np.float64)
            imap = idx_maps[enc]

            for t_idx, path in enumerate(image_paths):
                if path not in imap:
                    raise KeyError(
                        f"Path missing in {enc} dense geometry: {path}"
                    )
                grid_feat = np.asarray(arr[imap[path]]).reshape(gh, gw, -1)
                width, height = sizes[t_idx]
                pg, cov = self.aligner.pool_image(
                    enc, grid_feat, float(width), float(height)
                )
                p_grid[t_idx] = pg.astype(np.float32)
                m_grid[t_idx] = cov >= self.aligner.cov_tol
                cf_sum += np.clip(cov, 0.0, 1.0)

            pooled[enc] = p_grid
            covmask[enc] = m_grid
            covfrac_mean[enc] = cf_sum / float(max(n_img, 1))

        allcov = np.ones((n_img, g, g), dtype=bool)
        for enc in self.encoders:
            allcov &= covmask[enc]

        positions_before = [
            [int(i), int(j)] for i, j in np.argwhere(allcov.any(axis=0))
        ]
        if positions_filter:
            pmask = np.zeros((g, g), dtype=bool)
            for r_idx, c_idx in positions_filter:
                pmask[r_idx, c_idx] = True
            allcov &= pmask[None, :, :]

        coords = np.argwhere(allcov)
        n_avail = int(len(coords))
        if n_avail == 0:
            raise ValueError("No common covered patches found across encoders.")

        pos_any = allcov.any(axis=0)
        pos_count = allcov.sum(axis=0).astype(int)
        kept_positions = [[int(i), int(j)] for i, j in np.argwhere(pos_any)]
        coverage_export: dict[str, Any] = {
            "n_kept_positions": len(kept_positions),
            "kept_positions_row_col": kept_positions,
            "images_all_covered_per_cell": pos_count.tolist(),
            "per_encoder_mean_cov_fraction": {
                enc: covfrac_mean[enc].round(6).tolist()
                for enc in self.encoders
            },
            "cov_tol": self.aligner.cov_tol,
            "n_positions_before_restriction": len(positions_before),
            "positions_before_restriction_row_col": positions_before,
            "restricted_to_row_col": (
                [list(p) for p in positions_filter]
                if positions_filter
                else None
            ),
        }

        rng = np.random.default_rng(seed)
        take = min(n_patches, n_avail)
        sel = coords[rng.choice(n_avail, size=take, replace=False)]

        feats150: dict[str, np.ndarray] = {}
        for enc in self.encoders:
            p_grid = pooled[enc]
            mat = np.stack([p_grid[img, i, j] for img, i, j in sel]).astype(
                np.float64
            )
            mu = mat.mean(0)
            sd = mat.std(0)
            sd[sd == 0.0] = 1.0
            mat_std = (mat - mu) / sd
            width_pca = min(components, mat_std.shape[1], mat_std.shape[0])
            feats150[enc] = PCA(
                n_components=width_pca,
                svd_solver="full",
                whiten=False,
                random_state=0,
            ).fit_transform(mat_std)

        return {
            "paths": image_paths,
            "sel": sel,
            "pooled": pooled,
            "feats150": feats150,
            "take": int(take),
            "n_avail": n_avail,
            "coverage_summary": coverage_export,
        }

    def compute_position_arms(
        self,
        sel: np.ndarray,
        pooled: dict[str, np.ndarray],
        feats150: dict[str, np.ndarray],
        uncentred_measures: dict[str, Any],
        k: int,
        components: int = 150,
    ) -> dict[str, Any]:
        """Compute per-grid-position centring and neighbour exclusion arms."""
        g = self.grid_size
        take = int(len(sel))
        img_id = sel[:, 0].astype(np.int64)
        pos_id = (sel[:, 1] * g + sel[:, 2]).astype(np.int64)
        pairs = [
            (self.encoders[i], self.encoders[j])
            for i in range(len(self.encoders))
            for j in range(i + 1, len(self.encoders))
        ]

        feats_pc: dict[str, np.ndarray] = {}
        for enc in self.encoders:
            p_grid = pooled[enc]
            mat = np.stack([p_grid[img, i, j] for img, i, j in sel]).astype(
                np.float64
            )
            for pid in np.unique(pos_id):
                mrow = pos_id == pid
                mat[mrow] -= mat[mrow].mean(0)
            mu = mat.mean(0)
            sd = mat.std(0)
            sd[sd == 0.0] = 1.0
            mat_std = (mat - mu) / sd
            width_pca = min(components, mat_std.shape[1], mat_std.shape[0])
            feats_pc[enc] = PCA(
                n_components=width_pca,
                svd_solver="full",
                whiten=False,
                random_state=0,
            ).fit_transform(mat_std)

        pp: dict[str, dict[tuple[str, str], float]] = {
            "debiased_cka": {},
            "procrustes": {},
            "mutual_knn": {},
            "cknna": {},
        }
        for enc_a, enc_b in pairs:
            xa, xb = feats_pc[enc_a], feats_pc[enc_b]
            pp["debiased_cka"][(enc_a, enc_b)] = float(
                debiased_cka_features(xa, xb)
            )
            pp["procrustes"][(enc_a, enc_b)] = float(
                procrustes_similarity(xa, xb)
            )
            la, lb = _l2_normalise(xa), _l2_normalise(xb)
            pp["mutual_knn"][(enc_a, enc_b)] = float(
                mutual_knn_score(la, lb, k=k, normalize=False)
            )
            if k < 2:
                pp["cknna"][(enc_a, enc_b)] = float("nan")
            else:
                idx_a, sim_a = top_k_indices(la, k)
                idx_b, sim_b = top_k_indices(lb, k)
                pp["cknna"][(enc_a, enc_b)] = float(
                    cknna_sparse(idx_a, sim_a, idx_b, sim_b)
                )

        centred: dict[str, Any] = {}
        for mname, dd in pp.items():
            vals = [dd[p] for p in pairs if np.isfinite(dd[p])]
            centred[mname] = {
                "mean_120": float(np.mean(vals)) if vals else None,
                "n_pairs_estimable": len(vals),
                "uncentred_mean_120": uncentred_measures[mname]["mean_120"],
                "per_pair": {f"{a}|{b}": dd[(a, b)] for a, b in pairs},
            }

        per_img = np.bincount(img_id)
        per_pos = np.bincount(pos_id)
        extra = int(per_img.max() + per_pos.max())
        arms = (
            "unrestricted",
            "same_image_excluded",
            "same_position_excluded",
            "both_excluded",
        )
        knn_arm: dict[str, dict[str, np.ndarray]] = {}
        for enc in self.encoders:
            big = self.knn_indices(feats150[enc], k, extra=extra)
            s_img = img_id[big] == img_id[:, None]
            s_pos = pos_id[big] == pos_id[:, None]

            def _first_k(
                keep_mask: np.ndarray, big_arr: np.ndarray = big
            ) -> np.ndarray:
                order = np.argsort(~keep_mask, axis=1, kind="stable")
                idx = np.take_along_axis(big_arr, order, axis=1)[:, :k]
                ok = np.take_along_axis(keep_mask, order, axis=1)[:, :k]
                return np.where(ok, idx, -1)

            knn_arm[enc] = {
                "unrestricted": big[:, :k].copy(),
                "same_image_excluded": _first_k(~s_img),
                "same_position_excluded": _first_k(~s_pos),
                "both_excluded": _first_k(~(s_img | s_pos)),
            }

        excl: dict[str, dict[tuple[str, str], float]] = {
            arm: {} for arm in arms
        }
        comp_img: list[float] = []
        comp_pos: list[float] = []
        comp_cnt: list[float] = []
        for enc_a, enc_b in pairs:
            for arm in arms:
                excl[arm][(enc_a, enc_b)] = float(
                    _overlap_rows(
                        knn_arm[enc_a][arm], knn_arm[enc_b][arm], k
                    ).mean()
                )
            ua = knn_arm[enc_a]["unrestricted"]
            ub = knn_arm[enc_b]["unrestricted"]
            s_cat = np.sort(np.concatenate([ua, ub], axis=1), axis=1)
            dup = (s_cat[:, 1:] == s_cat[:, :-1]) & (s_cat[:, 1:] >= 0)
            v_idx = np.clip(s_cat[:, 1:], 0, None)
            cnt = dup.sum(1)
            si = (dup & (img_id[v_idx] == img_id[:, None])).sum(1)
            sp = (dup & (pos_id[v_idx] == pos_id[:, None])).sum(1)
            nz = cnt > 0
            if nz.any():
                comp_img.append(float((si[nz] / cnt[nz]).mean()))
                comp_pos.append(float((sp[nz] / cnt[nz]).mean()))
                comp_cnt.append(float(cnt[nz].mean()))

        chance_same_image = float(
            ((per_img.astype(np.float64) - 1.0).clip(min=0.0) * per_img).sum()
            / (take * (take - 1))
        )
        chance_same_pos = float(
            ((per_pos.astype(np.float64) - 1.0).clip(min=0.0) * per_pos).sum()
            / (take * (take - 1))
        )
        excl_summary: dict[str, Any] = {}
        for arm in arms:
            vals = [excl[arm][p] for p in pairs]
            excl_summary[arm] = {
                "mean_120": float(np.mean(vals)),
                "per_pair": {f"{a}|{b}": excl[arm][(a, b)] for a, b in pairs},
            }
        u_mean = excl_summary["unrestricted"]["mean_120"]
        for arm in arms[1:]:
            excl_summary[arm]["fraction_of_agreement_kept"] = (
                excl_summary[arm]["mean_120"] / u_mean if u_mean else None
            )

        return {
            "label": "[exploratory]",
            "k": k,
            "n_positions": int(len(np.unique(pos_id))),
            "position_centred_measures": centred,
            "mutual_knn_exclusion": excl_summary,
            "composition_over_shared_neighbours": {
                "same_image_share_mean": (
                    float(np.mean(comp_img)) if comp_img else None
                ),
                "same_image_share_chance": chance_same_image,
                "same_grid_position_share_mean": (
                    float(np.mean(comp_pos)) if comp_pos else None
                ),
                "same_grid_position_share_chance": chance_same_pos,
                "mean_shared_neighbours_per_patch": (
                    float(np.mean(comp_cnt)) if comp_cnt else None
                ),
            },
        }

    def run_analysis(
        self,
        cohort: str,
        image_paths: list[str],
        dense_root: str | Path,
        out_path: str | Path,
        n_patches: int = 20000,
        k: int = 81,
        k_rule: bool = False,
        components: int = 150,
        boot_draws: int = 2000,
        seed: int = 0,
        position_arms: bool = False,
        positions_filter: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Execute the full patch-level agreement pipeline and save JSON."""
        t0 = time.time()
        universe = self.build_patch_universe(
            image_paths=image_paths,
            cohort=cohort,
            dense_root=dense_root,
            n_patches=n_patches,
            components=components,
            seed=seed,
            positions_filter=positions_filter,
        )
        sel = universe["sel"]
        pooled = universe["pooled"]
        feats150 = universe["feats150"]
        take = universe["take"]
        n_avail = universe["n_avail"]

        pairs = [
            (self.encoders[i], self.encoders[j])
            for i in range(len(self.encoders))
            for j in range(i + 1, len(self.encoders))
        ]
        k_rule_val = int(measure_neighbourhood(take, "mutual_knn")["k"])
        k_primary = k_rule_val if k_rule else int(k)
        k_guards = (
            [
                check_neighbourhood_rule(
                    take, "mutual_knn", k_primary, where=f"{cohort}.patches"
                ),
                check_neighbourhood_rule(
                    take, "cknna", k_primary, where=f"{cohort}.patches"
                ),
            ]
            if k_rule
            else []
        )
        chance_knn = k_primary / float(take)

        per_pair: dict[str, dict[tuple[str, str], float]] = {
            "debiased_cka": {},
            "procrustes": {},
            "mutual_knn": {},
            "cknna": {},
        }
        for enc_a, enc_b in pairs:
            xa, xb = feats150[enc_a], feats150[enc_b]
            per_pair["debiased_cka"][(enc_a, enc_b)] = float(
                debiased_cka_features(xa, xb)
            )
            per_pair["procrustes"][(enc_a, enc_b)] = float(
                procrustes_similarity(xa, xb)
            )
            la, lb = _l2_normalise(xa), _l2_normalise(xb)
            per_pair["mutual_knn"][(enc_a, enc_b)] = float(
                mutual_knn_score(la, lb, k=k_primary, normalize=False)
            )
            if k_primary < 2:
                per_pair["cknna"][(enc_a, enc_b)] = float("nan")
            else:
                idx_a, sim_a = top_k_indices(la, k_primary)
                idx_b, sim_b = top_k_indices(lb, k_primary)
                per_pair["cknna"][(enc_a, enc_b)] = float(
                    cknna_sparse(idx_a, sim_a, idx_b, sim_b)
                )

        def _boot_ci(vals: list[float]) -> list[float | None]:
            finite_v = [x for x in vals if np.isfinite(x)]
            if len(finite_v) < 2:
                return [None, None]
            idx = np.arange(len(self.encoders))
            rb = np.random.default_rng(seed + 1)
            means: list[float] = []
            pos = {name: i for i, name in enumerate(self.encoders)}
            for _ in range(boot_draws):
                samp = rb.choice(idx, size=len(self.encoders), replace=True)
                sset = set(samp.tolist())
                keepv = [
                    val
                    for (pa, pb), val in zip(pairs, vals)
                    if pos[pa] in sset and pos[pb] in sset and np.isfinite(val)
                ]
                if keepv:
                    means.append(float(np.mean(keepv)))
            if not means:
                return [None, None]
            return [
                float(np.percentile(means, 2.5)),
                float(np.percentile(means, 97.5)),
            ]

        measures: dict[str, Any] = {}
        for mname, dd in per_pair.items():
            vals = [dd[p] for p in pairs]
            finite = [v for v in vals if np.isfinite(v)]
            measures[mname] = {
                "mean_120": float(np.mean(finite)) if finite else None,
                "n_pairs_estimable": len(finite),
                "encoder_bootstrap_ci95": _boot_ci(vals),
                "chance": chance_knn if mname == "mutual_knn" else None,
                "per_pair": {f"{a}|{b}": dd[(a, b)] for a, b in pairs},
            }

        pos_arms_res = (
            self.compute_position_arms(
                sel, pooled, feats150, measures, k_primary, components
            )
            if position_arms
            else None
        )

        record: dict[str, Any] = {
            "analysis": "patch_level_agreement",
            "cohort": cohort,
            "grid": self.grid_size,
            "k": k_primary,
            "chance_mutual_knn": chance_knn,
            "k_is_rule": bool(k_rule),
            "k_rule_frac": K_RULE_FRAC,
            "k_rule_value": k_rule_val,
            "n_images": len(image_paths),
            "n_patches_requested": n_patches,
            "n_patches_used": take,
            "n_common_patches_available": n_avail,
            "encoder_order": list(self.encoders),
            "n_encoders": len(self.encoders),
            "components": components,
            "pooling": (
                "area-weighted native tokens onto whole-frame 7x7 in "
                f"original-image coords; cover-complete cells only (>={COVERAGE_TOLERANCE:.3f} area)"
            ),
            "analysis_space": (
                f"per-encoder standardise -> {components} components exact SVD (unwhitened)"
            ),
            "measures": measures,
            "coverage_summary": universe["coverage_summary"],
            "position_arms": pos_arms_res,
            "k_guard": k_guards,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "omp_num_threads": thread_pool_value(),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(record, indent=1))
        return record
