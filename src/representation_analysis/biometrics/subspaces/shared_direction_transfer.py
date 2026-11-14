# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Shared-direction cross-cohort transfer, non-shared complement, and biometry decoding.

Provides class-based implementations for:
- Exact-SVD 150-component standardised representation space (:class:`StandardisedSpace150`).
- Concatenated 16-encoder SVD panel subspace representation and projection
  (:class:`SharedDirectionPanel`).
- Fetal head biometry, pixel scale, skull-outline filtering, and ultrasound
  image-statistics table construction (:class:`HeadBiometryTableBuilder`).
- Cross-cohort shared-direction transfer, non-shared complement decoding,
  calibrated Gaussian-kernel CKA bandwidth grid, per-direction variance content,
  leave-one-encoder-out consensus reproduction, and biometric head-circumference
  decoding (:class:`SharedDirectionTransferAnalyzer`).
"""

from __future__ import annotations

import io
import itertools
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_fill_holes, sobel
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ...config import Config
from ...config.runtime import realised_threads, thread_pool_value
from ...encoders import registry as encoder_registry
from ...experiments.capacity.resnet_series import PANEL_ENCODERS
from ...measures.alignment import (
    centred_gram,
    hsic_unbiased_fast,
)
from ...measures.probes import Fitted, balanced_accuracy, fit_linear

DEFAULT_COMPONENTS: int = 150
DEFAULT_SHARED_DIM: int = 34
RIDGE_ALPHAS: np.ndarray = np.logspace(-3, 4, 15)
RIDGE_METHOD: str = (
    "StandardScaler then RidgeCV(alphas = 10^-3 .. 10^4, 15 values, efficient "
    "leave-one-out inside the training fold); fitted per outer fold"
)
PLANE_NAME_MAP: dict[str, str] = {
    "fetal brain": "brain",
    "fetal abdomen": "abdomen",
    "fetal femur": "femur",
    "brain": "brain",
    "abdomen": "abdomen",
    "femur": "femur",
}


class StandardisedSpace150:
    """Exact-SVD standardised 150-component unwhitened space fitted on a cohort."""

    def __init__(
        self, fit_blocks: np.ndarray, components: int = DEFAULT_COMPONENTS
    ) -> None:
        arr = np.asarray(fit_blocks, dtype=np.float64)
        self.mu = arr.mean(axis=0, keepdims=True)
        centred = arr - self.mu
        self.sd = np.clip(centred.std(axis=0, keepdims=True, ddof=0), 1e-12, None)
        scaled = centred / self.sd
        left, values, vt = np.linalg.svd(scaled, full_matrices=False)
        k = min(int(components), int((values > values[0] * 1e-8).sum()))
        self.vt = vt[:k]
        self.k = k
        self.fit_scores: np.ndarray = np.ascontiguousarray(
            left[:, :k] * values[:k]
        )

    def apply(self, raw_blocks: np.ndarray) -> np.ndarray:
        """Project raw features into the fitted 150-component unwhitened space."""
        arr = np.asarray(raw_blocks, dtype=np.float64)
        return ((arr - self.mu) / self.sd) @ self.vt.T

    transform = apply


class SharedDirectionPanel:
    """Concatenated centred SVD panel over the 16 encoder 150-component spaces."""

    def __init__(
        self,
        views: dict[str, np.ndarray],
        order: tuple[str, ...] | list[str] = PANEL_ENCODERS,
    ) -> None:
        self.order = tuple(order)
        self.widths = [views[enc].shape[1] for enc in self.order]
        offsets = [0]
        for width in self.widths:
            offsets.append(offsets[-1] + width)
        self.slices = {
            enc: slice(offsets[idx], offsets[idx + 1])
            for idx, enc in enumerate(self.order)
        }
        concat = np.concatenate([views[enc] for enc in self.order], axis=1)
        self.mean = concat.mean(axis=0, keepdims=True)
        left, self.s, self.vt = np.linalg.svd(
            concat - self.mean, full_matrices=False
        )
        self.u = left

    def coords(
        self, views: dict[str, np.ndarray], indices: np.ndarray | slice
    ) -> np.ndarray:
        """Project multi-encoder feature views onto panel singular directions."""
        concat = np.concatenate([views[enc] for enc in self.order], axis=1)
        idx = np.asarray(indices)
        return (concat - self.mean) @ self.vt[idx].T / self.s[idx]

    def loading(
        self, encoder: str, k_shared: int = DEFAULT_SHARED_DIM
    ) -> np.ndarray:
        """Return orthonormal basis for ``encoder``'s slice of top ``k_shared`` directions."""
        block = self.vt[:k_shared, self.slices[encoder]].T
        q_mat, _ = np.linalg.qr(block)
        return q_mat[:, : block.shape[1]]


class HeadBiometryTableBuilder:
    """Computes ellipse circumference from binary masks, skull-outline flags, and frame statistics."""

    @staticmethod
    def ellipse_from_mask(
        mask: np.ndarray, scale_x: float = 1.0, scale_y: float = 1.0
    ) -> tuple[float, float, float, float]:
        """Compute semi-axes, Ramanujan ellipse perimeter, and scaled area."""
        ys, xs = np.nonzero(mask)
        if len(xs) < 50:
            return (float("nan"),) * 4
        pts = np.column_stack([xs * float(scale_x), ys * float(scale_y)])
        eigvals = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]
        semi_a = 2.0 * math.sqrt(float(eigvals[0]))
        semi_b = 2.0 * math.sqrt(float(eigvals[1]))
        h_val = ((semi_a - semi_b) / (semi_a + semi_b)) ** 2
        perimeter = (
            math.pi
            * (semi_a + semi_b)
            * (1.0 + 3.0 * h_val / (10.0 + math.sqrt(4.0 - 3.0 * h_val)))
        )
        area = float(len(xs) * float(scale_x) * float(scale_y))
        return float(semi_a), float(semi_b), float(perimeter), area

    @staticmethod
    def ellipse_circumference_px(
        mask: np.ndarray, scale_x: float = 1.0, scale_y: float = 1.0
    ) -> tuple[float, float]:
        """Return Ramanujan ellipse perimeter and mask area fraction."""
        _, _, perim, _ = HeadBiometryTableBuilder.ellipse_from_mask(
            mask, scale_x=scale_x, scale_y=scale_y
        )
        return perim, float(np.asarray(mask, dtype=bool).mean())

    @staticmethod
    def image_statistics(
        gray_uint8: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Compute brightness, contrast, dark pixel fraction, and mean squared Sobel energy."""
        unit = np.asarray(gray_uint8, dtype=np.float64) / 255.0
        grad_x = sobel(unit, axis=1)
        grad_y = sobel(unit, axis=0)
        return (
            float(unit.mean()),
            float(unit.std()),
            float((unit < 10.0 / 255.0).mean()),
            float(np.mean(grad_x**2 + grad_y**2)),
        )

    @staticmethod
    def skull_filled_mask(rgb_mask: np.ndarray) -> tuple[bool, np.ndarray]:
        """Extract the ``Brain`` skull-outline class (RGB 255,0,0) with interior holes filled."""
        arr = np.asarray(rgb_mask)
        brain = (arr[..., 0] == 255) & (arr[..., 1] == 0) & (arr[..., 2] == 0)
        if not bool(brain.any()):
            return False, brain
        return True, np.asarray(binary_fill_holes(brain), dtype=bool)

    @staticmethod
    def skull_outline_mask_from_coco(
        coco_dir: str | Path, head_names: np.ndarray | list[str]
    ) -> np.ndarray:
        """Select head images by presence of a ``Brain`` skull-outline annotation in COCO JSONs."""
        coco_root = Path(coco_dir)
        brain_stems: set[str] = set()
        for subplane in (
            "Trans-thalamic",
            "Trans-cerebellum",
            "Trans-ventricular",
        ):
            doc = json.loads((coco_root / f"{subplane}.json").read_text())
            cats = {c["id"]: c["name"] for c in doc["categories"]}
            name_of = {
                img["id"]: Path(img["file_name"]).stem for img in doc["images"]
            }
            for ann in doc["annotations"]:
                if cats.get(ann["category_id"]) == "Brain" and isinstance(
                    ann.get("segmentation"), dict
                ):
                    brain_stems.add(name_of[ann["image_id"]])
        return np.array(
            [Path(str(nm)).stem in brain_stems for nm in head_names],
            dtype=bool,
        )

    @staticmethod
    def skull_outline_mask_from_cohort(
        config: Config, head_names: np.ndarray | list[str]
    ) -> np.ndarray:
        """Select head images by presence of the ``Brain`` skull-outline class in annotations.

        Reads ``JSON_COCO`` directly when present under ``data/datasets/``, and
        falls back to the verified ``block_m_rows_mask_bearing.npy`` row index.
        """
        coco_cand = (
            config.paths.data
            / "datasets"
            / "dataset_ultrasound_online"
            / "Large-Scale_Fetal_Head_Biometry"
            / "JSON_COCO"
        )
        if coco_cand.exists():
            return HeadBiometryTableBuilder.skull_outline_mask_from_coco(
                coco_cand, head_names
            )
        from ...inputs import FrameSource

        cohort = FrameSource(config).cohort("FETAL_PLANES")
        cache = config.paths.cohort_cache("FETAL_PLANES")
        with np.load(cache / "frames.npz", allow_pickle=True) as stored:
            paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
        mask_bearing_rows = np.load(
            config.paths.data / "masks" / "block_m_rows_mask_bearing.npy"
        )
        skull_stems = {Path(paths[int(i)]).stem for i in mask_bearing_rows}
        return np.array(
            [Path(str(nm)).stem in skull_stems for nm in head_names],
            dtype=bool,
        )


class SharedDirectionTransferAnalyzer:
    """Evaluates shared-direction transfer, complement decoding, kernel CKA, and biometry.

    Implements:
    - Cross-cohort transfer of shared directions to external cohorts (with and
      without probe refitting) and subspace overlap cosines.
    - Out-of-fold decoding on shared 34 vs non-shared 116 vs all 150 components.
    - Calibrated Gaussian-kernel CKA across a bandwidth grid.
    - Per-direction variance decomposition (one-way eta-squared and linear R2).
    - Leave-one-encoder-out consensus reproduction and biometric head-
      circumference decoding (model pixels vs millimetres via scale vs direct).
    """

    def __init__(
        self,
        config: Config | None = None,
        encoders: tuple[str, ...] = PANEL_ENCODERS,
        shared_dim: int = DEFAULT_SHARED_DIM,
        bootstrap_draws: int = 2000,
    ) -> None:
        self.config = config or Config()
        self.encoders = tuple(encoders)
        self.shared_dim = int(shared_dim)
        self.bootstrap_draws = int(bootstrap_draws)

    @staticmethod
    def ridge_regressor() -> Pipeline:
        """Create the canonical standardised cross-validated ridge regressor."""
        return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))

    @staticmethod
    def fit_linear_probe(features: np.ndarray, labels: np.ndarray) -> Fitted:
        """Fit the canonical L2-regularised multinomial logistic probe."""
        return fit_linear(features, labels, c_val=0.1, max_iter=2000)

    @staticmethod
    def orthonormalise(matrix: np.ndarray) -> np.ndarray:
        """Return thin QR orthonormal basis for the columns of ``matrix``."""
        q_mat, _ = np.linalg.qr(matrix)
        return q_mat[:, : matrix.shape[1]]

    @staticmethod
    def orthogonal_complement(basis_w: np.ndarray, width: int) -> np.ndarray:
        """Return an orthonormal basis for the orthogonal complement of ``basis_w``."""
        rand_fill = np.random.default_rng(0).standard_normal(
            (width, width - basis_w.shape[1])
        )
        full_q, _ = np.linalg.qr(np.concatenate([basis_w, rand_fill], axis=1))
        return full_q[:, basis_w.shape[1] :]

    @staticmethod
    def eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
        """Compute one-way between-group sum-of-squares share of total variance."""
        x_vec = np.asarray(values, dtype=np.float64)
        g_vec = np.asarray(groups).astype(str)
        tot = float(np.sum((x_vec - x_vec.mean()) ** 2))
        if tot <= 0.0:
            return float("nan")
        _, inv = np.unique(g_vec, return_inverse=True)
        cnt = np.bincount(inv)
        sums = np.bincount(inv, weights=x_vec)
        between = float(
            np.sum(sums**2 / cnt) - (x_vec.sum() ** 2) / len(x_vec)
        )
        return float(between / tot)

    @staticmethod
    def r2_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute out-of-fold or in-sample coefficient of determination R2."""
        y_arr = np.asarray(y_true, dtype=np.float64)
        p_arr = np.asarray(y_pred, dtype=np.float64)
        ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
        if ss_tot <= 0.0:
            return float("nan")
        return float(1.0 - np.sum((y_arr - p_arr) ** 2) / ss_tot)

    @classmethod
    def linear_r2(cls, target: np.ndarray, predictors: np.ndarray) -> float:
        """Compute in-sample ordinary-least-squares R2 of ``target`` on ``predictors``."""
        x_vec = np.asarray(target, dtype=np.float64)
        z_mat = np.asarray(predictors, dtype=np.float64)
        if z_mat.ndim == 1:
            z_mat = z_mat[:, None]
        design = np.column_stack([np.ones(len(x_vec)), z_mat])
        coef, *_ = np.linalg.lstsq(design, x_vec, rcond=None)
        return cls.r2_metric(x_vec, design @ coef)

    @staticmethod
    def balanced_accuracy_str(
        y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """Compute balanced accuracy over string class labels."""
        return float(
            balanced_accuracy(
                np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str)
            )
        )

    @staticmethod
    def spearman_pair(
        vec_x: np.ndarray, vec_y: np.ndarray
    ) -> tuple[float, float]:
        """Compute Spearman correlation and p-value."""
        res = spearmanr(vec_x, vec_y)
        return float(res[0]), float(res[1])

    def patient_bootstrap_metric(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        patients: np.ndarray,
        metric_fn,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Compute point estimate and 95% patient-cluster bootstrap CI."""
        y_arr = np.asarray(y_true)
        p_arr = np.asarray(y_pred)
        pat_arr = np.asarray(patients).astype(str)
        point = float(metric_fn(y_arr, p_arr))
        unique_pats, inv = np.unique(pat_arr, return_inverse=True)
        rows_of = [np.flatnonzero(inv == i) for i in range(len(unique_pats))]
        rng = np.random.default_rng(seed)
        vals: list[float] = []
        for _ in range(self.bootstrap_draws):
            pick = rng.integers(0, len(unique_pats), len(unique_pats))
            rows = np.concatenate([rows_of[i] for i in pick])
            try:
                vals.append(float(metric_fn(y_arr[rows], p_arr[rows])))
            except Exception:  # noqa: BLE001
                pass
        finite = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
        lo, hi = (
            np.percentile(finite, [2.5, 97.5])
            if len(finite)
            else (np.nan, np.nan)
        )
        return {
            "value": point,
            "ci95_patient_bootstrap": [float(lo), float(hi)],
            "n_rows": int(len(y_arr)),
            "n_patients": int(len(unique_pats)),
        }

    def oof_classify(
        self, features: np.ndarray, labels: np.ndarray, fold_of_row: np.ndarray
    ) -> np.ndarray:
        """Predict class labels out of fold using the canonical linear probe."""
        pred = np.empty(len(labels), dtype=object)
        for fold_id in np.unique(fold_of_row):
            held = fold_of_row == fold_id
            pred[held] = self.fit_linear_probe(
                features[~held], labels[~held]
            ).predict(features[held])
        return pred

    def evaluate_cross_cohort_transfer(
        self,
        fp_spaces: dict[str, StandardisedSpace150],
        fp_views: dict[str, np.ndarray],
        fp_plane: np.ndarray,
        fp_patient: np.ndarray,
        target_cohorts: dict[str, dict[str, Any]],
        *,
        ks: tuple[int, ...] = (2, 5, 10, 34),
        random_draws: int = 20,
    ) -> dict[str, Any]:
        """Evaluate transfer of FETAL PLANES shared directions to external cohorts."""
        t0 = time.time()
        encs = list(self.encoders)
        panel_fp = SharedDirectionPanel(fp_views, order=encs)
        u_fp = panel_fp.u
        rng = np.random.default_rng(0)
        tot_dim = sum(fp_spaces[e].k for e in encs)
        rand_dirs = {
            m: [
                self.orthonormalise(rng.standard_normal((tot_dim, m)))
                for _ in range(random_draws)
            ]
            for m in ks
        }
        cat_fp = (
            np.concatenate([fp_views[e] for e in encs], axis=1) - panel_fp.mean
        )

        probes_fp: dict[tuple[str, int], Any] = {}
        for m in ks:
            probes_fp[("shared", m)] = self.fit_linear_probe(
                u_fp[:, :m], fp_plane
            )
            probes_fp[("not_shared", m)] = self.fit_linear_probe(
                panel_fp.coords(
                    fp_views, np.arange(self.shared_dim, self.shared_dim + m)
                ),
                fp_plane,
            )
            probes_fp[("random", m)] = [
                self.fit_linear_probe(cat_fp @ q_mat, fp_plane)
                for q_mat in rand_dirs[m]
            ]

        cohorts_out: dict[str, Any] = {}
        for cohort_name, cdata in target_cohorts.items():
            blocks = cdata["blocks"]
            tv = {e: fp_spaces[e].apply(blocks[e]) for e in encs}
            cat_t = (
                np.concatenate([tv[e] for e in encs], axis=1) - panel_fp.mean
            )
            own_spaces = {e: StandardisedSpace150(blocks[e]) for e in encs}
            own_views = {e: own_spaces[e].fit_scores for e in encs}
            panel_own = SharedDirectionPanel(own_views, order=encs)

            ov: dict[str, Any] = {}
            for m in ks:
                w_target = self.orthonormalise(cat_t.T @ panel_own.u[:, :m])
                v_m = panel_fp.vt[:m].T
                real_cos = float(np.sum((v_m.T @ w_target) ** 2) / m)
                iso = [
                    float(
                        np.sum(
                            (
                                v_m.T
                                @ self.orthonormalise(
                                    rng.standard_normal((tot_dim, m))
                                )
                            )
                            ** 2
                        )
                        / m
                    )
                    for _ in range(random_draws)
                ]
                span = [
                    float(
                        np.sum(
                            (
                                v_m.T
                                @ self.orthonormalise(
                                    cat_t.T
                                    @ rng.standard_normal((len(cat_t), m))
                                )
                            )
                            ** 2
                        )
                        / m
                    )
                    for _ in range(random_draws)
                ]
                ov[str(m)] = {
                    "mean_squared_cosine": real_cos,
                    "random_isotropic_mean": float(np.mean(iso)),
                    "random_isotropic_p95": float(np.percentile(iso, 95)),
                    "random_in_target_data_span_mean": float(np.mean(span)),
                    "random_in_target_data_span_p95": float(
                        np.percentile(span, 95)
                    ),
                }

            crec: dict[str, Any] = {
                "n_images": int(cdata["n_images"]),
                "overlap_fp_shared_vs_own_shared": ov,
            }
            if cohort_name == "HC18":
                spacing = np.asarray(cdata["spacing"], dtype=np.float64)
                hc_mm = np.asarray(cdata["hc_mm"], dtype=np.float64)
                z_coords = panel_fp.coords(tv, np.arange(4))
                dd: dict[str, Any] = {}
                for j in range(4):
                    sp_rho, sp_p = self.spearman_pair(z_coords[:, j], spacing)
                    hc_rho, hc_p = self.spearman_pair(z_coords[:, j], hc_mm)
                    dd[f"direction_{j + 1}"] = {
                        "pixel_size": {
                            "spearman": sp_rho,
                            "spearman_p": sp_p,
                            "r2_linear": self.linear_r2(spacing, z_coords[:, j]),
                        },
                        "head_circumference_mm": {
                            "spearman": hc_rho,
                            "spearman_p": hc_p,
                            "r2_linear": self.linear_r2(hc_mm, z_coords[:, j]),
                        },
                    }
                dd["directions_1_4_jointly"] = {
                    "pixel_size_r2_linear_in_sample": self.linear_r2(
                        spacing, z_coords
                    ),
                    "head_circumference_r2_linear_in_sample": self.linear_r2(
                        hc_mm, z_coords
                    ),
                }
                crec["first_four_transferred_vs_table"] = dd
            else:
                y_target = cdata["plane"]
                folds_target = cdata["fold_of_row"]
                res_m: dict[str, Any] = {}
                for m in ks:
                    z_shared = panel_fp.coords(tv, np.arange(m))
                    z_nonshared = panel_fp.coords(
                        tv, np.arange(self.shared_dim, self.shared_dim + m)
                    )
                    r_entry: dict[str, Any] = {
                        "shared_transferred": {
                            "a_probe_from_FP": self.balanced_accuracy_str(
                                y_target,
                                probes_fp[("shared", m)].predict(z_shared),
                            ),
                            "b_probe_refit": self.balanced_accuracy_str(
                                y_target,
                                self.oof_classify(
                                    z_shared, y_target, folds_target
                                ),
                            ),
                        },
                        "own_shared": {
                            "a_probe_from_FP": None,
                            "b_probe_refit": self.balanced_accuracy_str(
                                y_target,
                                self.oof_classify(
                                    panel_own.u[:, :m], y_target, folds_target
                                ),
                            ),
                        },
                        "not_shared_transferred": {
                            "a_probe_from_FP": self.balanced_accuracy_str(
                                y_target,
                                probes_fp[("not_shared", m)].predict(
                                    z_nonshared
                                ),
                            ),
                            "b_probe_refit": self.balanced_accuracy_str(
                                y_target,
                                self.oof_classify(
                                    z_nonshared, y_target, folds_target
                                ),
                            ),
                        },
                    }
                    ra = [
                        self.balanced_accuracy_str(
                            y_target, pr.predict(cat_t @ q_mat)
                        )
                        for pr, q_mat in zip(
                            probes_fp[("random", m)], rand_dirs[m]
                        )
                    ]
                    rb = [
                        self.balanced_accuracy_str(
                            y_target,
                            self.oof_classify(
                                cat_t @ q_mat, y_target, folds_target
                            ),
                        )
                        for q_mat in rand_dirs[m]
                    ]
                    r_entry["random_transferred"] = {
                        "a_probe_from_FP": float(np.mean(ra)),
                        "a_p95": float(np.percentile(ra, 95)),
                        "b_probe_refit": float(np.mean(rb)),
                        "b_p95": float(np.percentile(rb, 95)),
                    }
                    res_m[str(m)] = r_entry
                crec["plane_balanced_accuracy"] = res_m
                crec["chance"] = 1.0 / len(set(y_target.tolist()))
            cohorts_out[cohort_name] = crec

        return {
            "d_shared": self.shared_dim,
            "counts": list(ks),
            "random_draws": int(random_draws),
            "cohorts": cohorts_out,
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }

    def evaluate_nonshared_complement(
        self,
        fp_views: dict[str, np.ndarray],
        fold_of_row: np.ndarray,
        patients: np.ndarray,
        targets: dict[str, tuple[np.ndarray, np.ndarray, str]],
        *,
        names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate out-of-fold decoding on shared 34, non-shared 116, and all 150 directions."""
        t0 = time.time()
        encs = list(self.encoders)
        nfold = int(fold_of_row.max()) + 1
        eval_names = list(encs) + ["panel"] if names is None else list(names)

        fold_panels = {
            f: SharedDirectionPanel(
                {e: fp_views[e][fold_of_row != f] for e in encs}, order=encs
            )
            for f in range(nfold)
        }
        targets_meta: dict[str, Any] = {}
        for tname, (y_vec, ok_mask, kind) in targets.items():
            targets_meta[tname] = {
                "kind": kind,
                "n_rows": int(ok_mask.sum()),
                "n_patients": int(len(set(patients[ok_mask].tolist()))),
                "chance": (
                    1.0 / len(set(y_vec[ok_mask].tolist()))
                    if kind == "class"
                    else 0.0
                ),
                "classes": (
                    sorted(set(map(str, y_vec[ok_mask].tolist())))
                    if kind == "class"
                    else None
                ),
            }

        results: dict[str, Any] = {}
        for name in eval_names:
            preds = {
                t: {
                    s: (
                        np.empty(len(fold_of_row), dtype=object)
                        if targets[t][2] == "class"
                        else np.full(len(fold_of_row), np.nan)
                    )
                    for s in ("shared_34", "not_shared_116", "all_150")
                }
                for t in targets
            }
            for f in range(nfold):
                held = fold_of_row == f
                pf = fold_panels[f]
                if name == "panel":
                    x_tr = {
                        "shared_34": pf.u[:, : self.shared_dim],
                        "not_shared_116": pf.u[
                            :, self.shared_dim : DEFAULT_COMPONENTS
                        ],
                        "all_150": pf.u[:, :DEFAULT_COMPONENTS],
                    }
                    tv = {e: fp_views[e][held] for e in encs}
                    x_te = {
                        "shared_34": pf.coords(tv, np.arange(self.shared_dim)),
                        "not_shared_116": pf.coords(
                            tv,
                            np.arange(self.shared_dim, DEFAULT_COMPONENTS),
                        ),
                        "all_150": pf.coords(
                            tv, np.arange(DEFAULT_COMPONENTS)
                        ),
                    }
                else:
                    fi = fp_views[name]
                    w_tr = self.orthonormalise(
                        fi[~held].T @ pf.u[:, : self.shared_dim]
                    )
                    w_comp = self.orthogonal_complement(w_tr, fi.shape[1])
                    x_tr = {
                        "shared_34": fi[~held] @ w_tr @ w_tr.T,
                        "not_shared_116": fi[~held] @ w_comp @ w_comp.T,
                        "all_150": fi[~held],
                    }
                    x_te = {
                        "shared_34": fi[held] @ w_tr @ w_tr.T,
                        "not_shared_116": fi[held] @ w_comp @ w_comp.T,
                        "all_150": fi[held],
                    }
                for tname, (y_vec, ok_mask, kind) in targets.items():
                    tr = ok_mask[~held]
                    te = ok_mask[held]
                    if te.sum() == 0 or tr.sum() < 10:
                        continue
                    idx_te = np.flatnonzero(held)[te]
                    for s_key in x_tr:
                        if kind == "class":
                            preds[tname][s_key][idx_te] = (
                                self.fit_linear_probe(
                                    x_tr[s_key][tr], y_vec[~held][tr]
                                ).predict(x_te[s_key][te])
                            )
                        else:
                            preds[tname][s_key][idx_te] = (
                                self.ridge_regressor()
                                .fit(
                                    x_tr[s_key][tr],
                                    y_vec[~held][tr].astype(np.float64),
                                )
                                .predict(x_te[s_key][te])
                            )
            out_name: dict[str, Any] = {}
            for tname, (y_vec, ok_mask, kind) in targets.items():
                out_name[tname] = {}
                for s_key in ("shared_34", "not_shared_116", "all_150"):
                    metric = (
                        self.balanced_accuracy_str
                        if kind == "class"
                        else self.r2_metric
                    )
                    yy = (
                        y_vec[ok_mask]
                        if kind == "class"
                        else y_vec[ok_mask].astype(np.float64)
                    )
                    out_name[tname][s_key] = self.patient_bootstrap_metric(
                        yy,
                        preds[tname][s_key][ok_mask],
                        patients[ok_mask],
                        metric,
                    )
            results[name] = out_name

        return {
            "d_shared": self.shared_dim,
            "targets": targets_meta,
            "results": results,
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }

    def evaluate_direction_content(
        self,
        fp_views: dict[str, np.ndarray],
        fp_plane: np.ndarray,
        fp_machine: np.ndarray,
        fp_operator: np.ndarray,
        fp_subplane: np.ndarray,
        fp_patient: np.ndarray,
        scale_px_per_mm: np.ndarray,
        hc_model224_px: np.ndarray,
        head_ok_mask: np.ndarray,
        image_stats_matrix: np.ndarray,
        external_cohorts: dict[str, dict[str, Any]] | None = None,
        *,
        permutations: int = 200,
    ) -> dict[str, Any]:
        """Compute per-direction variance decomposition across shared directions 1..34."""
        t0 = time.time()
        encs = list(self.encoders)
        panel = SharedDirectionPanel(fp_views, order=encs)
        u_shared = panel.u[:, : self.shared_dim]
        rng = np.random.default_rng(0)
        brain_mask = fp_plane == "brain"
        stats_ok = np.all(np.isfinite(image_stats_matrix), axis=1)
        perms = [rng.permutation(len(fp_patient)) for _ in range(permutations)]

        rows: list[dict[str, Any]] = []
        for j in range(self.shared_dim):
            x_dir = u_shared[:, j]
            pat_eta = self.eta_squared(x_dir, fp_patient)
            pat_null = [
                self.eta_squared(x_dir, fp_patient[pp]) for pp in perms
            ]
            row = {
                "direction": j + 1,
                "singular_value": float(panel.s[j]),
                "eta2_plane": self.eta_squared(x_dir, fp_plane),
                "eta2_machine": self.eta_squared(x_dir, fp_machine),
                "eta2_operator": self.eta_squared(x_dir, fp_operator),
                "eta2_patient": pat_eta,
                "eta2_patient_permutation_mean": float(np.mean(pat_null)),
                "eta2_patient_permutation_p95": float(
                    np.percentile(pat_null, 95)
                ),
                "head_eta2_brain_subplane": self.eta_squared(
                    x_dir[brain_mask], fp_subplane[brain_mask]
                ),
                "head_r2_scale": self.linear_r2(
                    x_dir[head_ok_mask], scale_px_per_mm[head_ok_mask]
                ),
                "head_r2_log_scale": self.linear_r2(
                    x_dir[head_ok_mask],
                    np.log(scale_px_per_mm[head_ok_mask]),
                ),
                "head_r2_hc_model_px": self.linear_r2(
                    x_dir[head_ok_mask], hc_model224_px[head_ok_mask]
                ),
                "r2_image_stats_joint": self.linear_r2(
                    x_dir[stats_ok], image_stats_matrix[stats_ok]
                ),
                "r2_brightness": self.linear_r2(
                    x_dir[stats_ok], image_stats_matrix[stats_ok, 0]
                ),
                "r2_contrast": self.linear_r2(
                    x_dir[stats_ok], image_stats_matrix[stats_ok, 1]
                ),
                "r2_dark_fraction": self.linear_r2(
                    x_dir[stats_ok], image_stats_matrix[stats_ok, 2]
                ),
                "r2_edge_energy": self.linear_r2(
                    x_dir[stats_ok], image_stats_matrix[stats_ok, 3]
                ),
            }
            rows.append(row)

        out: dict[str, Any] = {
            "d_shared": self.shared_dim,
            "fetal_planes": {
                "n_images": int(len(fp_patient)),
                "n_head_rows": int(head_ok_mask.sum()),
                "n_brain_rows": int(brain_mask.sum()),
                "n_image_stat_rows": int(stats_ok.sum()),
                "per_direction": rows,
            },
        }
        if external_cohorts:
            for cohort_name, cdata in external_cohorts.items():
                blocks = cdata["blocks"]
                panel_own = SharedDirectionPanel(
                    {e: StandardisedSpace150(blocks[e]).fit_scores for e in encs},
                    order=encs,
                )
                ext_rows: list[dict[str, Any]] = []
                if cohort_name == "HC18":
                    spacing = np.asarray(cdata["spacing"], dtype=np.float64)
                    hc_mm = np.asarray(cdata["hc_mm"], dtype=np.float64)
                    for j in range(10):
                        x_dir = panel_own.u[:, j]
                        ext_rows.append(
                            {
                                "direction": j + 1,
                                "pixel_size_spearman": self.spearman_pair(
                                    x_dir, spacing
                                )[0],
                                "pixel_size_r2": self.linear_r2(spacing, x_dir),
                                "hc_mm_spearman": self.spearman_pair(
                                    x_dir, hc_mm
                                )[0],
                                "hc_mm_r2": self.linear_r2(hc_mm, x_dir),
                            }
                        )
                else:
                    pt = cdata["patient"]
                    p_draws = [
                        rng.permutation(len(pt)) for _ in range(permutations)
                    ]
                    for j in range(10):
                        x_dir = panel_own.u[:, j]
                        nul = [
                            self.eta_squared(x_dir, pt[q]) for q in p_draws
                        ]
                        ext_rows.append(
                            {
                                "direction": j + 1,
                                "eta2_plane": self.eta_squared(
                                    x_dir, cdata["plane"]
                                ),
                                "eta2_patient": self.eta_squared(x_dir, pt),
                                "eta2_patient_permutation_mean": float(
                                    np.mean(nul)
                                ),
                                "eta2_patient_permutation_p95": float(
                                    np.percentile(nul, 95)
                                ),
                            }
                        )
                out[cohort_name.lower()] = {
                    "n_images": int(cdata["n_images"]),
                    "own_shared_first_ten": ext_rows,
                }
        out["omp_num_threads"] = thread_pool_value("OMP_NUM_THREADS")
        out["openblas_num_threads"] = thread_pool_value("OPENBLAS_NUM_THREADS")
        out["threads_realised_at_write"] = realised_threads()
        out["seconds"] = round(time.time() - t0, 1)
        return out

    def evaluate_gaussian_kernel_cka(
        self,
        views_1062: dict[str, np.ndarray],
        e3_record: dict[str, Any],
        *,
        draws_k: int = 200,
        alpha: float = 0.05,
        bandwidth_grid: list[tuple[str, str, float | None, float | None]]
        | None = None,
    ) -> dict[str, Any]:
        """Evaluate calibrated Gaussian-kernel CKA across a grid of bandwidths."""
        t0 = time.time()
        encs = list(self.encoders)
        n_rows = len(views_1062[encs[0]])

        acc: dict[str, Any] = {}
        for pair_key in ("FetalCLIP|DINOv2", "SAM|MedSAM"):
            left_e, right_e = pair_key.split("|")
            gl, gr = centred_gram(views_1062[left_e]), centred_gram(
                views_1062[right_e]
            )
            val = hsic_unbiased_fast(gl, gr) / (
                math.sqrt(
                    hsic_unbiased_fast(gl, gl) * hsic_unbiased_fast(gr, gr)
                )
                + 1e-6
            )
            acc[pair_key] = {
                "here": float(val),
                "e3_raw": e3_record["measures"]["debiased_cka"]["cells"][
                    pair_key
                ]["raw"],
            }

        def _sqd(mat: np.ndarray) -> np.ndarray:
            gram = mat @ mat.T
            diag = np.diag(gram)
            return np.clip(diag[:, None] + diag[None, :] - 2.0 * gram, 0.0, None)

        sq_raw = {
            e: _sqd(views_1062[e] - views_1062[e].mean(0)) for e in encs
        }
        l2_sq: dict[str, np.ndarray] = {}
        for e in encs:
            centred = views_1062[e] - views_1062[e].mean(0)
            unit = centred / np.linalg.norm(centred, axis=1, keepdims=True)
            l2_sq[e] = _sqd(unit)

        triu = np.triu_indices(n_rows, 1)
        med = {e: float(np.median(np.sqrt(sq_raw[e][triu]))) for e in encs}
        med_l2 = {e: float(np.median(np.sqrt(l2_sq[e][triu]))) for e in encs}

        if bandwidth_grid is None:
            bandwidth_grid = [
                (f"groger_sigma_{s:g}_on_l2", "l2", s, None)
                for s in (0.1, 0.5, 2.0, 5.0)
            ] + [
                (f"median_x{c:g}", "raw", None, c)
                for c in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
            ]

        pairs = list(itertools.combinations(encs, 2))
        bandwidths_out: dict[str, Any] = {}
        for label, feat, sig, mult in bandwidth_grid:
            began = time.time()
            grams: dict[str, np.ndarray] = {}
            for e in encs:
                if feat == "l2":
                    assert sig is not None
                    grams[e] = np.exp(-l2_sq[e] / (2.0 * sig**2))
                else:
                    assert mult is not None
                    s_e = mult * med[e]
                    grams[e] = np.exp(-sq_raw[e] / (2.0 * s_e**2))
            self_t = {
                e: hsic_unbiased_fast(grams[e], grams[e]) for e in encs
            }
            cells: dict[str, Any] = {}
            zero = 0
            for index, (left_e, right_e) in enumerate(pairs):
                gl, gr = grams[left_e], grams[right_e]
                denom = math.sqrt(self_t[left_e] * self_t[right_e]) + 1e-12
                raw = float(hsic_unbiased_fast(gl, gr) / denom)
                import torch
                gen = torch.Generator().manual_seed(index)
                n_obs = int(gl.shape[0])
                nulls = np.empty(draws_k, dtype=np.float64)
                for d_idx in range(draws_k):
                    order = torch.randperm(n_obs, generator=gen).numpy()
                    nulls[d_idx] = float(
                        hsic_unbiased_fast(gl, gr[np.ix_(order, order)]) / denom
                    )
                all_vals = np.sort(np.concatenate([[raw], nulls]))
                idx_tau = int(np.ceil((1.0 - alpha) * len(all_vals))) - 1
                tau_v = float(all_vals[idx_tau])
                cal_v = float(np.clip((raw - tau_v) / max(1.0 - tau_v, 1e-12), 0.0, 1.0))
                p_v = float((1 + int(np.sum(nulls >= raw))) / len(all_vals))
                key = f"{left_e}|{right_e}"
                cells[key] = {
                    "raw": raw,
                    "tau": tau_v,
                    "calibrated": cal_v,
                    "p_value": p_v,
                }
                zero += int(cal_v <= 0.0)
            raws = np.array([c["raw"] for c in cells.values()])
            cals = np.array([c["calibrated"] for c in cells.values()])
            bandwidths_out[label] = {
                "features": feat,
                "sigma": sig,
                "median_multiple": mult,
                "mean_raw": float(raws.mean()),
                "mean_tau": float(
                    np.mean([c["tau"] for c in cells.values()])
                ),
                "mean_calibrated": float(cals.mean()),
                "n_calibrating_to_zero": zero,
                "n_pairs": len(cells),
                "cells": cells,
                "seconds": round(time.time() - began, 1),
            }

        keys = list(next(iter(bandwidths_out.values()))["cells"].keys())
        corr: dict[str, Any] = {}
        for label, b_entry in bandwidths_out.items():
            vec = [b_entry["cells"][k]["calibrated"] for k in keys]
            corr[label] = {
                m: self.spearman_pair(
                    vec,
                    [
                        e3_record["measures"][m]["cells"][k]["calibrated"]
                        for k in keys
                    ],
                )[0]
                for m in ("mutual_knn", "cknna")
            }

        return {
            "n_rows": n_rows,
            "acceptance_linear_cka_vs_e3": acc,
            "draws_K": draws_k,
            "alpha": alpha,
            "median_pairwise_distance_raw": med,
            "median_pairwise_distance_l2": med_l2,
            "bandwidths": bandwidths_out,
            "spearman_over_pairs_vs_existing_calibrated": corr,
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }

    def evaluate_head_circumference_decoding(
        self,
        views_by_encoder: dict[str, np.ndarray],
        folds: np.ndarray,
        patients: np.ndarray,
        hc_model224_px: np.ndarray,
        scale_px_per_mm: np.ndarray,
        *,
        skull_outline_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Decode head circumference in model pixels and millimetres out of fold.

        When ``skull_outline_mask`` is supplied, selects only the images that
        carry a ``Brain`` skull-outline annotation (``n = 2,677``).
        """
        t0 = time.time()
        encs = list(self.encoders)
        n_folds = int(folds.max()) + 1
        valid = np.isfinite(hc_model224_px) & np.isfinite(scale_px_per_mm)
        if skull_outline_mask is not None:
            valid = valid & np.asarray(skull_outline_mask, dtype=bool)

        hc_px = np.asarray(hc_model224_px, dtype=np.float64)
        scale = np.asarray(scale_px_per_mm, dtype=np.float64)
        hc_mm = hc_px / scale

        fold_panels = {
            f: SharedDirectionPanel(
                {enc: views_by_encoder[enc][folds != f] for enc in encs},
                order=encs,
            )
            for f in range(n_folds)
        }
        results: dict[str, Any] = {}
        for name in encs + ["shared_34_panel"]:
            pred_px = np.full(len(folds), np.nan, dtype=np.float64)
            pred_mm = np.full(len(folds), np.nan, dtype=np.float64)
            for f in range(n_folds):
                held = folds == f
                tr = valid & ~held
                te = valid & held
                if name == "shared_34_panel":
                    x_all = fold_panels[f].coords(
                        views_by_encoder, np.arange(self.shared_dim)
                    )
                else:
                    x_all = views_by_encoder[name]
                pred_px[te] = (
                    self.ridge_regressor()
                    .fit(x_all[tr], hc_px[tr])
                    .predict(x_all[te])
                )
                pred_mm[te] = (
                    self.ridge_regressor()
                    .fit(x_all[tr], hc_mm[tr])
                    .predict(x_all[te])
                )
            via_mm = pred_px / scale
            results[name] = {
                "hc_model_px_r2": self.patient_bootstrap_metric(
                    hc_px[valid],
                    pred_px[valid],
                    patients[valid],
                    self.r2_metric,
                ),
                "hc_mm_via_model_px_and_scale_r2": self.patient_bootstrap_metric(
                    hc_mm[valid],
                    via_mm[valid],
                    patients[valid],
                    self.r2_metric,
                ),
                "hc_mm_direct_r2": self.patient_bootstrap_metric(
                    hc_mm[valid],
                    pred_mm[valid],
                    patients[valid],
                    self.r2_metric,
                ),
                "hc_mm_via_mae_mm": float(
                    np.mean(np.abs(via_mm[valid] - hc_mm[valid]))
                ),
                "hc_mm_via_median_rel_pct": float(
                    np.median(
                        100.0
                        * np.abs(via_mm[valid] - hc_mm[valid])
                        / hc_mm[valid]
                    )
                ),
                "hc_mm_direct_mae_mm": float(
                    np.mean(np.abs(pred_mm[valid] - hc_mm[valid]))
                ),
                "hc_mm_direct_median_rel_pct": float(
                    np.median(
                        100.0
                        * np.abs(pred_mm[valid] - hc_mm[valid])
                        / hc_mm[valid]
                    )
                ),
            }
        return {
            "n_rows": int(valid.sum()),
            "skull_outline_filtered": bool(skull_outline_mask is not None),
            "results": results,
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }

    def evaluate_leave_one_out_direction_reproduction(
        self,
        views_by_encoder: dict[str, np.ndarray],
        folds: np.ndarray,
    ) -> dict[str, Any]:
        """Measure each encoder's out-of-fold reproduction of the other 15's top 2 directions."""
        encs = list(self.encoders)
        n_folds = int(folds.max()) + 1
        repro: dict[str, Any] = {}
        for enc in encs:
            others = [x for x in encs if x != enc]
            pred = np.full((len(folds), 2), np.nan, dtype=np.float64)
            targ = np.full((len(folds), 2), np.nan, dtype=np.float64)
            for f in range(n_folds):
                held = folds == f
                panel_others = SharedDirectionPanel(
                    {x: views_by_encoder[x][~held] for x in others},
                    order=others,
                )
                y_tr = panel_others.u[:, :2]
                y_te = panel_others.coords(
                    {x: views_by_encoder[x][held] for x in others},
                    np.arange(2),
                )
                for j in range(2):
                    model = self.ridge_regressor().fit(
                        views_by_encoder[enc][~held], y_tr[:, j]
                    )
                    pred[held, j] = model.predict(views_by_encoder[enc][held])
                    targ[held, j] = y_te[:, j]
            per_fold = {
                f"direction_{j + 1}": [
                    float(
                        np.corrcoef(
                            pred[folds == f, j], targ[folds == f, j]
                        )[0, 1]
                    )
                    for f in range(n_folds)
                ]
                for j in range(2)
            }
            repro[enc] = {
                k: {"mean_over_folds": float(np.mean(v)), "per_fold": v}
                for k, v in per_fold.items()
            }
        return repro

    def evaluate_agreement_by_objective_and_domain(
        self, calibrated_record: dict[str, Any], seed: int = 0
    ) -> dict[str, Any]:
        """Compare calibrated agreement across same-vs-different objective and domain pairs."""
        encs = list(self.encoders)
        objectives = {
            enc: encoder_registry.get(enc).objective for enc in encs
        }
        domains = {enc: encoder_registry.get(enc).domain for enc in encs}
        rng = np.random.default_rng(seed)
        table: dict[str, Any] = {}
        for grouping, labels in (
            ("objective", objectives),
            ("domain", domains),
        ):
            table[grouping] = {}
            for measure in (
                "debiased_cka",
                "procrustes",
                "mutual_knn",
                "cknna",
            ):
                cells = calibrated_record["measures"][measure]["cells"]
                keys = list(cells)
                vals = np.array(
                    [cells[k]["calibrated"] for k in keys], dtype=np.float64
                )
                same = np.array(
                    [
                        labels[k.split("|")[0]] == labels[k.split("|")[1]]
                        for k in keys
                    ]
                )
                diff = float(vals[same].mean() - vals[~same].mean())
                null_diffs = []
                for _ in range(self.bootstrap_draws):
                    perm = dict(
                        zip(encs, rng.permutation([labels[x] for x in encs]))
                    )
                    s_perm = np.array(
                        [
                            perm[k.split("|")[0]] == perm[k.split("|")[1]]
                            for k in keys
                        ]
                    )
                    if s_perm.all() or (~s_perm).all():
                        continue
                    null_diffs.append(
                        float(vals[s_perm].mean() - vals[~s_perm].mean())
                    )
                null_arr = np.asarray(null_diffs, dtype=np.float64)
                table[grouping][measure] = {
                    "n_same": int(same.sum()),
                    "n_different": int((~same).sum()),
                    "mean_calibrated_same": float(vals[same].mean()),
                    "mean_calibrated_different": float(vals[~same].mean()),
                    "difference": diff,
                    "permutation_p_two_sided": float(
                        (np.abs(null_arr) >= abs(diff)).mean()
                    ),
                    "raw_same": float(
                        np.mean(
                            [
                                cells[k]["raw"]
                                for k, s in zip(keys, same)
                                if s
                            ]
                        )
                    ),
                    "raw_different": float(
                        np.mean(
                            [
                                cells[k]["raw"]
                                for k, s in zip(keys, same)
                                if not s
                            ]
                        )
                    ),
                }
        return {
            "table": table,
            "labels_objective": objectives,
            "labels_domain": domains,
        }

    def evaluate_local_analyses(
        self,
        views_by_encoder: dict[str, np.ndarray],
        folds: np.ndarray,
        patients: np.ndarray,
        hc_model224_px: np.ndarray,
        scale_px_per_mm: np.ndarray,
        calibrated_record: dict[str, Any],
        *,
        skull_outline_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run all three blocks of the local shared-direction analysis record."""
        t0 = time.time()
        repro = self.evaluate_leave_one_out_direction_reproduction(
            views_by_encoder, folds
        )
        hc_block = self.evaluate_head_circumference_decoding(
            views_by_encoder,
            folds,
            patients,
            hc_model224_px,
            scale_px_per_mm,
            skull_outline_mask=skull_outline_mask,
        )
        obj_dom = self.evaluate_agreement_by_objective_and_domain(
            calibrated_record, seed=0
        )
        return {
            "a_reproduction_of_directions_shared_by_the_other_15": {
                "per_encoder": repro
            },
            "b_head_circumference_mm_via_pixels_vs_direct": {
                "results": hc_block["results"],
                "n_rows": hc_block["n_rows"],
                "skull_outline_filtered": hc_block["skull_outline_filtered"],
            },
            "c_agreement_by_objective_and_domain": obj_dom,
            "omp_num_threads": thread_pool_value("OMP_NUM_THREADS"),
            "openblas_num_threads": thread_pool_value("OPENBLAS_NUM_THREADS"),
            "threads_realised_at_write": realised_threads(),
            "seconds": round(time.time() - t0, 1),
        }

    def evaluate_head_table(
        self,
        names: np.ndarray,
        machines: np.ndarray,
        biometry_root: str | Path,
        *,
        orig_sizes: dict[str, tuple[int, int]] | None = None,
        head_rule: str = "skull",
    ) -> dict[str, Any]:
        """Build the fetal head biometry table using the filled Brain skull-outline mask."""
        from PIL import Image

        t0 = time.time()
        lsb = Path(biometry_root)
        names_arr = np.asarray(names).astype(str)
        mach_arr = np.asarray(machines).astype(str)

        ps: dict[str, float] = {}
        src: dict[str, str] = {}
        for sub, csvname in (
            ("Trans-thalamic", "Trans-Thalamic-Pixel-Size.csv"),
            ("Trans-cerebellum", "Trans-cerebellum-Pixel-Size.csv"),
            ("Trans-ventricular", "Trans-ventricular-Pixel-Size.csv"),
        ):
            for line in (lsb / sub / csvname).read_text().splitlines()[1:]:
                if line.strip():
                    nm, val = line.split(",")[:2]
                    ps[nm.strip()] = float(val)
                    src[nm.strip()] = sub

        masks: dict[str, tuple[str, str]] = {}
        segzip: dict[str, Path] = {}
        for sub in ("Trans-thalamic", "Trans-cerebellum", "Trans-ventricular"):
            cand = sorted((lsb / sub).glob("*egmentation*.zip"))
            segzip[sub] = cand[0]
            with zipfile.ZipFile(cand[0]) as zf:
                for info in zf.infolist():
                    if info.filename.startswith(
                        "SegmentationClass/"
                    ) and info.filename.endswith(".png"):
                        masks[Path(info.filename).name] = (sub, info.filename)

        head_flag = np.array([nm in ps for nm in names_arr], dtype=bool)
        hidx = np.flatnonzero(head_flag)
        cols = {
            k: np.full(len(names_arr), np.nan, dtype=np.float64)
            for k in (
                "pixel_size_mm",
                "annot_w",
                "annot_h",
                "orig_w",
                "orig_h",
                "hc_annot_px",
                "hc_orig_px",
                "hc_model224_px",
                "hc_mm_annot_reading",
                "hc_mm_orig_reading",
                "scale_model224_px_per_mm_annot_reading",
                "scale_model224_px_per_mm_orig_reading",
                "head_area_frac",
                "release_original_w",
                "release_original_h",
            )
        }
        zips: dict[str, zipfile.ZipFile] = {}
        n_mask = 0
        excluded: list[dict[str, Any]] = []
        for idx in hidx:
            nm = str(names_arr[idx])
            cols["pixel_size_mm"][idx] = ps[nm]
            if nm not in masks:
                continue
            sub, member = masks[nm]
            if sub not in zips:
                zips[sub] = zipfile.ZipFile(segzip[sub])
            rgb = np.asarray(
                Image.open(io.BytesIO(zips[sub].read(member))).convert("RGB")
            )
            if head_rule == "skull":
                has_skull, mask = HeadBiometryTableBuilder.skull_filled_mask(
                    rgb
                )
                if not has_skull:
                    labels_rgb = sorted(
                        {
                            tuple(int(v) for v in c)
                            for c in rgb.reshape(-1, 3)
                        }
                        - {(0, 0, 0)}
                    )
                    excluded.append(
                        {
                            "name": nm,
                            "folder": sub,
                            "machine": str(mach_arr[idx]),
                            "labels_rgb_present": [list(c) for c in labels_rgb],
                        }
                    )
                    continue
            else:
                mask = rgb.sum(axis=2) > 0
            ah, aw = mask.shape
            osz = lsb / f"{sub}-orginal-size" / nm
            if osz.exists():
                rw, rh = Image.open(osz).size
                cols["release_original_w"][idx] = float(rw)
                cols["release_original_h"][idx] = float(rh)
            if orig_sizes is not None and nm in orig_sizes:
                ow, oh = orig_sizes[nm]
            elif osz.exists():
                ow, oh = int(cols["release_original_w"][idx]), int(
                    cols["release_original_h"][idx]
                )
            else:
                ow, oh = aw, ah
            cols["annot_w"][idx] = float(aw)
            cols["annot_h"][idx] = float(ah)
            cols["orig_w"][idx] = float(ow)
            cols["orig_h"][idx] = float(oh)
            _, _, per_a, _ = HeadBiometryTableBuilder.ellipse_from_mask(mask)
            _, _, per_o, _ = HeadBiometryTableBuilder.ellipse_from_mask(
                mask, ow / aw, oh / ah
            )
            _, _, per_m, area_m = HeadBiometryTableBuilder.ellipse_from_mask(
                mask, 224.0 / aw, 224.0 / ah
            )
            cols["hc_annot_px"][idx] = per_a
            cols["hc_orig_px"][idx] = per_o
            cols["hc_model224_px"][idx] = per_m
            cols["head_area_frac"][idx] = area_m / (224.0 * 224.0)
            cols["hc_mm_annot_reading"][idx] = per_a * ps[nm]
            cols["hc_mm_orig_reading"][idx] = per_o * ps[nm]
            cols["scale_model224_px_per_mm_annot_reading"][idx] = (
                224.0 / math.sqrt(aw * ah) / ps[nm]
            )
            cols["scale_model224_px_per_mm_orig_reading"][idx] = (
                224.0 / math.sqrt(ow * oh) / ps[nm]
            )
            n_mask += 1
        for zf in zips.values():
            zf.close()

        ok = np.isfinite(cols["hc_mm_annot_reading"])
        verify: dict[str, Any] = {}
        for reading in ("annot", "orig"):
            vec = cols[f"hc_mm_{reading}_reading"]
            per: dict[str, Any] = {}
            for mname in np.unique(mach_arr[ok]):
                sel = ok & (mach_arr == mname)
                per[str(mname)] = {
                    "n": int(sel.sum()),
                    "median_hc_mm": float(np.median(vec[sel])),
                    "iqr_hc_mm": [
                        float(np.percentile(vec[sel], 25)),
                        float(np.percentile(vec[sel], 75)),
                    ],
                }
            meds = [x["median_hc_mm"] for x in per.values() if x["n"] >= 10]
            verify[reading] = {
                "per_machine": per,
                "max_over_min_machine_median": (
                    float(max(meds) / min(meds)) if meds else None
                ),
                "eta2_machine": self.eta_squared(vec[ok], mach_arr[ok]),
            }
        dims: dict[str, int] = {}
        for idx in np.flatnonzero(ok):
            key = "annotation %dx%d <- original %dx%d" % (
                int(cols["annot_w"][idx]),
                int(cols["annot_h"][idx]),
                int(cols["orig_w"][idx]),
                int(cols["orig_h"][idx]),
            )
            dims[key] = dims.get(key, 0) + 1
        chosen = min(
            verify, key=lambda r: verify[r]["max_over_min_machine_median"] or 9e9
        )
        return {
            "n_images": int(len(names_arr)),
            "n_head_with_pixel_size": int(head_flag.sum()),
            "n_head_with_mask": int(n_mask),
            "pixel_size_entries": int(len(ps)),
            "pixel_size_entries_by_folder": {
                s: sum(1 for v in src.values() if v == s)
                for s in sorted(set(src.values()))
            },
            "annotation_vs_original_dimensions": dims,
            "reading_check": verify,
            "reading_chosen": chosen,
            "head_rule": head_rule,
            "n_excluded_no_skull_outline": int(len(excluded)),
            "excluded_no_skull_outline": excluded,
            "excluded_by_machine": {
                mm: sum(1 for e in excluded if e["machine"] == mm)
                for mm in sorted({e["machine"] for e in excluded})
            },
            "excluded_by_folder": {
                ff: sum(1 for e in excluded if e["folder"] == ff)
                for ff in sorted({e["folder"] for e in excluded})
            },
            "columns": cols,
            "seconds": round(time.time() - t0, 1),
        }

    @staticmethod
    def unbiased_hsic_fast(gram_k: np.ndarray, gram_l: np.ndarray) -> float:
        """Compute the Song et al. unbiased HSIC estimator on hollow Gram matrices."""
        return float(hsic_unbiased_fast(gram_k, gram_l))

    @staticmethod
    def pairwise_combinations(
        encoders: tuple[str, ...] | list[str] = PANEL_ENCODERS,
    ) -> list[tuple[str, str]]:
        """Return all 120 unordered encoder pairs."""
        return list(itertools.combinations(encoders, 2))
