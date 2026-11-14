# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Subspace probing and evaluation against rank-matched orthonormal nulls."""

from __future__ import annotations

from typing import Callable
import numpy as np


def project_to_basis(features: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project feature matrix onto an orthonormal basis."""
    feats = np.asarray(features)
    b = np.asarray(basis)
    if b.shape[0] == feats.shape[1]:
        return feats @ b
    elif b.shape[1] == feats.shape[1]:
        return feats @ b.T
    else:
        raise ValueError(
            f"Basis shape {b.shape} cannot project shape {feats.shape}"
        )


def evaluate_subspace_probe(
    features: np.ndarray,
    basis: np.ndarray,
    labels: np.ndarray,
    patient: np.ndarray,
    oof_evaluator: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    balanced_acc_fn: Callable[[np.ndarray, np.ndarray], float],
    corrected_fn: Callable[[float, int], float],
    classes: int,
    target_name: str = "plane",
    n_null_draws: int = 10,
    seed: int = 0,
) -> dict:
    """Evaluate probe in subspace vs random orthonormal null of matched rank."""
    labels_arr = np.asarray(labels)
    proj_feats = project_to_basis(features, basis)
    pred = oof_evaluator(proj_feats, labels_arr, patient)
    sub_raw = balanced_acc_fn(labels_arr, pred)
    sub_top1 = float(np.mean(pred == labels_arr))
    sub_corr = float(corrected_fn(sub_raw, classes))

    rank = proj_feats.shape[1]
    width = features.shape[1]
    rng = np.random.default_rng(seed)
    null_raws = []

    for _ in range(n_null_draws):
        rand_mat = rng.standard_normal((width, rank))
        q_null, _ = np.linalg.qr(rand_mat)
        null_proj = features @ q_null
        p_null = oof_evaluator(null_proj, labels_arr, patient)
        null_raws.append(balanced_acc_fn(labels_arr, p_null))

    mean_null = float(np.mean(null_raws))
    return {
        "rank": rank,
        "target": target_name,
        "classes": classes,
        "subspace_balanced": sub_raw,
        "subspace_top_one": sub_top1,
        "subspace_corrected": sub_corr,
        "null_balanced_mean": mean_null,
        "null_balanced_sd": float(np.std(null_raws)),
        "margin_over_null": sub_raw - mean_null,
        "n_null_draws": n_null_draws,
    }
