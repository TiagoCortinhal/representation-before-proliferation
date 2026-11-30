#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representational alignment and similarity measures."""

from .calibration import (
    biased_cka,
    centred_gram,
    cka_from_grams,
    cknna_score,
    cknna_sparse,
    deconfound_kernel,
    hsic_unbiased_fast,
    mutual_knn_sparse,
    procrustes_residuals,
    procrustes_similarity,
    top_k_indices,
    two_step_calibrate,
)
from .kernels import (
    ALIGNMENT_MEASURES,
    NULL_DRAWS,
    RBF_SCALE,
    KernelAlignmentMixin,
)
from .nearest_neighbours import (
    canonical_k,
    mutual_knn_score,
    same_patient_barred_knn_score,
    same_patient_excluding_knn_score,
)
from .suite import Similarity

debiased_cka_features = Similarity.debiased_cka_features
unbiased_hsic_linear = Similarity.unbiased_hsic_linear

__all__ = [
    "ALIGNMENT_MEASURES",
    "KernelAlignmentMixin",
    "NULL_DRAWS",
    "RBF_SCALE",
    "Similarity",
    "biased_cka",
    "canonical_k",
    "centred_gram",
    "cka_from_grams",
    "cknna_score",
    "cknna_sparse",
    "debiased_cka_features",
    "deconfound_kernel",
    "hsic_unbiased_fast",
    "mutual_knn_score",
    "mutual_knn_sparse",
    "procrustes_residuals",
    "procrustes_similarity",
    "same_patient_barred_knn_score",
    "same_patient_excluding_knn_score",
    "top_k_indices",
    "two_step_calibrate",
    "unbiased_hsic_linear",
]
