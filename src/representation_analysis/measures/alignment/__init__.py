# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representational alignment, pairwise similarities, and topological divergences."""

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
from .distances import (
    CANONICAL_DISTANCES,
    CEILING_SPLITS,
    DISTANCE_KINDS,
    PIXEL_BASELINE,
    UNTRAINED_PREFIX,
    Categories,
    CategoryDistances,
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
from .topology import (
    build_auxiliary_matrix,
    pairwise_normalized_distances,
    rtd,
    rtd1,
    summarize_rtd_pairs,
)

debiased_cka_features = Similarity.debiased_cka_features
unbiased_hsic_linear = Similarity.unbiased_hsic_linear

__all__ = [
    "ALIGNMENT_MEASURES",
    "CANONICAL_DISTANCES",
    "CEILING_SPLITS",
    "Categories",
    "CategoryDistances",
    "DISTANCE_KINDS",
    "KernelAlignmentMixin",
    "NULL_DRAWS",
    "PIXEL_BASELINE",
    "RBF_SCALE",
    "Similarity",
    "UNTRAINED_PREFIX",
    "biased_cka",
    "build_auxiliary_matrix",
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
    "pairwise_normalized_distances",
    "procrustes_residuals",
    "procrustes_similarity",
    "rtd",
    "rtd1",
    "same_patient_barred_knn_score",
    "same_patient_excluding_knn_score",
    "summarize_rtd_pairs",
    "top_k_indices",
    "two_step_calibrate",
    "unbiased_hsic_linear",
]
