# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Measures computed from representations: spaces, alignment, probes, and resampling.

The measures package is organized into 5 domain subpackages:

    spaces/      Coordinate spaces (PCA/SVD reduction) and persistent caching
    alignment/   Pairwise similarity, CKA, Gröger calibration, k-NN, and RTD
    consensus/   Multi-view GCCA consensus subspaces and leave-one-out variance
    probes/      Supervised clinical probing (plane, biometrics, erasure, shift)
    resampling/  Patient-grouped bootstrap, jackknife, and confidence intervals
"""

from . import alignment, consensus, probes, resampling, spaces
from .alignment import (
    ALIGNMENT_MEASURES,
    CANONICAL_DISTANCES,
    CEILING_SPLITS,
    DISTANCE_KINDS,
    NULL_DRAWS,
    PIXEL_BASELINE,
    RBF_SCALE,
    UNTRAINED_PREFIX,
    Categories,
    CategoryDistances,
    Similarity,
    biased_cka,
    build_auxiliary_matrix,
    canonical_k,
    centred_gram,
    cka_from_grams,
    cknna_sparse,
    debiased_cka_features,
    deconfound_kernel,
    hsic_unbiased_fast,
    mutual_knn_score,
    mutual_knn_sparse,
    pairwise_normalized_distances,
    procrustes_residuals,
    procrustes_similarity,
    rtd,
    rtd1,
    same_patient_barred_knn_score,
    same_patient_excluding_knn_score,
    summarize_rtd_pairs,
    top_k_indices,
    two_step_calibrate,
    unbiased_hsic_linear,
)
from .consensus import (
    ConsensusResult,
    ConsensusSubspaceExtractor,
)
from .probes import (
    CHANCE_STRIDE,
    CHUNK,
    NEIGHBOUR_K,
    TARGET_CLASSES,
    Fitted,
    ProbeSuite,
    load_p3_oof,
    stratified_patient_folds,
)
from .resampling import (
    VERSION,
    Interval,
    Resampler,
    encoder_bootstrap,
)
from .spaces import (
    PRESCALINGS,
    ReleaseSpace,
    Space,
    WHITENED_IS_CANCELLED,
    build as build_space_store,
    load as load_space_store,
    load_saved_space,
    participation_ratio,
    rows_digest,
    save_saved_space,
    verify as verify_space_store,
)

# Backward-compatibility subpackage aliases for direct module-level imports
calibration = alignment
space_store = spaces

__all__ = [
    "ALIGNMENT_MEASURES",
    "CANONICAL_DISTANCES",
    "CEILING_SPLITS",
    "CHANCE_STRIDE",
    "CHUNK",
    "Categories",
    "CategoryDistances",
    "ConsensusResult",
    "ConsensusSubspaceExtractor",
    "DISTANCE_KINDS",
    "Fitted",
    "Interval",
    "NEIGHBOUR_K",
    "NULL_DRAWS",
    "PIXEL_BASELINE",
    "PRESCALINGS",
    "ProbeSuite",
    "RBF_SCALE",
    "ReleaseSpace",
    "Resampler",
    "Similarity",
    "Space",
    "TARGET_CLASSES",
    "UNTRAINED_PREFIX",
    "VERSION",
    "WHITENED_IS_CANCELLED",
    "alignment",
    "biased_cka",
    "build_auxiliary_matrix",
    "build_space_store",
    "calibration",
    "canonical_k",
    "centred_gram",
    "cka_from_grams",
    "cknna_sparse",
    "consensus",
    "debiased_cka_features",
    "deconfound_kernel",
    "encoder_bootstrap",
    "hsic_unbiased_fast",
    "load_p3_oof",
    "load_saved_space",
    "load_space_store",
    "mutual_knn_score",
    "mutual_knn_sparse",
    "pairwise_normalized_distances",
    "participation_ratio",
    "probes",
    "procrustes_residuals",
    "procrustes_similarity",
    "resampling",
    "rows_digest",
    "rtd",
    "rtd1",
    "same_patient_barred_knn_score",
    "same_patient_excluding_knn_score",
    "save_saved_space",
    "space_store",
    "spaces",
    "stratified_patient_folds",
    "summarize_rtd_pairs",
    "top_k_indices",
    "two_step_calibrate",
    "unbiased_hsic_linear",
    "verify_space_store",
]
