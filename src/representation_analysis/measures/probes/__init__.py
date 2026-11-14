# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Clinical probing, concept erasure, and neighbourhood purity."""

from .classification import (
    balanced_accuracy,
    fit_linear,
    fit_mlp,
    neighbours,
    vote_neighbours,
)
from .erasure import leace, random_erasure
from .folds import (
    CHANCE_STRIDE,
    CHUNK,
    NEIGHBOUR_K,
    TARGET_CLASSES,
    Erasure,
    Fitted,
    load_p3_oof,
    stratified_patient_folds,
)
from .regression import fit_ridge, out_of_fold_ridge, r2_score
from .subspaces import evaluate_subspace_probe, project_to_basis
from .suite import ProbeSuite

__all__ = [
    "CHANCE_STRIDE",
    "CHUNK",
    "Erasure",
    "Fitted",
    "NEIGHBOUR_K",
    "ProbeSuite",
    "TARGET_CLASSES",
    "balanced_accuracy",
    "evaluate_subspace_probe",
    "fit_linear",
    "fit_mlp",
    "fit_ridge",
    "leace",
    "load_p3_oof",
    "neighbours",
    "out_of_fold_ridge",
    "project_to_basis",
    "r2_score",
    "random_erasure",
    "stratified_patient_folds",
    "vote_neighbours",
]
