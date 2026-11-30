#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Patient-grouped linear probes and neighbourhood readouts."""

from .classification import (
    balanced_accuracy,
    fit_linear,
    fit_mlp,
    neighbours,
    vote_neighbours,
)
from .folds import (
    CHANCE_STRIDE,
    CHUNK,
    NEIGHBOUR_K,
    TARGET_CLASSES,
    Fitted,
    stratified_patient_folds,
)
from .regression import fit_ridge, out_of_fold_ridge, r2_score
from .suite import ProbeSuite

__all__ = [
    "CHANCE_STRIDE",
    "CHUNK",
    "Fitted",
    "NEIGHBOUR_K",
    "ProbeSuite",
    "TARGET_CLASSES",
    "balanced_accuracy",
    "fit_linear",
    "fit_mlp",
    "fit_ridge",
    "neighbours",
    "out_of_fold_ridge",
    "r2_score",
    "stratified_patient_folds",
    "vote_neighbours",
]
