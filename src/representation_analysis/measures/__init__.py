# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What is computed FROM features: the space they are compared in, and the readouts.

    space.py       ReleaseSpace -- the fixed-width space every cross-model comparison uses
    similarity.py  Similarity -- kernel alignment, category distances, and their nulls
    probes.py      ProbeSuite -- patient-grouped probes, erasure, the ridge for biometry
    resampling.py  Resampler -- jackknife, half-sample, and the intervals that get published

Together because they share one protocol and must not drift apart: whole patients held out, the
scaler fitted inside the fold, one configuration for every cohort. Two of these in two places is
how a probe and a ridge come to disagree about what a fold is.

``ReleaseSpace`` is here and ``Stitching.reduced`` is not, deliberately. They are different spaces:
an exact ``numpy.linalg.svd`` against the release's randomized sklearn default, diverging by order
one on trailing components. Keeping the release path in ``experiments/agreement/`` means a caller
reaching here cannot pick it up by accident.
"""

from .probes import (  # noqa: F401
    CHANCE_STRIDE, CHUNK, NEIGHBOUR_K, TARGET_CLASSES, Fitted, ProbeSuite,
)
from .resampling import VERSION, Interval, Resampler, encoder_bootstrap  # noqa: F401
from .similarity import (  # noqa: F401
    ALIGNMENT_MEASURES, CANONICAL_DISTANCES, CEILING_SPLITS, DISTANCE_KINDS, NULL_DRAWS,
    PIXEL_BASELINE, RBF_SCALE, UNTRAINED_PREFIX, Categories, CategoryDistances, Similarity,
    debiased_cka_features, unbiased_hsic_linear,
)
from .space import PRESCALINGS, ReleaseSpace, Space, WHITENED_IS_CANCELLED  # noqa: F401
