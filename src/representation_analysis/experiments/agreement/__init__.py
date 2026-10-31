# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Experiments comparing two models, and the floors those comparisons need.

What belongs here: anything measured over PAIRS of encoders. Stitching and what survives it, RSA
over category centroids, retention per property, the architecture-matched untrained floor, the
untrained-baseline readouts, and the lineage correction that removes pairs sharing initial weights
or a recipe.

What does not: a readout of one encoder on its own. A single-model probe is not an agreement.
"""
