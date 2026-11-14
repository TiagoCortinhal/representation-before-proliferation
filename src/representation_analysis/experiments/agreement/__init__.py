# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Experiments comparing two models, and the floors those comparisons need.

What belongs here: anything measured over PAIRS of encoders. Stitching and what survives it, RSA
over category centroids, retention per property, the architecture-matched untrained floor, the
untrained-baseline readouts, and the lineage correction that removes pairs sharing initial weights
or a recipe.

What does not: a readout of one encoder on its own. A single-model probe is not an agreement.
"""

# Import modules to register their analyses
from . import rsa
from . import random_networks
from . import stitching
from . import site_shift
from . import matched_floor
from . import lineage
from . import property_stitch
from . import cka
from . import decodability
from . import benchmark_replication
from . import topology_divergence
