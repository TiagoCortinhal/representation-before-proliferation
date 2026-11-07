# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Experiments that move a model or a probe between cohorts.

What belongs here: anything where the training distribution and the evaluation distribution are
different cohorts or different scanners. ALine on the external cohorts and the columns neither of
them carries; fine-tuning against the unseen-scanner gap and the share of it recovered.

What does not: a held-out split of one cohort. Holding out patients is generalisation, not
transfer.
"""

# Import modules to register their analyses
from . import external
from . import external_analysis
from . import adaptation
from . import training
