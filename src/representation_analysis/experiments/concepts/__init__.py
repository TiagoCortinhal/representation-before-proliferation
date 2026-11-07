# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Experiments on what a representation encodes, and what removing it costs.

What belongs here: anything asking whether a named property is present in the features and what
happens when it is taken out. Linear concept erasure with its rank-matched random control, and
whether the category geometry is organised by the anatomical plane or by the acquisition.

What does not: the probe protocol itself, which is ``probes.ProbeSuite`` and is shared by every
group here.
"""

# Import modules to register their analyses
from . import erasure
from . import geometry
