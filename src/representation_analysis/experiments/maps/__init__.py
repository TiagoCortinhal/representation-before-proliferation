# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Experiments with a position inside the frame, rather than one vector per frame.

What belongs here: anything indexed by WHERE in the image. Dense feature maps at each model's own
token grid and the transform back to frame coordinates, whether two encoders arrange points within
one frame alike, radial coordinates on the fetal head, and what a probe reads at each distance
from it.

What does not: a readout pooled over the whole frame. Once position is averaged away the question
is no longer spatial.
"""

# Import modules to register their analyses
from . import radial
from . import spatial
from . import within_frame
