# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Where the numbers come from: the frames, their labels, and the cached vectors.

    frames.py     CohortLabels, FrameSource -- labels, masks, and the restriction
    embedding.py  EmbeddingCache -- frozen embeddings on disk, and their provenance

Separate from ``measures/`` because reading an input and measuring one are different failure
modes. An input that is wrong is wrong by a permutation or a missing column and still produces a
plausible number; a measure that is wrong usually raises. The invariant that keeps the first kind
out is here: ``keep`` is in the embedding cache's coordinates and is the only array that is.
"""

from .embedding import (  # noqa: F401
    BATCHES, DEFAULT_BATCH, FRAMES_FILE, EmbeddingCache, build,
)
from .frames import CONDITIONS, CohortLabels, FrameSource  # noqa: F401
