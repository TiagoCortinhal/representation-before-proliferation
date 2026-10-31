# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The analyses, each declaring what it needs and returning a payload in one envelope.

Beside ``experiments/`` rather than instead of it, and the split is deliberate. ``experiments/``
holds the arithmetic -- ``Stitching``, ``Similarity``, the spatial maps -- including
``Stitching.reduced``, which is the release's randomized-PCA space and is not interchangeable with
``ReleaseSpace``'s exact SVD. This package holds the declarative layer: what an analysis needs of a
cohort, what it hands back, and how it is reached from the command line.

Collapsing the two would put the extension contract in the same files as the numbers the gate
depends on, so a change to how an analysis is dispatched would land in the diff beside a change in
what it computes.

**The registry is empty until an analysis is ported into it.** Each ported analysis is one module
here, imported below for the side effect of registering itself. Nothing is registered merely by
existing in ``experiments/``: a module there is arithmetic, and whether it is an analysis someone
can dispatch is a separate statement, made here.
"""

from .base import SCHEMA, Analysis, Requirements, Result, Unmet, analyses

__all__ = [
    "Analysis",
    "Requirements",
    "Result",
    "Unmet",
    "SCHEMA",
    "analyses",
]
