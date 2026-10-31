# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Experiments on the frames themselves, before or instead of an embedding.

What belongs here: anything whose subject is the image. The stored cone and burnt-in-text masks,
the OCR that produces a text mask, the head masks and their pixel spacing, the crops of the
head-only control and the geometry that places them, the row set that control restricts to, and
the radially averaged power spectra of the frames as the encoders received them.

What does not: anything whose subject is a representation. If a module's first argument is a
feature matrix rather than a frame or a mask, it belongs in another group.
"""
