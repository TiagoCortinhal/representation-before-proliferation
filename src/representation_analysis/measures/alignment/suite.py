#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representational alignment suite."""

from __future__ import annotations

from ...config.runtime import Config
from ..resampling import Resampler
from .kernels import KernelAlignmentMixin


class Similarity(KernelAlignmentMixin):
    """Kernel alignment, HSIC, CKA, and permutation null tests."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.probes = self.config.probes
        self.resampler = Resampler(
            groups=self.probes.jackknife_groups,
            seed=self.probes.seed,
            half_samples=self.probes.half_samples,
        )
