#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Interval representation structure."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    """A point estimate with its jackknife interval, as written to a result file."""

    point: float
    n_replicates: int
    standard_error: float | None
    ci95: list | None
    replicate_mean: float | None = None
    bias_estimate: float | None = None

    @property
    def includes_zero(self) -> bool:
        return bool(
            self.ci95 is not None and self.ci95[0] <= 0.0 <= self.ci95[1]
        )

    @property
    def width(self) -> float:
        return (
            float("inf")
            if self.ci95 is None
            else float(self.ci95[1] - self.ci95[0])
        )

    def as_dict(self) -> dict:
        out = {
            "point": self.point,
            "n_replicates": self.n_replicates,
            "standard_error": self.standard_error,
            "ci95": self.ci95,
        }
        if self.replicate_mean is not None:
            out["replicate_mean"] = self.replicate_mean
            out["bias_estimate"] = self.bias_estimate
        return out
