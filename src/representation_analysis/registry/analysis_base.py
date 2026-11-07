# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Analysis base classes - the contract every analysis must follow."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


SCHEMA = "representation_analysis.result.v1"
"""Identifies the envelope's shape, so a reader can tell a v1 result from whatever follows."""


@dataclass(frozen=True)
class Requirements:
    """What an analysis needs before it can be dispatched."""

    columns: tuple[str, ...] = ()
    """Cohort label columns that must be present, e.g. ``("machine", "operator")``."""
    
    min_encoders: int = 0
    """Fewest encoders this analysis is meaningful with."""
    
    needs_spacing: bool = False
    """Whether the cohort must record millimetres per pixel."""
    
    description: str = ""
    """Why these requirements, in one line, shown when a dispatch is refused."""

    def unmet(self, labels, encoders: list) -> list[str]:
        """Every reason this analysis cannot run."""
        problems = []
        missing = [name for name in self.columns if not labels.has(name)]
        if missing:
            problems.append(
                "cohort %s does not carry %s" % (getattr(labels, "name", "?"), ", ".join(missing)))
        if len(encoders) < self.min_encoders:
            problems.append("needs at least %d encoders, got %d"
                            % (self.min_encoders, len(encoders)))
        if self.needs_spacing and not (
            labels.has("spacing")
            or labels.has("px_to_mm_rate")
            or getattr(labels, "has_spacing", False)
            or getattr(labels, "name", None) == "HC18"
        ):
            problems.append(
                "cohort %s does not carry pixel spacing" % getattr(labels, "name", "?")
            )
        return problems

    def as_dict(self) -> dict:
        """JSON-ready - ``columns`` comes back as a list not a tuple."""
        got = dataclasses.asdict(self)
        got["columns"] = list(self.columns)
        return got


def check_cell_size(n_frames: int, n_patients: int, *, needs_gcca: bool = False) -> dict:
    """Is a category cell analysable? Section 1 cell-size rule, 5 November 2026.

    At least 20 frames from at least 10 patients for any within-cell analysis, and at least 400
    frames additionally for the GCCA part (the smallest size on the shared-subspace ladder).
    Below either threshold the cell is reported with its counts as not estimable.
    """
    min_frames = 20
    min_patients = 10
    min_frames_gcca = 400
    reasons = []
    if n_frames < min_frames:
        reasons.append(f"n_frames {n_frames} < {min_frames}")
    if n_patients < min_patients:
        reasons.append(f"n_patients {n_patients} < {min_patients}")
    if needs_gcca and n_frames < min_frames_gcca:
        reasons.append(f"n_frames {n_frames} < {min_frames_gcca} for GCCA")
    estimable = len(reasons) == 0
    return {
        "estimable": estimable,
        "n_frames": int(n_frames),
        "n_patients": int(n_patients),
        "min_frames": min_frames,
        "min_patients": min_patients,
        "min_frames_for_gcca": min_frames_gcca if needs_gcca else None,
        "reason": "; ".join(reasons) if reasons else "meets cell threshold criteria",
    }


def sanitize_for_json(obj: Any) -> Any:
    """Sanitize data structure for strict JSON serialization: convert NaNs/Infs to null."""
    import math
    import numpy as np

    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


@dataclass
class Result:
    """One analysis's payload, inside the envelope every result carries."""

    analysis: str
    payload: dict
    design: str = ""
    cohort: dict = field(default_factory=dict)
    encoders: list = field(default_factory=list)
    requirements: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    schema: str = SCHEMA

    def as_dict(self) -> dict:
        return {"schema": self.schema, "analysis": self.analysis, "design": self.design,
                "cohort": self.cohort, "encoders": list(self.encoders),
                "requirements": self.requirements, "provenance": self.provenance,
                "result": sanitize_for_json(self.payload)}

    def write(self, path) -> None:
        import json
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sanitized = sanitize_for_json(self.as_dict())
        path.write_text(json.dumps(sanitized, indent=1, sort_keys=True, allow_nan=False))


class Unmet(ValueError):
    """An analysis was dispatched against inputs it declared it cannot use."""


class Analysis(ABC):
    """One analysis: declare what it needs, implement run, get the rest."""

    name: str = ""
    design: str = ""
    requires: Requirements = Requirements()

    def __init__(self, config: Any | None = None) -> None:
        if config is None:
            from ..config import Config
            config = Config()
        self.config = config

    @classmethod
    def add_arguments(cls, parser) -> None:
        """Register CLI arguments for this analysis."""
        from pathlib import Path
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    @abstractmethod
    def run(self, labels, features: dict, encoders: list) -> dict:
        """Compute this analysis's payload from already-loaded inputs."""

    def check(self, labels, encoders: list) -> None:
        problems = self.requires.unmet(labels, encoders)
        if problems:
            raise Unmet(
                "%s cannot run: %s.%s"
                % (self.name, "; ".join(problems),
                   (" Requirement: %s." % self.requires.description)
                   if self.requires.description else ""))

    def execute(self, labels, features: dict, encoders: list | None = None) -> Result:
        encoders = list(encoders if encoders is not None else sorted(features))
        self.check(labels, encoders)
        payload = self.run(labels, features, encoders)
        if not isinstance(payload, dict):
            raise TypeError(
                "%s.run returned %s; an analysis returns its payload as a dict"
                % (self.name, type(payload).__name__))
        return Result(
            analysis=self.name, payload=payload, design=self.stated_design(),
            cohort=labels.envelope() if hasattr(labels, "envelope") else {},
            encoders=encoders, requirements=self.requires.as_dict(),
            provenance=self.config.provenance() if self.config else {})

    def stated_design(self) -> str:
        if self.design:
            return self.design.strip()
        for line in (type(self).__doc__ or "").strip().splitlines():
            if line.strip():
                return line.strip()
        return ""

    def __repr__(self) -> str:
        return "%s(name=%r)" % (type(self).__name__, self.name)
