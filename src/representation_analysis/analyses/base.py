# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What an analysis declares, what it is given, and what it must hand back.

The analyses were the one open set here with no contract at all. Twenty-one modules, roughly
thirty classes, fifty-five ``run_*.py`` scripts, and every one invented its own constructor shape,
its own argument parsing, its own output keys and its own provenance block. The consequences were
not hypothetical:

  * ``Frames.require`` existed, so an analysis COULD declare that it needs the scanner column, but
    nothing obliged it to. A cohort without that column failed partway through a run, as a
    ``NoneType`` subscript inside a probe, rather than at dispatch.
  * Two scripts could disagree about a constant while both looked right in isolation, which is the
    failure ``config.py`` was written to end and did not, because nothing made a script get its
    constants from there.
  * ``probe.label`` went into six result files as a bare string with no schema saying it would be
    there, so removing it broke six analyses silently.

Three things carry the contract:

:class:`Requirements`  what an analysis needs of a cohort and of the encoders, checked BEFORE
                       anything is loaded
:class:`Analysis`      the unit of work: declare, then implement :meth:`Analysis.run`
:class:`Result`        the payload plus the envelope every result carries, assembled once here

**Requirements are checked at dispatch, and that is the whole point.** An analysis needing the
operator column, run against the five-country set, now fails immediately with a sentence naming
the analysis, the cohort and the column. The alternative is what happened before: an hour of
extraction and then a ``TypeError`` from inside ``sklearn``.

**The envelope is assembled here, not per analysis.** Every result carries the analysis name, its
declared design, the cohort envelope, the encoders actually used, the resolved config provenance
and the machine. :meth:`Analysis.run` returns only its own payload. An analysis cannot forget to
record which cohort produced a number, because it never writes that part.

**What this is not.** It is not a scheduler, a cache or a dependency graph. An analysis that needs
another's output reads its JSON, as they do now. Adding orchestration here would make the contract
the thing people work around.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..config import Config
from ..registry import Registry

analyses: Registry = Registry("analysis")
"""Every analysis, by name. An analysis is one file plus ``@analyses.register()``."""

SCHEMA = "representation_analysis.result.v1"
"""Identifies the envelope's shape, so a reader can tell a v1 result from whatever follows.

Written into every result. The released files carry no such marker, which is why telling a
re-reading of stored numbers from a recomputation needs the surrounding directory rather than the
file.
"""


@dataclass(frozen=True)
class Requirements:
    """What an analysis needs before it can be dispatched.

    Declared rather than discovered. An analysis that reads ``cohort.machine`` without saying so
    works on FETAL PLANES and fails on UCL, and the failure arrives wherever the column is first
    subscripted, which is usually inside somebody else's library.
    """

    columns: tuple[str, ...] = ()
    """Cohort label columns that must be present, e.g. ``("machine", "operator")``.

    Checked against :meth:`CohortLabels.has`. ``plane`` and ``patient`` are always present and
    need not be listed; naming them is harmless.
    """

    min_encoders: int = 0
    """Fewest encoders this analysis is meaningful with.

    Pairwise analyses need two and say so. Running a retention matrix over one encoder produces a
    1x1 matrix of its agreement with itself, which is a number, looks like a result, and means
    nothing.
    """

    needs_spacing: bool = False
    """Whether the cohort must record millimetres per pixel.

    Separate from ``columns`` because spacing lives on ``Frames`` rather than on the label bundle:
    only UCL carries a per-image scale, and a geometry analysis that silently assumed one would
    report distances in pixels labelled as millimetres.
    """

    description: str = ""
    """Why these requirements, in one line, shown when a dispatch is refused."""

    def unmet(self, labels, encoders: list) -> list[str]:
        """Every reason this analysis cannot run, rather than just the first.

        All of them, because the caller is a person deciding whether this analysis applies to
        their cohort, and learning about one missing column at a time costs a run each.
        """
        problems = []
        missing = [name for name in self.columns if not labels.has(name)]
        if missing:
            problems.append(
                "cohort %s does not carry %s" % (getattr(labels, "name", "?"), ", ".join(missing)))
        if len(encoders) < self.min_encoders:
            problems.append("needs at least %d encoders, got %d"
                            % (self.min_encoders, len(encoders)))
        return problems

    def as_dict(self) -> dict:
        """JSON-ready, which means ``columns`` comes back as a list and not a tuple.

        ``dataclasses.asdict`` preserves the tuple, and ``json.dumps`` writes it as an array, so
        the in-memory requirements block and the one on disk compared unequal while describing the
        same thing. A reader that round-trips a result and diffs it against the object would have
        found a difference in every single file. Coerced here, once, rather than at each write.
        """
        got = dataclasses.asdict(self)
        got["columns"] = list(self.columns)
        return got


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
        """The result as it is written to disk.

        The payload sits under its own key rather than being merged into the envelope. Merging
        reads better and is how several of the released files are shaped, and it means an analysis
        whose payload happens to contain ``cohort`` or ``provenance`` overwrites the envelope's
        copy with something of a different type. A reader cannot then tell which it has.
        """
        return {"schema": self.schema, "analysis": self.analysis, "design": self.design,
                "cohort": self.cohort, "encoders": list(self.encoders),
                "requirements": self.requirements, "provenance": self.provenance,
                "result": self.payload}

    def write(self, path) -> None:
        """Write the result as JSON, creating the directory."""
        import json
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=1, sort_keys=True, default=str))


class Unmet(ValueError):
    """An analysis was dispatched against inputs it declared it cannot use."""


class Analysis(ABC):
    """One analysis: declare what it needs, implement :meth:`run`, get the rest.

    A new analysis is one file::

        @analyses.register()
        class MyThing(Analysis):
            name = "my-thing"
            design = "What this measures, and against what floor."
            requires = Requirements(columns=("machine",), min_encoders=2,
                                    description="pairwise, and reads the scanner")

            def run(self, labels, features, encoders):
                return {"per_encoder": ...}

    It then has argument parsing, the requirement check, the envelope, the provenance and a CLI
    verb without writing any of them.

    :meth:`run` receives the labels, a mapping of encoder name to its loaded feature matrix, and
    the encoder names in a fixed order. It returns its own payload and nothing else -- no
    provenance, no cohort block, no schema. Those are assembled by :meth:`execute`, so an analysis
    cannot omit them and two analyses cannot spell them differently.
    """

    name: str = ""
    """The analysis's name, its registry key and its CLI verb."""

    design: str = ""
    """What this analysis measures and against what floor, recorded in every result it writes.

    A sentence, not a citation. The released scripts put their module docstring in the output
    under ``"design"``, which was the right instinct: a result that does not say what it measured
    is a number somebody has to go and look up.
    """

    requires: Requirements = Requirements()

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()

    @abstractmethod
    def run(self, labels, features: dict, encoders: list) -> dict:
        """Compute this analysis's payload from already-loaded inputs."""

    def check(self, labels, encoders: list) -> None:
        """Refuse the dispatch if anything this analysis declared is absent."""
        problems = self.requires.unmet(labels, encoders)
        if problems:
            raise Unmet(
                "%s cannot run: %s.%s"
                % (self.name, "; ".join(problems),
                   (" Requirement: %s." % self.requires.description)
                   if self.requires.description else ""))

    def execute(self, labels, features: dict, encoders: list | None = None) -> Result:
        """Check the requirements, run, and wrap the payload in the envelope.

        The order matters: the check runs before :meth:`run` touches anything, which is the
        difference between a refusal and a half-finished run.
        """
        encoders = list(encoders if encoders is not None else sorted(features))
        self.check(labels, encoders)
        payload = self.run(labels, features, encoders)
        if not isinstance(payload, dict):
            raise TypeError(
                "%s.run returned %s; an analysis returns its payload as a dict so the envelope "
                "can be put around it" % (self.name, type(payload).__name__))
        return Result(
            analysis=self.name, payload=payload, design=self.stated_design(),
            cohort=labels.envelope() if hasattr(labels, "envelope") else {},
            encoders=encoders, requirements=self.requires.as_dict(),
            provenance=self.config.provenance())

    def stated_design(self) -> str:
        """``design`` if declared, else the first line of the class docstring.

        The fallback is there so that an analysis is never written to disk with an empty
        ``design``, which is the field that says what the number means. Declaring ``design``
        explicitly is better and is what the registry check asks for.
        """
        if self.design:
            return self.design.strip()
        for line in (type(self).__doc__ or "").strip().splitlines():
            if line.strip():
                return line.strip()
        return ""

    def __repr__(self) -> str:
        return "%s(name=%r)" % (type(self).__name__, self.name)
