# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Shared registry instances for each registered kind.

Four things in this package are open sets that grow: the cohorts, label sources, encoders and analyses.
Each had its own way of being enumerated, and those ways were hand-maintained tables in central
files:

    COHORTS = {cohort.name: cohort for cohort in (FetalPlanes, UCL, African)}
    COHORT_DIRECTORIES = {"FETAL_PLANES": "FETAL_PLANES", "AFRICAN": "AFRICAN", ...}
    PAPER_ENCODERS = ("BiomedCLIP", "CLIP-LAION-B", ...)

A central table has one failure mode and this project has hit it: the table and the thing it
describes drift apart, and nothing notices. ``COHORT_DIRECTORIES`` names ``FETAL_PLANES`` where the
cohort class reads ``FETAL_PLANES_ZENODO``, keys the five-country set ``AFRICAN`` where its
released name is ``AFRICAN_PLANES``, and resolves UCL to ``UCL`` where the data sits under
``MULTICENTRE_FETAL_BIOMETRY/FetalBiometry-Multicentre-Landmarks-2026``. All three were wrong at
once, in a module whose own docstring says it exists so that constants cannot drift.

So the declaration moves onto the class and the table is derived from it. Adding a dataset, an
encoder or an analysis means writing one file and decorating one class; no central file is edited,
so there is no central file to forget.

**Duplicate names are refused, not overwritten.** A registry that accepts a second
``FETAL_PLANES`` silently decides which one every downstream script gets, by import order. Import
order here depends on which ``__init__`` ran first, which is not something a result's provenance
records. Refusing costs one error message at import; accepting costs a cohort that cannot be
identified from its own output.

**Nothing is registered by importing this module.** Registration happens in each subpackage's
``__init__``, which imports its members for the side effect. That keeps the import graph pointing
one way: ``registry`` knows nothing about cohorts, label sources, encoders or analyses, and each
of those packages knows about ``registry``.
"""

from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class DuplicateName(KeyError):
    """A second entry claimed a name already taken.

    Its own exception type because the two callers that can hit it want different things: a
    subpackage ``__init__`` importing its members wants this to be fatal, and a check that
    deliberately re-imports to prove idempotence wants to catch exactly this and nothing else.
    """


class UnknownName(KeyError):
    """A name was asked for that nothing registered. Carries the available names."""


class Registry(Generic[T]):
    """A named set of classes, built by decoration rather than by a central table."""

    def __init__(self, kind: str, key: str = "name") -> None:
        """``kind`` names what is being registered, for error messages only.

        ``key`` is the class attribute the registry reads a default name from. It is an argument
        rather than a fixed ``"name"`` because the encoder registry keys on declarations rather
        than on classes and may need another field; the default covers the other two.
        """
        self.kind = kind
        self.key = key
        self._entries: dict[str, T] = {}

    # ---- building ----------------------------------------------------------------------------

    def register(self, name: str | None = None) -> Callable[[T], T]:
        """Decorator. Registers under ``name``, or under the class's own ``key`` attribute.

        Returns the class unchanged, so a decorated class is still an ordinary class: it can be
        imported, subclassed and instantiated directly, and a test does not have to go through the
        registry to reach it. A decorator that returned a wrapper would make the registry a
        dependency of using the class at all.
        """

        def decorate(entry: T) -> T:
            resolved = name or getattr(entry, self.key, None)
            if not resolved or not isinstance(resolved, str):
                raise ValueError(
                    "cannot register %s %r: pass a name, or give it a non-empty string %r "
                    "attribute. An unnamed entry cannot be asked for and cannot appear in a "
                    "result's provenance." % (self.kind, entry, self.key))
            self.add(resolved, entry)
            return entry

        return decorate

    def add(self, name: str, entry: T) -> T:
        """Register ``entry`` under ``name``, refusing a name already taken.

        Re-registering the IDENTICAL object is allowed and is a no-op: a module imported twice
        under two paths would otherwise fail on its own second import, which is a property of the
        import graph rather than a conflict between two declarations.
        """
        existing = self._entries.get(name)
        if existing is not None:
            if existing is entry:
                return entry
            raise DuplicateName(
                "two %ss both claim the name %r: %r and %r. The registry refuses rather than "
                "letting import order choose, because the losing entry would still be importable "
                "and nothing downstream could tell which one produced a number."
                % (self.kind, name, existing, entry))
        self._entries[name] = entry
        return entry

    # ---- reading -----------------------------------------------------------------------------

    def get(self, name: str) -> T:
        """The entry registered under ``name``, or an error that lists what is available."""
        try:
            return self._entries[name]
        except KeyError:
            raise UnknownName(
                "no %s named %r; registered: %s"
                % (self.kind, name, ", ".join(self.names()) or "(none)")) from None

    def names(self) -> list[str]:
        """Every registered name, sorted, so an enumeration is reproducible.

        Sorted rather than in insertion order: insertion order is import order, and a report that
        listed its encoders in import order would reorder itself when an unrelated module moved.
        """
        return sorted(self._entries)

    def entries(self) -> dict[str, T]:
        """A copy of the mapping, so a caller iterating cannot mutate the registry."""
        return dict(self._entries)

    def instantiate(self, name: str, *args, **kwargs) -> object:
        """Construct the entry registered under ``name``."""
        return self.get(name)(*args, **kwargs)

    def describe(self) -> dict:
        """What is registered and where each entry was defined.

        The module and qualified name are included because the first question asked of an
        unexpected registry content is which file put it there, and for a decorated class that is
        not inferrable from the name.
        """
        return {
            "kind": self.kind,
            "n_registered": len(self._entries),
            "entries": {
                name: {"qualname": getattr(entry, "__qualname__", repr(entry)),
                       "module": getattr(entry, "__module__", "unknown")}
                for name, entry in sorted(self._entries.items())},
        }

    # ---- the obvious protocol ----------------------------------------------------------------

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __getitem__(self, name: str) -> T:
        return self.get(name)

    def __repr__(self) -> str:
        return "Registry(%r, %d registered)" % (self.kind, len(self._entries))


# One shared registry instance per kind.
analyses: Registry = Registry("analysis")
datasets: Registry = Registry("dataset")
label_sources: Registry = Registry("label source", key="cohort")
encoders: Registry = Registry("encoder")

# Export analysis base classes
from .analysis_base import (Analysis, Requirements, Result, Unmet, SCHEMA, check_cell_size, sanitize_for_json)
