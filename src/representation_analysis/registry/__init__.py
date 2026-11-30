#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Extensible registries for cohorts, label sources, and encoders."""

from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class DuplicateName(KeyError):
    """Raised when registering a name that already exists."""


class UnknownName(KeyError):
    """Raised when looking up an unregistered name."""


class Registry(Generic[T]):
    """Mutable registry keyed by component name."""

    def __init__(self, kind: str, key: str = "name") -> None:
        self.kind = kind
        self.key = key
        self._entries: dict[str, T] = {}

    def register(self, name: str | None = None) -> Callable[[T], T]:
        """Decorator registering a class under `name` or its `key` attribute."""

        def decorator(target: T) -> T:
            resolved = getattr(target, self.key) if name is None else name
            self.add(resolved, target)
            return target

        return decorator

    def add(self, name: str, entry: T) -> T:
        """Register `entry` under `name`."""
        if not name or not str(name).strip():
            raise ValueError(f"{self.kind} cannot have an empty name")
        if name in self._entries:
            raise DuplicateName(f"{self.kind} {name!r} is already registered")
        self._entries[name] = entry
        return entry

    def unregister(self, name: str) -> T:
        """Remove and return `name`."""
        if name not in self._entries:
            raise UnknownName(f"{self.kind} {name!r} is not registered")
        return self._entries.pop(name)

    def get(self, name: str) -> T:
        """Return registered entry for `name`."""
        if name not in self._entries:
            raise UnknownName(
                f"unknown {self.kind} {name!r}; registered: {self.names()}"
            )
        return self._entries[name]

    def names(self) -> tuple[str, ...]:
        """Sorted registered names."""
        return tuple(sorted(self._entries))

    def entries(self) -> dict[str, T]:
        """Shallow copy of the name-to-entry mapping."""
        return dict(self._entries)

    def resolve(self, name: str, *args, **kwargs):
        """Return an entry or instantiate a callable entry."""
        entry = self.get(name)
        return entry(*args, **kwargs) if callable(entry) else entry

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __getitem__(self, name: str) -> T:
        return self.get(name)

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, {len(self._entries)} registered)"


datasets: Registry = Registry("dataset")
label_sources: Registry = Registry("label source", key="cohort")
encoders: Registry = Registry("encoder")
