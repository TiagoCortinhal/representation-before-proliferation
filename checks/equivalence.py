# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The shared harness for per-module equivalence checks.

Not tests. There is no test runner here and none is wanted: these are scripts a person runs,
each in minutes, that put a ported method next to the release function it came from on one small
fixed subset and report whether the two agree.

**The subset is fixed and small on purpose.** 500 frames, two encoders, seed 0. Large enough that
a real difference in a probe or a decomposition shows up, small enough that a check is a coffee
rather than an afternoon. A check that needs the whole cohort to detect a difference is checking
the wrong thing.

**Two tolerances, and the distinction matters.** Integers, labels, indices and group memberships
must be *identical*: a port that reassigns one patient to a different jackknife block has changed
every interval downstream, and "close" is not a meaningful statement about a label. Floats are
compared at 1e-10, which is far below any difference that could move a published digit and far
above the noise of reordering a sum.

A check reports every comparison it ran, not only the failures, so a module whose check passes
says what it covered rather than only that nothing broke.

Every report also carries a `stamp`: the commit, the worktree, whether the source was clean, and
the host. See `stamp.py` for why a check that cannot say where it ran is a claim rather than a
record.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from stamp import stamp
except Exception:  # noqa: BLE001 - a missing stamp must not cost the measurement
    def stamp(**extra) -> dict:  # type: ignore[misc]
        return {"unavailable": "stamp.py did not import", **extra}

FLOAT_TOLERANCE = 1e-10
SUBSET_FRAMES = 500
SUBSET_ENCODERS = 2
SEED = 0


@dataclass
class Comparison:
    """One ported thing against its release counterpart."""

    name: str
    kind: str
    passed: bool
    detail: dict = field(default_factory=dict)

    def line(self) -> str:
        return "  %s %-46s %s" % ("ok  " if self.passed else "FAIL", self.name,
                                  " ".join("%s=%s" % kv for kv in self.detail.items()))


class Equivalence:
    """Collects comparisons for one module and reports them."""

    def __init__(self, module: str, subset: dict | None = None):
        self.module = module
        self.subset = subset or {}
        self.comparisons: list[Comparison] = []

    # ---- the two kinds of comparison -----------------------------------------------------------

    def exact(self, name: str, ported, release) -> Comparison:
        """Integers, labels, indices, group memberships. Identical or it failed."""
        left, right = np.asarray(ported), np.asarray(release)
        same_shape = left.shape == right.shape
        passed = bool(same_shape and np.array_equal(left, right))
        got = Comparison(name, "exact", passed,
                         {"shape": "%s vs %s" % (left.shape, right.shape)})
        if same_shape and not passed:
            differing = int((left != right).sum())
            got.detail["differing"] = "%d of %d" % (differing, left.size)
        self.comparisons.append(got)
        return got

    def close(self, name: str, ported, release, tolerance: float = FLOAT_TOLERANCE) -> Comparison:
        """Floats. Compared on the maximum absolute difference, not elementwise ``allclose``.

        ``allclose`` mixes a relative and an absolute term and would pass a large value whose
        relative error is small; the published numbers are accuracies and correlations in [0, 1],
        where the absolute difference is the quantity that matters.
        """
        # ``atleast_1d`` because most comparisons here are single numbers: a CKA value, a
        # correlation, an accuracy. A zero-dimensional array does not support item assignment, so
        # the NaN handling below fails on exactly the commonest case.
        left = np.atleast_1d(np.asarray(ported, dtype=np.float64))
        right = np.atleast_1d(np.asarray(release, dtype=np.float64))
        if left.shape != right.shape:
            got = Comparison(name, "close", False,
                             {"shape": "%s vs %s" % (left.shape, right.shape)})
            self.comparisons.append(got)
            return got
        both_nan = np.isnan(left) & np.isnan(right)
        difference = np.abs(left - right)
        difference[both_nan] = 0.0
        worst = float(np.nanmax(difference)) if difference.size else 0.0
        got = Comparison(name, "close", bool(worst <= tolerance),
                         {"max_abs_diff": "%.3e" % worst, "tol": "%.0e" % tolerance,
                          "n": left.size})
        self.comparisons.append(got)
        return got

    def equal_dict(self, name: str, ported: dict, release: dict,
                   tolerance: float = FLOAT_TOLERANCE) -> Comparison:
        """A result dict against another, key by key, floats at ``tolerance``."""
        missing = sorted(set(release) ^ set(ported))
        worst, where = 0.0, None
        for key in sorted(set(release) & set(ported)):
            a, b = ported[key], release[key]
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if a is None or b is None:
                    continue
                gap = abs(float(a) - float(b))
                if gap > worst:
                    worst, where = gap, key
        passed = not missing and worst <= tolerance
        got = Comparison(name, "dict", passed,
                         {"keys": len(set(release) & set(ported)),
                          "max_abs_diff": "%.3e" % worst, "worst_key": where or "-",
                          "key_mismatch": ",".join(missing[:4]) or "none"})
        self.comparisons.append(got)
        return got

    # ---- reporting -----------------------------------------------------------------------------

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.comparisons)

    def report(self, out: Path | None = None) -> dict:
        payload = {"module": self.module, "stamp": stamp(), "subset": self.subset,
                   "float_tolerance": FLOAT_TOLERANCE,
                   "n_comparisons": len(self.comparisons),
                   "n_failed": sum(1 for c in self.comparisons if not c.passed),
                   "passed": self.passed,
                   "comparisons": [{"name": c.name, "kind": c.kind, "passed": c.passed,
                                    **c.detail} for c in self.comparisons]}
        where = payload["stamp"].get("repository", {})
        print("equivalence: %s  [%s %s%s on %s]"
              % (self.module, where.get("commit_short", "?"), where.get("branch", "?"),
                 "" if where.get("clean_source", True) else " DIRTY",
                 payload["stamp"].get("machine", {}).get("host", "?")), flush=True)
        for comparison in self.comparisons:
            print(comparison.line(), flush=True)
        print("  %d comparisons, %d failed -> %s"
              % (payload["n_comparisons"], payload["n_failed"],
                 "PASS" if self.passed else "FAIL"), flush=True)
        if out is not None:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps(payload, indent=1))
            print("  wrote %s" % out, flush=True)
        return payload

    def exit(self, out: Path | None = None) -> None:
        payload = self.report(out)
        sys.exit(0 if payload["passed"] else 1)


def subset_rows(patient: np.ndarray, n: int = SUBSET_FRAMES, seed: int = SEED) -> np.ndarray:
    """A fixed subset of ``n`` rows, drawn whole-patient so a grouped probe still has groups.

    Drawing rows independently would scatter a patient's frames across the fold boundary and the
    grouped probe under test would silently become an ungrouped one, which is precisely the kind
    of difference the check exists to catch.
    """
    names = np.unique(patient)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    chosen, taken = [], 0
    for index in order:
        rows = np.flatnonzero(patient == names[index])
        chosen.append(rows)
        taken += len(rows)
        if taken >= n:
            break
    return np.sort(np.concatenate(chosen))[:n]
