# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Runs the other checks and asserts each one evaluated something.

A check that evaluates zero items passes. It prints no failures, exits 0, and is indistinguishable
from a check that examined everything and found nothing wrong -- which is the more dangerous of the
two readings because it is the one a reader assumes. The rule this enforces is that every check
reports how many items it looked at and fails on zero.

**This replaces a static scan, and the replacement is the point.** The first version of this audit
grepped each check's source for a count variable and a zero guard, and reported yes/no. That is an
unproven check for unproven checks: the same defect one level up, with the added flaw that a
pattern match cannot tell a guard that fires from one that cannot. This one EXECUTES each check,
reads the count out of the JSON report it wrote, and fails if the count is zero or the report
carries no count at all.

**What it can and cannot establish.** It proves a check looked at a non-zero number of items on
this host. It does not prove the check would fail on a wrong input -- that is the
demonstrated-to-fail requirement, which is a per-check obligation recorded in
:mod:`representation_analysis.verification` and discharged by mutating the input and watching the
check go red. The two are different claims and this file makes only the first.

**Checks that cannot run here are reported as such, not as passing.** Most of the check suite needs
the embedding caches, the datasets or a GPU. A host without them is not evidence about those
checks, so they are listed with the reason and excluded from the verdict rather than counted as
green -- the distinction a run on a code-only machine otherwise erases.

    PYTHONPATH=src python checks/check_checks.py [--out checks/reports/checks.json]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNNABLE = (
    "check_registry",
    "check_cohort_metadata",
    "check_cohort_labels",
    "check_encoder_closure",
    "check_public_api_surface",
    "check_analysis_contract",
    "check_hc18_cohort",
    "equivalence_generation_a",
    "equivalence_legacy_ports",
    "verify_refactor",
)
"""The checks that run without the embedding caches or a GPU.

Listed rather than discovered: a check that fails here for want of data would otherwise be
reported as a defect in the check, and a runner that swallowed that distinction would make this
file unusable on the only host it can run on.
"""

COUNT_KEYS = ("n_claims", "n_comparisons", "n_cases", "n_accesses", "n_cohorts", "n_registered")
"""Where a report may record how many items it evaluated.

Several spellings because the checks were written over time and each named its own unit. Unified
here rather than in the checks, so that adding a sixth spelling is one edit in one place instead of
a rewrite of a passing check.
"""


def count_in(report: dict) -> tuple[int | None, str]:
    """The number of items a report says it evaluated, and which key carried it."""
    for key in COUNT_KEYS:
        value = report.get(key)
        if isinstance(value, int):
            return value, key
    # verify_refactor reports per sub-check rather than at the top level
    results = report.get("results")
    if isinstance(results, list) and results:
        total = sum(r.get("total", 0) for r in results if isinstance(r, dict))
        return total, "sum(results[].total)"
    return None, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--reports", type=Path, default=ROOT / "checks" / "reports" / "_meta")
    args = parser.parse_args()

    args.reports.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")

    rows: list = []
    for name in RUNNABLE:
        script = ROOT / "checks" / ("%s.py" % name)
        if not script.exists():
            rows.append({"check": name, "ran": False, "passed": False,
                         "detail": "the check named in RUNNABLE does not exist"})
            continue
        report_path = args.reports / ("%s.json" % name)
        finished = subprocess.run(
            [sys.executable, str(script), "--out", str(report_path)],
            capture_output=True, text=True, cwd=str(ROOT), env=environment)

        row = {"check": name, "ran": True, "exit": finished.returncode}
        if finished.returncode != 0:
            row.update(passed=False, detail="exit %d: %s" % (
                finished.returncode,
                (finished.stderr.strip().splitlines() or ["(no stderr)"])[-1][:110]))
            rows.append(row)
            continue
        if not report_path.exists():
            row.update(passed=False, detail="exited 0 but wrote no report, so it declares nothing")
            rows.append(row)
            continue
        try:
            report = json.loads(report_path.read_text())
        except json.JSONDecodeError as error:
            row.update(passed=False, detail="unreadable report: %s" % error)
            rows.append(row)
            continue

        evaluated, key = count_in(report)
        if evaluated is None:
            row.update(passed=False, evaluated=None,
                       detail="the report carries no item count under any of %s"
                              % ", ".join(COUNT_KEYS))
        elif evaluated <= 0:
            row.update(passed=False, evaluated=evaluated,
                       detail="evaluated %d items, which is indistinguishable from a check that "
                              "examined everything and found nothing" % evaluated)
        else:
            row.update(passed=True, evaluated=evaluated, count_key=key,
                       detail="evaluated %d items (%s)" % (evaluated, key))
        rows.append(row)

    skipped = sorted(
        p.stem for p in (ROOT / "checks").glob("*.py")
        if p.stem not in RUNNABLE and p.stem != "check_checks")

    failures = [r["check"] for r in rows if not r["passed"]]
    for row in rows:
        print("  %s  %-28s %s" % ("ok  " if row["passed"] else "FAIL",
                                  row["check"], row.get("detail", "")))
    print("\n  not run here (need caches, datasets or a GPU), reported rather than counted:")
    print("      " + ", ".join(skipped))
    print("\n%d checks executed, %d failing, %d not runnable on this host"
          % (len(rows), len(failures), len(skipped)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "check_checks", "n_claims": len(rows), "n_failures": len(failures),
             "failures": failures, "not_runnable_here": skipped, "claims": rows},
            indent=1, sort_keys=True, default=str))

    if failures:
        print("FAILED: %s" % ", ".join(failures))
        return 1
    print("PASS: every check that runs here evaluated a non-zero number of items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
