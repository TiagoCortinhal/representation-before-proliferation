# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The analysis contract, including the refusals that are the reason for having one.

The contract exists so that an analysis cannot be dispatched against a cohort it cannot use, and
cannot write a result that fails to say what produced it. Both are asserted here against a pair of
analyses defined in this file -- one well-formed, one that asks for a column the cohort lacks --
rather than against the ported analyses, so the contract is tested even when nothing is ported
yet.

    Requirements.unmet reports EVERY unmet reason, not the first
    a missing cohort column refuses at dispatch, before run() is entered
    too few encoders refuses
    a satisfied analysis runs and its payload is passed through unchanged
    the envelope carries schema, analysis, design, cohort, encoders, requirements, provenance
    the payload is nested under "result" and cannot overwrite the envelope
    an analysis returning a non-dict is refused
    design falls back to the class docstring rather than being written out empty
    every REGISTERED analysis declares a name, a design and a Requirements

**``run`` must not be entered on a refusal.** Asserted by a flag the fake analysis sets on entry:
the whole value of declaring requirements is that the failure costs nothing, and a check that only
inspected the exception could pass while ``run`` had already loaded a cache.

    PYTHONPATH=src python checks/check_analysis_contract.py [--out checks/reports/analysis_contract.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from representation_analysis import Config
    from representation_analysis.registry import (SCHEMA, Analysis, Requirements, Result, Unmet,
                                                  analyses)
    from representation_analysis.inputs import CohortLabels
    import representation_analysis.experiments as _experiments  # noqa: F401

    rows: list = []

    def record(case: str, passed, detail: str = "") -> None:
        rows.append({"case": case, "passed": passed, "detail": detail})

    config = Config()
    entered: dict = {"count": 0}

    class Simple(Analysis):
        """A plane readout, for testing the contract."""

        name = "contract-simple"
        design = "Counts rows per encoder. Measures nothing."
        requires = Requirements(columns=("plane",), min_encoders=1,
                                description="needs the plane column")

        def run(self, labels, features, encoders):
            entered["count"] += 1
            return {"per_encoder": {name: int(len(features[name])) for name in encoders},
                    # deliberately collides with envelope keys, to prove nesting
                    "cohort": "payload-cohort", "provenance": "payload-provenance"}

    class NeedsOperator(Analysis):
        """Asks for a column the test cohort does not carry."""

        name = "contract-needs-operator"
        design = "Never runs here."
        requires = Requirements(columns=("operator", "machine"), min_encoders=3,
                                description="an operator-shift arm")

        def run(self, labels, features, encoders):
            entered["count"] += 1
            return {"unreachable": True}

    class NotADict(Analysis):
        """Returns the wrong type."""

        name = "contract-not-a-dict"
        design = "Returns a list."

        def run(self, labels, features, encoders):
            return [1, 2, 3]

    class NoDesign(Analysis):
        """This first docstring line is the fallback design."""

        name = "contract-no-design"
        requires = Requirements()

        def run(self, labels, features, encoders):
            return {}

    # A minimal cohort with plane and patient but no operator or machine.
    n = 30
    labels = CohortLabels(
        name="TEST_COHORT", keep=np.ones(n, bool),
        plane=np.zeros(n, int), patient=np.arange(n) % 6,
        plane_names=["brain"], cells=np.array(["brain"] * n),
        categories=["brain"], category_counts={"brain": n},
        include_catch_all=False, min_cell=1)
    features = {"EncA": np.zeros((n, 4)), "EncB": np.zeros((n, 4))}

    record("the test cohort lacks operator and machine",
           not labels.has("operator") and not labels.has("machine"), "")

    # ---- unmet reports everything --------------------------------------------------------------
    problems = NeedsOperator.requires.unmet(labels, ["EncA", "EncB"])
    record("unmet reports every reason, not the first", len(problems) == 2, "; ".join(problems))

    # ---- a refusal happens before run() --------------------------------------------------------
    before = entered["count"]
    try:
        NeedsOperator(config).execute(labels, features)
        record("a missing column refuses at dispatch", False, "it ran")
    except Unmet as error:
        record("a missing column refuses at dispatch", True, str(error)[:88])
    record("run() was not entered on the refusal", entered["count"] == before,
           "entered %d time(s)" % (entered["count"] - before))

    # ---- too few encoders ----------------------------------------------------------------------
    class NeedsThree(Simple):
        name = "contract-needs-three"
        requires = Requirements(min_encoders=3, description="pairwise over three")

    try:
        NeedsThree(config).execute(labels, features)
        record("too few encoders refuses", False, "it ran")
    except Unmet as error:
        record("too few encoders refuses", True, str(error)[:70])

    # ---- the happy path and the envelope -------------------------------------------------------
    result = Simple(config).execute(labels, features)
    record("a satisfied analysis runs", isinstance(result, Result) and entered["count"] == 1, "")
    written = result.as_dict()
    for key in ("schema", "analysis", "design", "cohort", "encoders", "requirements",
                "provenance", "result"):
        record("envelope carries %r" % key, key in written, "")
    record("schema is the declared version", written["schema"] == SCHEMA, written["schema"])
    record("cohort block comes from the cohort, not the payload",
           written["cohort"].get("cohort") == "TEST_COHORT", str(written["cohort"])[:70])
    record("payload is nested under 'result'",
           written["result"]["cohort"] == "payload-cohort",
           "a payload key named 'cohort' cannot overwrite the envelope's")
    record("encoders recorded in a fixed order", written["encoders"] == ["EncA", "EncB"],
           str(written["encoders"]))
    record("requirements recorded on the result",
           written["requirements"]["columns"] == ["plane"], str(written["requirements"]))
    record("provenance is the resolved config provenance",
           isinstance(written["provenance"], dict) and bool(written["provenance"]), "")

    # ---- the type refusal and the design fallback ----------------------------------------------
    try:
        NotADict(config).execute(labels, features)
        record("a non-dict payload is refused", False, "it was accepted")
    except TypeError as error:
        record("a non-dict payload is refused", True, str(error)[:60])

    record("design falls back to the docstring",
           NoDesign(config).stated_design().startswith("This first docstring line"),
           NoDesign(config).stated_design())

    # ---- every registered analysis is well formed ----------------------------------------------
    record("the registry is readable", hasattr(analyses, "names"),
           "%d registered" % len(analyses))
    for name in analyses.names():
        cls = analyses.get(name)
        record("%s: declares name, design and Requirements" % name,
               bool(getattr(cls, "name", "")) and bool(getattr(cls, "design", ""))
               and isinstance(getattr(cls, "requires", None), Requirements), "")

    # ---- write and re-read ---------------------------------------------------------------------
    import tempfile

    with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as tmp:
        target = Path(tmp) / "nested" / "result.json"
        result.write(target)
        reread = json.loads(target.read_text())
        record("a written result re-reads identically", reread == json.loads(
            json.dumps(written, sort_keys=True, default=str)), "")

    failures = [r["case"] for r in rows if r["passed"] is False]
    for row in rows:
        mark = "ok  " if row["passed"] else "FAIL"
        print("  %s  %-52s %s" % (mark, row["case"], row["detail"]))
    print("\n%d claims, %d failing  (%d analyses registered)"
          % (len(rows), len(failures), len(analyses)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "analysis_contract", "n_claims": len(rows), "n_failures": len(failures),
             "failures": failures, "n_registered": len(analyses),
             "registered": analyses.names(), "claims": rows}, indent=1, sort_keys=True,
            default=str))

    if failures:
        print("FAILED: %s" % "; ".join(failures))
        return 1
    print("PASS: the contract refuses what it must and the envelope is assembled once")
    return 0


if __name__ == "__main__":
    sys.exit(main())
