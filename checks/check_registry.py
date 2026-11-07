# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The registry's contract, including the parts that must FAIL.

A registry whose only test is "a registered thing can be fetched" passes while silently accepting
a duplicate, which is the one behaviour it exists to prevent. So the refusals are asserted here
as positively as the successes:

    register under an explicit name                      -> retrievable
    register under the class's own name attribute        -> retrievable
    register an unnamed class                            -> ValueError
    register a second class under a taken name           -> DuplicateName
    register the SAME object twice                       -> allowed, no-op
    ask for a name nobody registered                     -> UnknownName naming the available
    names() is sorted                                    -> reproducible enumeration
    entries() is a copy                                  -> a caller cannot mutate the registry
    the decorator returns the class unchanged            -> usable without the registry

    PYTHONPATH=src python checks/check_registry.py [--out checks/reports/registry.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from representation_analysis.registry import DuplicateName, Registry, UnknownName
    from representation_analysis import registry as shared_registries
    from representation_analysis.cohorts import base as cohort_base
    from representation_analysis.cohorts import labels as cohort_labels
    from representation_analysis.encoders import registry as encoder_registry

    results = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        results.append({"case": name, "passed": bool(passed), "detail": detail})

    # ---- the successes ---------------------------------------------------------------------------
    shelf: Registry = Registry("widget")

    @shelf.register("explicit")
    class Explicit:
        pass

    @shelf.register()
    class Implicit:
        name = "implicit"

    record("explicit name retrievable", shelf.get("explicit") is Explicit)
    record("name attribute retrievable", shelf.get("implicit") is Implicit)
    record("decorator returns the class unchanged",
           Explicit.__name__ == "Explicit" and isinstance(Explicit, type))
    record("instantiate constructs", isinstance(shelf.instantiate("explicit"), Explicit))
    record("len and contains", len(shelf) == 2 and "explicit" in shelf)

    # ---- the refusals, which are the point -------------------------------------------------------
    try:
        @shelf.register()
        class Nameless:
            pass
        record("unnamed entry refused", False, "it was accepted")
    except ValueError as error:
        record("unnamed entry refused", True, type(error).__name__)

    try:
        @shelf.register("explicit")
        class Impostor:
            pass
        record("duplicate name refused", False, "it was accepted")
    except DuplicateName as error:
        record("duplicate name refused", True, type(error).__name__)

    record("duplicate did not overwrite", shelf.get("explicit") is Explicit)

    try:
        shelf.add("explicit", Explicit)
        record("re-adding the same object is a no-op", True)
    except DuplicateName:
        record("re-adding the same object is a no-op", False, "it raised")

    try:
        shelf.get("absent")
        record("unknown name refused", False, "it returned something")
    except UnknownName as error:
        record("unknown name refused", True,
               "lists available" if "explicit" in str(error) else "message omits the available")

    # ---- enumeration is reproducible and isolated ------------------------------------------------
    unordered: Registry = Registry("thing")
    for name in ("zulu", "alpha", "mike"):
        unordered.add(name, type(name, (), {}))
    record("names() is sorted", unordered.names() == ["alpha", "mike", "zulu"],
           str(unordered.names()))

    snapshot = unordered.entries()
    snapshot.clear()
    record("entries() is a copy", len(unordered) == 3)

    record("describe() reports origin",
           shelf.describe()["entries"]["explicit"]["module"].startswith("__main__")
           or "check_registry" in shelf.describe()["entries"]["explicit"]["module"])

    record("cohorts share the dataset registry",
           cohort_base.datasets is shared_registries.datasets
           and len(shared_registries.datasets) == 4)
    record("label sources share their registry",
           cohort_labels.label_sources is shared_registries.label_sources
           and len(shared_registries.label_sources) >= 1)
    record("encoders share their registry",
           encoder_registry.encoders is shared_registries.encoders
           and len(shared_registries.encoders) == 16)

    # ---- report ----------------------------------------------------------------------------------
    failures = [r["case"] for r in results if not r["passed"]]
    for row in results:
        print("  %-4s  %-42s %s" % ("PASS" if row["passed"] else "FAIL", row["case"], row["detail"]))
    print("\n%d cases, %d failing" % (len(results), len(failures)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "registry", "n_cases": len(results), "n_failures": len(failures),
             "failures": failures, "cases": results}, indent=1, sort_keys=True))

    if failures:
        print("FAILED: %s" % ", ".join(failures))
        return 1
    print("PASS: the registry refuses what it must and enumerates reproducibly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
