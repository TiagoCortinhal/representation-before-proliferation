#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Resolve the import closure of every ported module and every scratch script.

A module that imports something living only on the HPC is a module this repository cannot run,
and the failure arrives late: the import succeeds on the machine where the file happens to exist
and fails everywhere else. `cv_distances.py` and `cv_followup.py` were exactly that, found only
when a check reached for them.

So the closure is resolved statically, by reading the import statements rather than by executing
anything. Executing would be a stronger test and a worse one here: a module that needs a GPU, or
weights, or a cohort, would fail for reasons that have nothing to do with whether its imports
resolve, and the failures would drown the ones that matter.

Each import is classified:

    stdlib      in `sys.stdlib_module_names`
    installed   importable from the environment, with its file recorded
    local       a file in this repository
    MISSING     none of the above, so it lives somewhere outside the tree
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from pathlib import Path


def imported_names(path: Path) -> set:
    """Top-level module names a file imports, including inside functions.

    Function-scope imports count: several modules here import torch or sklearn lazily inside a
    method precisely so the module can be imported without them, and a scan that ignored those
    would report a closure smaller than the one a run actually needs.
    """
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError as why:
        return {"!SYNTAX_ERROR: %s" % why}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:                      # a relative import stays inside the package
                continue
            if node.module:
                found.add(node.module.split(".")[0])
    return found


EXPECTED_ELSEWHERE = {
    "acquisition_audit": "the frozen release tree; the scratch scripts import it by design and "
                         "are kept unchanged, so this is history rather than a dependency",
    "model": "MOFO's own repository, inserted on sys.path at load time from $MOFO_CODE; it is "
             "third-party code that is not vendored and must not be",
    "gdown": "an optional download helper used only by scripts/fetch_weights.py",
    "paddleocr": "the OCR engine behind the text detector; the masks it produced are shipped, "
                 "so nothing in this tree needs to run it again",
}
"""Imports that resolve nowhere and should not. Naming them here is the difference between a
scan that stays useful and one that reports the same seven lines until everyone ignores it."""


def classify(name: str, local: dict) -> tuple:
    if name.startswith("!"):
        return "syntax-error", name
    if name in sys.stdlib_module_names:
        return "stdlib", ""
    if name in local:
        return "local", str(local[name])
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        return "installed", str(getattr(spec, "origin", "") or "")
    if name in EXPECTED_ELSEWHERE:
        return "expected-elsewhere", EXPECTED_ELSEWHERE[name]
    return "MISSING", ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", nargs="+",
                    default=["src/representation_analysis", "scratch_midl", "checks", "scripts"])
    ap.add_argument("--out", default="checks/reports/import_closure.json")
    args = ap.parse_args()

    files = []
    for root in args.roots:
        files.extend(sorted(Path(root).rglob("*.py")))
    files = [f for f in files if "__pycache__" not in f.parts]

    # Every bare module name this repository can satisfy from its own files, so a scratch script
    # importing a sibling script is `local` rather than missing.
    local = {}
    for path in files:
        local.setdefault(path.stem, path)

    report = {"n_files": len(files), "roots": args.roots, "files": {}, "missing": {},
              "syntax_errors": []}
    for path in files:
        names = imported_names(path)
        rows = {}
        for name in sorted(names):
            kind, where = classify(name, local)
            rows[name] = {"kind": kind, "where": where}
            if kind == "MISSING":
                report["missing"].setdefault(name, []).append(str(path))
            elif kind == "syntax-error":
                report["syntax_errors"].append({"file": str(path), "detail": name})
        report["files"][str(path)] = rows

    print("%d files scanned" % len(files), flush=True)
    if report["syntax_errors"]:
        for row in report["syntax_errors"]:
            print("  SYNTAX  %s" % row["file"], flush=True)
    if report["missing"]:
        for name, where in sorted(report["missing"].items()):
            print("  MISSING %-24s needed by %d file(s): %s"
                  % (name, len(where), ", ".join(where[:3])), flush=True)
    else:
        print("  no missing imports", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
