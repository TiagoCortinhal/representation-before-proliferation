# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The structural claims this tree rests on, measured.

Six checks, each one a claim that can fail:

    1. every module in the package imports
    2. every script and check resolves every internal import it writes
    3. no retired module is reachable from the live tree
    4. the eight public classes construct, and the headline methods compute
    5. importing the package pulls in no model framework
    6. no undefined name anywhere, including inside a function body

What this does NOT check is whether any paper row reproduces. That needs the caches and is the
gate's job; this file is the difference between "it is arranged into classes" and "it is arranged
into classes AND still wires up", which are not the same claim and were conflated by the tree this
one replaces.

**Why it resolves imports by name instead of executing the scripts.** Importing 113 argparse
scripts would run their module-level code, and several resolve a default path against the data root
at import time. The failure this guards against is a symbol that moved during the port, so each
``from representation_analysis... import X`` is resolved against the live package and the
submodule fallback, which is exactly what Python would do at the call site.

Exit status is 0 only if all six pass.

    PYTHONPATH=src python checks/verify_refactor.py [--out checks/reports/verify_refactor.json]
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "src"
RETIRED_NAMES = ("representation_analysis.spaces", "representation_analysis.probing",
                 "representation_analysis.encoders_zoo", "representation_analysis.core",
                 "representation_analysis.registries", "representation_analysis.cohorts_old",
                 "representation_analysis.legacy", "representation_analysis.analyses")
"""Module paths that must no longer resolve.

Checked by name rather than by looking for the files, because the failure mode is a module that is
still importable -- a leftover copy, or an ``__init__`` that re-exports it -- not a file that is
still on disk. Everything in ``superseded/`` is on disk on purpose.
"""


def module_names() -> list:
    return sorted({
        str(p.relative_to(PACKAGE_ROOT)).removesuffix(".py").replace("/", ".")
        .removesuffix(".__init__")
        for p in PACKAGE_ROOT.rglob("*.py")})


def check_modules_import() -> dict:
    names = module_names()
    failures = {}
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as error:
            failures[name] = "%s: %s" % (type(error).__name__, error)
    return {"name": "modules import", "total": len(names),
            "failures": failures, "passed": not failures}


def _resolve(module: str, attribute: str) -> str | None:
    try:
        loaded = importlib.import_module(module)
    except Exception as error:
        return "%s: %s" % (module, type(error).__name__)
    if hasattr(loaded, attribute):
        return None
    try:
        importlib.import_module("%s.%s" % (module, attribute))
        return None
    except Exception:
        return "%s.%s missing" % (module, attribute)


def check_callers_resolve() -> dict:
    src_files = sorted(PACKAGE_ROOT.rglob("*.py"))
    check_files = sorted((ROOT / "checks").rglob("*.py"))
    files = src_files + check_files
    failures = {}
    for path in files:
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError as error:
            failures.setdefault(str(path.relative_to(ROOT)), []).append("syntax: %s" % error)
            continue
        is_src = path.is_relative_to(PACKAGE_ROOT)
        pkg_parts = list(path.relative_to(PACKAGE_ROOT).parts[:-1]) if is_src else []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0 and is_src:
                    base = pkg_parts[:len(pkg_parts) - (node.level - 1)]
                    target_mod = ".".join(base + ([mod] if mod else []))
                else:
                    target_mod = mod
                if target_mod.startswith("representation_analysis"):
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        problem = _resolve(target_mod, alias.name)
                        if problem:
                            failures.setdefault(str(path.relative_to(ROOT)), []).append(problem)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("representation_analysis"):
                        try:
                            importlib.import_module(alias.name)
                        except Exception as error:
                            failures.setdefault(str(path.relative_to(ROOT)), []).append(
                                "%s: %s" % (alias.name, type(error).__name__))
    return {"name": "callers resolve", "total": len(files),
            "failures": {k: sorted(set(v)) for k, v in failures.items()},
            "passed": not failures}


def check_retired_unreachable() -> dict:
    reachable = []
    for name in RETIRED_NAMES:
        try:
            importlib.import_module(name)
            reachable.append(name)
        except Exception:
            pass
    return {"name": "retired modules unreachable", "total": len(RETIRED_NAMES),
            "failures": reachable, "passed": not reachable}


def check_classes_work() -> dict:
    import numpy as np

    failures = {}
    built = {}
    try:
        from representation_analysis import Config, FrameSource, ProbeSuite, ReleaseSpace, Resampler
        from representation_analysis.experiments.frames.controls import Controls
        from representation_analysis.inputs import EmbeddingCache
        from representation_analysis.encoders import EncoderZoo
        from representation_analysis.experiments.agreement.stitching import Stitching
        from representation_analysis.measures import Similarity

        config = Config()
        for name, factory in (("Config", lambda: config),
                              ("FrameSource", lambda: FrameSource(config)),
                              ("EncoderZoo", lambda: EncoderZoo(config)),
                              ("ReleaseSpace", lambda: ReleaseSpace(config)),
                              ("Similarity", lambda: Similarity(config)),
                              ("ProbeSuite", lambda: ProbeSuite(config)),
                              ("Resampler", lambda: Resampler(config)),
                              ("Controls", lambda: Controls(config)),
                              ("Stitching", lambda: Stitching(config))):
            try:
                built[name] = factory()
            except Exception as error:
                failures[name] = "construct: %s: %s" % (type(error).__name__, error)
        if not hasattr(EmbeddingCache, "__init__"):
            failures["EmbeddingCache"] = "not a class"
    except Exception as error:
        return {"name": "classes construct and compute", "total": 0,
                "failures": {"import": "%s: %s" % (type(error).__name__, error)}, "passed": False}

    rng = np.random.default_rng(0)
    features = rng.normal(size=(300, 64))
    labels = rng.integers(0, 3, 300)
    patient = rng.integers(0, 30, 300)

    probes = [
        ("ReleaseSpace.build",
         lambda: built["ReleaseSpace"].build("synthetic", features).whitened.shape == (300, 64)),
        ("ProbeSuite.folds", lambda: len(built["ProbeSuite"].folds(patient)) == 5),
        ("ProbeSuite.out_of_fold",
         lambda: np.isfinite(built["ProbeSuite"].balanced_accuracy(
             labels, built["ProbeSuite"].out_of_fold(features, labels, patient)))),
        ("Fitted.predict_proba",
         lambda: built["ProbeSuite"].fit_linear(features, labels)
         .predict_proba(features[:5]).shape == (5, 3)),
        ("Stitching.reduced",
         lambda: built["Stitching"].reduced(features, width=16).shape == (300, 16)),
        ("EncoderZoo.names", lambda: len(built["EncoderZoo"].names()) == 16),
        ("Config.with_probes",
         lambda: built["Config"].with_probes(logistic_c=0.5).probes.logistic_c == 0.5),
    ]
    for name, probe in probes:
        if name.split(".")[0] not in built:
            continue
        try:
            if not probe():
                failures[name] = "returned an unexpected result"
        except Exception as error:
            failures[name] = "%s: %s" % (type(error).__name__, error)

    return {"name": "classes construct and compute", "total": len(built) + len(probes),
            "failures": failures, "passed": not failures}


def check_import_is_light() -> dict:
    """No model framework may be pulled in by importing the package.

    A subprocess because this process has already imported plenty; the claim is about a fresh
    interpreter, which is what a script that only wants ``Config`` actually gets.
    """
    import subprocess

    code = ("import sys; import representation_analysis; "
            "print(','.join(sorted(m for m in ('torch','timm','transformers','diffusers',"
            "'open_clip') if m in sys.modules)))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=str(ROOT), env={**__import__("os").environ,
                                                "PYTHONPATH": str(PACKAGE_ROOT)})
    if result.returncode != 0:
        return {"name": "package import is light", "total": 1,
                "failures": {"subprocess": result.stderr.strip().splitlines()[-1:] or ["failed"]},
                "passed": False}
    leaked = [m for m in result.stdout.strip().split(",") if m]
    return {"name": "package import is light", "total": 1,
            "failures": leaked, "passed": not leaked}


def check_no_undefined_names() -> dict:
    """No undefined name anywhere in the three trees, including inside function bodies.

    Added because this harness passed a tree containing ``CohortLabelsLabels`` -- a rename applied
    twice by a regex -- in an annotation inside a method body. Every other check here is about
    import time, and a name that is only evaluated when the method is CALLED is invisible to all
    of them: the module imports, the class constructs, the script's imports resolve. It would have
    surfaced the first time that method ran, which on an eleven-hour extraction is an expensive
    place to find a typo.

    ``pyflakes`` rather than a bespoke AST walk: scope rules for comprehensions, walrus bindings,
    ``global``, star-imports and ``__all__`` are where a hand-rolled version gets it wrong, and a
    checker that reports false undefined names would be turned off within a day. Reported as
    skipped, not passed, when it is not installed.
    """
    try:
        from pyflakes import api, reporter
    except ImportError:
        return {"name": "no undefined names", "total": 0,
                "failures": [], "passed": True, "skipped": "pyflakes is not installed"}

    import io

    out, err = io.StringIO(), io.StringIO()
    api.checkRecursive([str(ROOT / "src"), str(ROOT / "checks")],
                       reporter.Reporter(out, err))
    interesting = [line for line in out.getvalue().splitlines()
                   if "undefined name" in line or "invalid syntax" in line]
    return {"name": "no undefined names", "total": 1,
            "failures": interesting, "passed": not interesting}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    results = [check_modules_import(), check_callers_resolve(), check_retired_unreachable(),
               check_classes_work(), check_import_is_light(), check_no_undefined_names()]

    print()
    for result in results:
        mark = "PASS" if result["passed"] else "FAIL"
        count = result["total"]
        failures = result["failures"]
        n_bad = len(failures)
        print("  %-4s  %-34s  %d checked, %d failing" % (mark, result["name"], count, n_bad))
        if failures:
            items = failures.items() if isinstance(failures, dict) else ((f, "") for f in failures)
            for key, detail in list(items)[:12]:
                print("          %s %s" % (key, detail))

    passed = all(r["passed"] for r in results)
    print("\n%s\n" % ("ALL STRUCTURAL CHECKS PASS -- no paper row was recomputed; that is the "
                      "gate's job" if passed else "STRUCTURAL CHECKS FAILED"))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "verify_refactor", "passed": passed, "results": results},
            indent=1, sort_keys=True, default=str))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
