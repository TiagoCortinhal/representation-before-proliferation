# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every attribute a script reaches for on a public class, resolved against that class.

Written after the second failure of the same kind. Moving the scripts onto the class API swapped
``GroupedProbe`` for ``ProbeSuite``, and ``ProbeSuite`` had no ``label``: six scripts write
``probe.label`` into their result JSON. Nothing could see it. The module imports, the class
constructs, pyflakes is satisfied -- an attribute on an instance is resolved when the line RUNS,
and that line is the write, after every encoder has been probed. An eleven-hour extraction would
have ended in ``AttributeError`` at the last step.

The earlier equivalence check did not cover it either: it compared the retired helpers' numeric
behaviour, and ``label`` is a string in the result schema rather than a number.

**What it does.** Two scans.

Classes: find local variables assigned from a public class -- ``probe = ProbeSuite()``,
``source = FrameSource(config)`` -- and resolve every attribute taken off them.

Modules: find ``from representation_analysis... import x as y`` and ``import ... as y``, then
resolve every ``y.ATTR`` against the imported module. This half was added after a THIRD instance
of the same failure: ``run_random_networks.py`` read ``rn.CHANCE_OF``, a module constant replaced
during the port by ``rn.chances()``. Same silence as ``probe.label`` -- the import resolves, the
module loads, and the missing name is reached only when the result is assembled.

**What it deliberately does not do.** It follows single assignment of a bare constructor call and
nothing else: no reassignment, no attributes of attributes, no values returned from functions, no
containers. A general version is type inference, and one that guessed would report attributes that
are fine and be switched off. Narrow and certain beats broad and ignored; the pattern it does
cover is how every one of these scripts is written.

Attributes reached through ``getattr`` and anything set on an instance after construction are
invisible to it, so a pass here is not proof the script runs.

    PYTHONPATH=src python checks/check_public_api_surface.py [--out checks/reports/api_surface.json]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KNOWN_BROKEN = {
    "scripts/run_adaptation.py",
    "scripts/run_brain_subplane.py",
    "scripts/run_cka.py",
    "scripts/run_crop_retention.py",
    "scripts/run_leace_diagnostic.py",
    "scripts/run_pixel_convergence.py",
    "scripts/run_robustness_row.py",
    "scripts/run_stitch_matrix.py",
}
"""Scripts that called generation-A module functions and were ALREADY broken in release v1.0.

Not an exemption and not a fix. These eight call ``stitching.whitened``, ``patient_folds``,
``within_cell_cka``, ``all_groupings``, ``MatrixBuilder`` and friends as module-level functions.
In the refactored module they are methods on ``Stitching``; four of them --
``within_cell_cka``, ``within_cell_overlap``, ``all_groupings``, ``MatrixBuilder`` -- exist
nowhere in the live tree at all, only in the frozen ``legacy/experiments/stitching.py``, which
live code must not import because its isolation is what ``legacy_manifest.py`` proves.

Verified pre-existing: the same calls fail identically against the untouched v1.0 source. The
original breakage count of 24 files was measured on IMPORTS only and therefore missed these.

They are listed so that a NEW regression still turns this check red. A file removed from this set
must either resolve or be removed from the tree; a file added to it needs the same evidence of
being pre-existing.
"""

WATCHED = {
    "ProbeSuite": "representation_analysis.measures",
    "FrameSource": "representation_analysis.inputs",
    "CohortLabels": "representation_analysis.inputs",
    "ReleaseSpace": "representation_analysis.measures",
    "Resampler": "representation_analysis.measures",
    "Similarity": "representation_analysis.measures",
    "Controls": "representation_analysis.experiments.frames.controls",
    "EncoderZoo": "representation_analysis.encoders",
    "Stitching": "representation_analysis.experiments.agreement.stitching",
    "EmbeddingCache": "representation_analysis.inputs",
}
"""The classes a script is expected to drive, and where each one lives.

Listed rather than discovered: the point is the surface the scripts depend on, and a discovered
list would grow to include every internal dataclass, where an attribute that does not resolve is
usually a local variable this scan mis-attributed.
"""


def resolve_classes() -> dict:
    import importlib

    out = {}
    for name, module in WATCHED.items():
        try:
            out[name] = getattr(importlib.import_module(module), name)
        except Exception as error:
            out[name] = error
    return out


def resolve_targets(classes: dict) -> dict:
    """For each class, the object attributes are resolved against, and how it was obtained.

    An INSTANCE wherever one can be built, because the attributes these scripts use are mostly set
    in ``__init__``: ``ProbeSuite.probes`` and ``Stitching.width`` do not exist on the class and
    are perfectly valid on an object. Resolving against the class reported six such accesses as
    missing on the first run -- a checker that cries wolf on correct code gets switched off, which
    would have cost the real finding it was written for.

    Every watched class takes an optional ``Config`` and constructs nothing heavy, so this is
    cheap. A class that cannot be built here falls back to the class itself, and the report says
    which mode each one used so a pass is not read as stronger than it is.
    """
    from representation_analysis import Config

    config = Config()
    targets = {}
    for name, owner in classes.items():
        for attempt in (lambda o=owner: o(config), lambda o=owner: o()):
            try:
                targets[name] = {"object": attempt(), "mode": "instance"}
                break
            except Exception:
                continue
        else:
            targets[name] = {"object": owner, "mode": "class"}
    return targets


def scan_modules(path: Path) -> list:
    """Attributes taken off a module imported from this package, in one file."""
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return []

    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module \
                and node.module.startswith("representation_analysis"):
            for alias in node.names:
                full = "%s.%s" % (node.module, alias.name)
                bound[alias.asname or alias.name] = full
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("representation_analysis"):
                    bound[alias.asname or alias.name.split(".")[0]] = alias.name

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id in bound:
            found.append({"module": bound[node.value.id], "binding": node.value.id,
                          "attribute": node.attr, "line": node.lineno})
    return found


def resolve_module_attribute(module_path: str, attribute: str):
    """Whether ``module_path`` -- itself possibly a module OR a symbol -- carries ``attribute``.

    ``from x import y`` binds either a submodule or a value, and which one is not knowable from
    the syntax. Both are tried, and anything that is not a module is skipped rather than reported:
    a class imported this way is covered by the class scan, and guessing here is how a checker
    starts reporting correct code.
    """
    import importlib
    import types

    try:
        target = importlib.import_module(module_path)
    except Exception:
        head, _, leaf = module_path.rpartition(".")
        try:
            target = getattr(importlib.import_module(head), leaf)
        except Exception:
            return None
    if not isinstance(target, types.ModuleType):
        return None
    return hasattr(target, attribute)


def scan(path: Path, classes: dict) -> list:
    """Attribute accesses on variables assigned from a watched class, in one file."""
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return []

    bound: dict[str, str] = {}
    reassigned: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        value = node.value
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                and value.func.id in classes:
            if target.id in bound and bound[target.id] != value.func.id:
                reassigned.add(target.id)
            bound[target.id] = value.func.id
        elif target.id in bound:
            # Rebound to something else; stop trusting the name entirely.
            reassigned.add(target.id)

    for name in reassigned:
        bound.pop(name, None)

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id in bound:
            found.append({"variable": node.value.id, "cls": bound[node.value.id],
                          "attribute": node.attr, "line": node.lineno})
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    classes = resolve_classes()
    broken = [(n, c) for n, c in classes.items() if isinstance(c, Exception)]
    if broken:
        for name, error in broken:
            print("  FAIL  %s could not be imported: %r" % (name, error))
        return 1

    targets = resolve_targets(classes)
    files = sorted(list((ROOT / "scripts").rglob("*.py")) + list((ROOT / "checks").rglob("*.py")))
    accesses, failures = [], []
    for path in files:
        for hit in scan(path, classes):
            target = targets[hit["cls"]]
            ok = hasattr(target["object"], hit["attribute"])
            hit["resolved_against"] = target["mode"]
            hit["file"] = str(path.relative_to(ROOT))
            hit["resolved"] = ok
            accesses.append(hit)
            if not ok:
                failures.append(hit)

    module_accesses, module_failures = [], []
    for path in files:
        for hit in scan_modules(path):
            ok = resolve_module_attribute(hit["module"], hit["attribute"])
            if ok is None:
                continue
            hit["file"] = str(path.relative_to(ROOT))
            hit["resolved"] = ok
            hit["known_broken"] = hit["file"] in KNOWN_BROKEN
            module_accesses.append(hit)
            if not ok:
                module_failures.append(hit)
    regressions = [h for h in module_failures if not h["known_broken"]]
    carried = [h for h in module_failures if h["known_broken"]]
    failures = failures + regressions

    by_class: dict[str, set] = {}
    for hit in accesses:
        by_class.setdefault(hit["cls"], set()).add(hit["attribute"])
    for name in sorted(by_class):
        print("  %-16s %2d distinct attributes used  (against the %s)"
              % (name, len(by_class[name]), targets[name]["mode"]))
    print("  %-16s %2d module attributes used" % ("(modules)", len(module_accesses)))
    for hit in failures:
        owner = hit.get("cls") or hit.get("module")
        print("  FAIL  %s:%d  %s.%s does not exist"
              % (hit["file"], hit["line"], owner, hit["attribute"]))

    if carried:
        by_file: dict[str, int] = {}
        for hit in carried:
            by_file[hit["file"]] = by_file.get(hit["file"], 0) + 1
        print("\n  pre-existing v1.0 breakage, carried and not counted as regressions:")
        for name in sorted(by_file):
            print("      %-42s %d unresolved call(s)" % (name, by_file[name]))

    print("\n%d class + %d module attribute accesses resolved across %d files"
          % (len(accesses), len(module_accesses), len(files)))
    print("%d regressions, %d pre-existing" % (len(failures), len(carried)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "public_api_surface", "n_accesses": len(accesses),
             "n_failures": len(failures), "failures": failures,
             "n_pre_existing": len(carried), "pre_existing": carried,
             "attributes_by_class": {k: sorted(v) for k, v in by_class.items()},
             "resolved_against": {k: v["mode"] for k, v in targets.items()}},
            indent=1, sort_keys=True))

    if failures:
        return 1
    print("PASS: no new regression; the %d pre-existing v1.0 failures are listed above"
          % len(carried))
    return 0


if __name__ == "__main__":
    sys.exit(main())
