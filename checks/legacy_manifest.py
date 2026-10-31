#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The unchanged-copy check for ``src/representation_analysis/legacy/``. Run::

    jobs_refactor/rf_run.sh legacy python checks/legacy_manifest.py \\
        --out checks/reports/legacy.json

The other five workers hand back an equivalence check, because they rewrote a release function
into a method and the only interesting question is whether the two still agree on a number.
``legacy/`` rewrote nothing. There is no new implementation to put beside an old one, so an
equivalence check there would compare a file with itself and pass for the wrong reason.

What is worth checking instead is the claim the directory is built on: that each file is the
release file, with the import lines and nothing else moved. So this undoes the repointing. It
substitutes each repointed import back to the line the release shipped, hashes the result, and
compares that against the md5 of the release original. A copy that matches after the substitution
differs from the release in exactly the lines listed below and in no others. A reformatted
docstring, a dropped unused import or a renamed variable all break the hash, which is the point:
the directory is a promise that these three analyses still run as they ran, and the promise has to
be falsifiable rather than asserted in a README.

Each substitution is required to appear exactly once. That catches the other direction of the same
mistake, a copy that was never repointed and would therefore import the release package if it
happened to be on the path, or a file whose import block was edited twice.

``ORIGINALS`` carries the md5 of every release file so the check runs where the release tree is
not present, which is anywhere but the lead's clone, since ``.release_source`` is ignored by git.
When the tree is present the recorded hash is checked against the file as well, so the recorded
values cannot drift into agreeing with a copy that both are wrong about.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

RELEASE = "release_0dbaf60"

DEFAULT_RELEASE_TREE = ".release_source"
"""Relative to the repository root. Overridable with --release-tree for a checkout elsewhere."""

LEGACY = Path("src/representation_analysis/legacy")

PACKAGE = "src/acquisition_audit"

NO_CHANGE: tuple = ()
"""Most copied files needed no substitution: their imports are relative and survived the move."""

MANIFEST: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    ("%s/environment.py" % PACKAGE, "environment.py", NO_CHANGE),
    ("%s/paths.py" % PACKAGE, "paths.py", NO_CHANGE),
    ("%s/fp_labels.py" % PACKAGE, "fp_labels.py", NO_CHANGE),
    ("%s/probing.py" % PACKAGE, "probing.py", NO_CHANGE),
    ("%s/spaces.py" % PACKAGE, "spaces.py", NO_CHANGE),
    ("%s/cohorts/__init__.py" % PACKAGE, "cohorts/__init__.py", NO_CHANGE),
    ("%s/cohorts/base.py" % PACKAGE, "cohorts/base.py", NO_CHANGE),
    ("%s/cohorts/african.py" % PACKAGE, "cohorts/african.py", NO_CHANGE),
    ("%s/cohorts/ucl.py" % PACKAGE, "cohorts/ucl.py", NO_CHANGE),
    ("%s/cohorts/fetal_planes.py" % PACKAGE, "cohorts/fetal_planes.py", NO_CHANGE),
    ("%s/cohorts/brain_subplanes.py" % PACKAGE, "cohorts/brain_subplanes.py", NO_CHANGE),
    ("%s/encoders/__init__.py" % PACKAGE, "encoders/__init__.py", NO_CHANGE),
    ("%s/encoders/registry.py" % PACKAGE, "encoders/registry.py", NO_CHANGE),
    ("%s/encoders/loading.py" % PACKAGE, "encoders/loading.py", NO_CHANGE),
    ("%s/encoders/dift.py" % PACKAGE, "encoders/dift.py", NO_CHANGE),
    ("%s/experiments/__init__.py" % PACKAGE, "experiments/__init__.py", NO_CHANGE),
    ("%s/experiments/lineage.py" % PACKAGE, "experiments/lineage.py", NO_CHANGE),
    ("%s/experiments/stitching.py" % PACKAGE, "experiments/stitching.py", NO_CHANGE),
    (
        "scripts/run_lineage.py",
        "scripts/run_lineage.py",
        (
            (
                "from acquisition_audit import environment",
                "from representation_analysis.legacy import environment",
            ),
            (
                "from acquisition_audit.experiments import lineage",
                "from representation_analysis.legacy.experiments import lineage",
            ),
        ),
    ),
    (
        "scripts/run_robustness_row.py",
        "scripts/run_robustness_row.py",
        (
            (
                "from acquisition_audit import environment, paths",
                "from representation_analysis.legacy import environment, paths",
            ),
            (
                "from acquisition_audit.encoders import registry",
                "from representation_analysis.legacy.encoders import registry",
            ),
            (
                "from acquisition_audit.experiments import stitching",
                "from representation_analysis.legacy.experiments import stitching",
            ),
            (
                "from acquisition_audit.fp_labels import add_labels_argument, load_fp_labels",
                "from representation_analysis.legacy.fp_labels import"
                " add_labels_argument, load_fp_labels",
            ),
            (
                "from acquisition_audit.probing import"
                " GroupedProbe, NestedProbe, balanced_accuracy",
                "from representation_analysis.legacy.probing import"
                " GroupedProbe, NestedProbe, balanced_accuracy",
            ),
            (
                "from acquisition_audit.spaces import restricted",
                "from representation_analysis.legacy.spaces import restricted",
            ),
        ),
    ),
    (
        "scripts/run_brain_subplane.py",
        "scripts/run_brain_subplane.py",
        (
            (
                "from acquisition_audit import environment, paths",
                "from representation_analysis.legacy import environment, paths",
            ),
            (
                "from acquisition_audit.cohorts import SUBPLANES, BrainSubplanes",
                "from representation_analysis.legacy.cohorts import SUBPLANES, BrainSubplanes",
            ),
            (
                "from acquisition_audit.encoders import registry",
                "from representation_analysis.legacy.encoders import registry",
            ),
            (
                "from acquisition_audit.experiments import stitching",
                "from representation_analysis.legacy.experiments import stitching",
            ),
            (
                "from acquisition_audit.fp_labels import add_labels_argument",
                "from representation_analysis.legacy.fp_labels import add_labels_argument",
            ),
            (
                "from acquisition_audit.probing import GroupedProbe, balanced_accuracy",
                "from representation_analysis.legacy.probing import"
                " GroupedProbe, balanced_accuracy",
            ),
        ),
    ),
)

ORIGINALS = {
    "src/acquisition_audit/environment.py": "cbbecbe63435f81f55edf6c3d5eb762c",
    "src/acquisition_audit/paths.py": "f6967b2fc43662458cc68d5751972d9c",
    "src/acquisition_audit/fp_labels.py": "3fd6e16dec15ce9b672174973a9c6c00",
    "src/acquisition_audit/probing.py": "810a3061c91643d9848c0a9b1fd5cc43",
    "src/acquisition_audit/spaces.py": "326653e6a7c265f675a816d524618689",
    "src/acquisition_audit/cohorts/__init__.py": "f3ae70409762eb3cd8979b3f4042446d",
    "src/acquisition_audit/cohorts/base.py": "25c6d95332b5b99ffa710d8f73898c9e",
    "src/acquisition_audit/cohorts/african.py": "d9d8fe1bc1b3d3ec29434e5b9d9e0caa",
    "src/acquisition_audit/cohorts/ucl.py": "5918aacc0f082e848bd3ff8e4af47e98",
    "src/acquisition_audit/cohorts/fetal_planes.py": "c2702d038a13eb27d26ab3cc54ccf869",
    "src/acquisition_audit/cohorts/brain_subplanes.py": "0ce028d16971c4edf606e9f5697bd5b8",
    "src/acquisition_audit/encoders/__init__.py": "2adf0ca926f374d7ad38624916eabd1a",
    "src/acquisition_audit/encoders/registry.py": "53b90170eae7035debea5289263d0d43",
    "src/acquisition_audit/encoders/loading.py": "308f5589c0ca3530c090736f5f2a71ef",
    "src/acquisition_audit/encoders/dift.py": "80e5cdfd417ea1241a9144dc02e3e35d",
    "src/acquisition_audit/experiments/__init__.py": "f4eb83f1ff6aab69ce34c6114f1fe131",
    "src/acquisition_audit/experiments/lineage.py": "703c034f68d00dbebdf4585cd0dbfe2a",
    "src/acquisition_audit/experiments/stitching.py": "9a6b7955866dac8edb791bbf568f9638",
    "scripts/run_lineage.py": "04e5b532cffd9861d8387d485a4b9416",
    "scripts/run_robustness_row.py": "91cb7d98f04e117ea65d0f7abc50c93f",
    "scripts/run_brain_subplane.py": "ee2391aaacea57959d6ba721db1b9b1b",
}
"""The md5 of every release file this directory copied, measured when it was copied."""


def digest(blob: bytes) -> str:
    return hashlib.md5(blob).hexdigest()


def revert(blob: bytes, substitutions) -> tuple[bytes, list[str]]:
    """The copy with its repointed imports put back, and whatever stopped that being possible."""
    problems = []
    for released, repointed in substitutions:
        found = blob.count(repointed.encode())
        if found != 1:
            problems.append("%r appears %d times, expected once" % (repointed, found))
            continue
        blob = blob.replace(repointed.encode(), released.encode())
    return blob, problems


def one_file(legacy_root: Path, release_tree: Path | None, record) -> dict:
    """One copied file: does it become the release file again when the imports are put back?"""
    release_path, legacy_path, substitutions = record
    expected = ORIGINALS[release_path]
    row = {
        "release": "%s:%s" % (RELEASE, release_path),
        "copy": str(legacy_root / legacy_path),
        "n_import_lines_changed": len(substitutions),
        "expected_md5": expected,
    }

    target = legacy_root / legacy_path
    if not target.exists():
        return {**row, "passed": False, "problems": ["the copy is missing"]}

    reverted, problems = revert(target.read_bytes(), substitutions)
    row["reverted_md5"] = digest(reverted)
    row["copy_md5"] = digest(target.read_bytes())

    if row["reverted_md5"] != expected:
        problems.append("reverted copy hashes %s, release original %s" % (row["reverted_md5"],
                                                                         expected))

    if release_tree is not None:
        original = release_tree / release_path
        if not original.exists():
            problems.append("no release file at %s" % original)
        else:
            measured = digest(original.read_bytes())
            row["release_md5_now"] = measured
            if measured != expected:
                problems.append("release file hashes %s, recorded %s" % (measured, expected))

    row["passed"] = not problems
    row["problems"] = problems
    return row


def unrecorded(legacy_root: Path) -> list[str]:
    """Python files under ``legacy/`` that the manifest does not account for.

    Without this the check is only as complete as the table, and a file added later without a
    manifest entry would be an unchecked file in a directory whose whole claim is that every file
    in it was checked.
    """
    recorded = {str(legacy_root / record[1]) for record in MANIFEST}
    return sorted(str(p) for p in legacy_root.rglob("*.py") if str(p) not in recorded)


def module_name(legacy_path: str) -> str:
    """The dotted name a copied file is imported under."""
    parts = legacy_path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["representation_analysis", "legacy", *parts])


def import_sweep() -> list[dict]:
    """Import every copied module and report what each one raised, running nothing.

    Separate from the hash comparison and off by default, because the two answer different
    questions and fail for different reasons: a hash mismatch means the copy was edited, an import
    error usually means the environment is missing a dependency the release pinned. Reporting them
    in one pass/fail would make a missing package look like a changed file.
    """
    import importlib

    out = []
    for record in MANIFEST:
        name = module_name(record[1])
        try:
            importlib.import_module(name)
            out.append({"module": name, "imported": True, "error": None})
        except Exception as exc:
            out.append(
                {
                    "module": name,
                    "imported": False,
                    "error": "%s: %s" % (type(exc).__name__, exc),
                }
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--release",
        default=DEFAULT_RELEASE_TREE,
        help="the %s tree, for the stronger comparison against the files rather than against "
        "the recorded hashes. Skipped when it is not on this machine" % RELEASE,
    )
    ap.add_argument("--legacy", type=Path, default=LEGACY)
    ap.add_argument(
        "--imports",
        action="store_true",
        help="also import every copied module, which needs the release's pinned pandas",
    )
    ap.add_argument("--out", type=Path, default=Path("checks/reports/legacy.json"))
    args = ap.parse_args()

    tree = Path(args.release)
    against_files = tree.is_dir()

    files = [one_file(args.legacy, tree if against_files else None, r) for r in MANIFEST]
    failed = [row for row in files if not row["passed"]]
    changed = sum(row["n_import_lines_changed"] for row in files)
    extra = unrecorded(args.legacy)

    report = {
        "check": "legacy_manifest",
        "claim": "every file under legacy/ is its release original with only the import lines "
        "below changed",
        "release": RELEASE,
        "release_tree": str(tree) if against_files else None,
        "compared_against": "the release files and the recorded md5" if against_files
        else "the recorded md5 only, the release tree is not on this machine",
        "n_files": len(files),
        "n_import_lines_changed": changed,
        "n_failed": len(failed),
        "files_not_in_the_manifest": extra,
        "passed": not failed and not extra,
        "files": files,
    }

    if args.imports:
        sweep = import_sweep()
        report["imports"] = {
            "n_modules": len(sweep),
            "n_failed": sum(1 for row in sweep if not row["imported"]),
            "passed": all(row["imported"] for row in sweep),
            "modules": sweep,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))

    print("legacy manifest against %s" % report["compared_against"])
    for row in files:
        print(
            "  %s %-58s %d import line(s)"
            % ("ok  " if row["passed"] else "FAIL", row["copy"], row["n_import_lines_changed"])
        )
        for problem in row["problems"]:
            print("       %s" % problem)
    for path in extra:
        print("  FAIL %s is under legacy/ and not in the manifest" % path)
    print(
        "%d files | %d import lines changed | %d failed | %s"
        % (len(files), changed, len(failed), "unchanged" if report["passed"] else "CHANGED")
    )

    if args.imports:
        print("imports:")
        for row in report["imports"]["modules"]:
            print(
                "  %s %-58s %s"
                % ("ok  " if row["imported"] else "FAIL", row["module"], row["error"] or "")
            )
        print(
            "%d modules | %d failed"
            % (report["imports"]["n_modules"], report["imports"]["n_failed"])
        )

    print("wrote %s" % args.out)
    bad = not report["passed"] or (args.imports and not report["imports"]["passed"])
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
