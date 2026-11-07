# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Every cohort's name, directory and cache, cross-checked against the manifest and the disk.

This is the check that the retired tables did not have, and their absence is why all three of
them were wrong at once. ``config.COHORT_DIRECTORIES`` named ``FETAL_PLANES`` where the class
reads ``FETAL_PLANES_ZENODO``, keyed the five-country set ``AFRICAN`` where its released name is
``AFRICAN_PLANES``, and pointed UCL at ``UCL`` where the data sits several directories down. In
the other direction ``cohorts.ucl.UCL.cache`` named the FIRST of two UCL no-text cache
generations while the manifest and the experiment module both name the second.

Four claims, per cohort:

    1. the registry key equals the class's own ``name``        -- so a cohort is one thing
    2. ``cache`` equals the manifest's ``source_directory_name`` for that cohort at the
       cohort's own declared ``condition``                    -- the manifest is the arbiter
    3. ``cache`` is not a cache the manifest records as REFUSED -- ``afr_emb`` is the unmasked
       African set and was once served silently by a raw-cache default
    4. ``directory`` exists under the data root                -- the only check available for
       directories, which the manifest does not record

**Claim 4 needs the datasets.** It is skipped, and reported as skipped rather than passed, when
``ACQAUDIT_DATA`` does not hold the cohort directories -- which is the case on any host that only
has the code. A skipped claim is not a passing one and the exit status says so only if a claim
actually failed.

    PYTHONPATH=src python checks/check_cohort_metadata.py [--out checks/reports/cohort_metadata.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def manifest_caches(manifest: dict) -> dict:
    """(cohort, condition) -> its current cache record, from the manifest's ``caches`` section.

    Keyed by BOTH, because the condition is half a cache's identity and is not the same for every
    cohort: the three text-bearing cohorts resolve to their text-filled caches and HC18, which has
    no burnt-in annotation, resolves to ``none``. Assuming ``no-text`` here refused HC18's correct
    cache for want of a record that was never going to exist under that name.
    """
    out = {}
    for record in manifest.get("caches", {}).values():
        if record.get("status") == "current":
            out[(record.get("cohort"), record.get("condition"))] = record
    return out


def refused_names(manifest: dict) -> dict:
    """Cache directory name -> why it is refused."""
    return {record.get("source_directory_name"): record.get("note", "")
            for record in manifest.get("caches", {}).values()
            if record.get("status") == "refused"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from representation_analysis import config
    from representation_analysis.cohorts.base import datasets

    book = config.manifest()
    pinned = manifest_caches(book)
    refused = refused_names(book)
    data_root = config.Paths().data

    rows = []
    for name in datasets.names():
        cohort = datasets.get(name)
        row = {"cohort": name, "class": cohort.__qualname__,
               "declared_cache": cohort.cache, "declared_directory": cohort.directory,
               "claims": {}}

        row["claims"]["registry key equals class name"] = {
            "passed": cohort.name == name,
            "detail": "registry %r, class %r" % (name, cohort.name)}

        condition = getattr(cohort, "condition", "no-text")
        row["condition"] = condition
        record = pinned.get((name, condition))
        if record is None:
            row["claims"]["cache pinned in manifest"] = {
                "passed": False,
                "detail": "no current %r cache record for %r; manifest has %s"
                          % (condition, name,
                             ", ".join("%s/%s" % k for k in sorted(pinned) if k[0]) or "none")}
        else:
            expected = record.get("source_directory_name")
            row["claims"]["cache matches manifest"] = {
                "passed": cohort.cache == expected,
                "detail": "class %r, manifest %r" % (cohort.cache, expected)}
            row["manifest_cache"] = expected
            row["manifest_digest"] = record.get("directory_md5")

        row["claims"]["cache is not a refused one"] = {
            "passed": cohort.cache not in refused,
            "detail": refused.get(cohort.cache, "not refused")[:120]}

        directory = data_root / cohort.directory
        has_any_cohort_dir = data_root.is_dir() and any(
            (data_root / datasets.get(n).directory).is_dir() for n in datasets.names()
        )
        if has_any_cohort_dir:
            row["claims"]["directory exists under the data root"] = {
                "passed": directory.is_dir(),
                "detail": str(directory)}
        else:
            row["claims"]["directory exists under the data root"] = {
                "passed": None,
                "detail": "SKIPPED: cohort raw image directories are absent under %s on this host" % data_root}

        # The resolver every caller now goes through must agree with the declaration.
        resolved = config.Paths().cohort_cache(name)
        row["claims"]["resolver agrees with the declaration"] = {
            "passed": resolved.name == cohort.cache,
            "detail": "cohort_cache(%r) -> %s" % (name, resolved.name)}

        rows.append(row)

    failures, skipped = [], []
    for row in rows:
        for claim, got in row["claims"].items():
            label = "%s: %s" % (row["cohort"], claim)
            if got["passed"] is None:
                skipped.append(label)
            elif not got["passed"]:
                failures.append(label)

    for row in rows:
        print("  %s  (%s)" % (row["cohort"], row["class"]))
        print("      cache     %s%s" % (row["declared_cache"],
                                        "" if "manifest_cache" not in row
                                        else "   manifest: %s" % row["manifest_cache"]))
        print("      directory %s" % row["declared_directory"])
        print("      condition %s" % row.get("condition"))
        for claim, got in row["claims"].items():
            mark = "SKIP" if got["passed"] is None else ("ok  " if got["passed"] else "FAIL")
            print("      %s  %-42s %s" % (mark, claim, got["detail"]))
    print("\n%d cohorts, %d claims failing, %d skipped"
          % (len(rows), len(failures), len(skipped)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "cohort_metadata", "n_cohorts": len(rows),
             "n_failures": len(failures), "failures": failures,
             "n_skipped": len(skipped), "skipped": skipped,
             "data_root": str(data_root), "cohorts": rows}, indent=1, sort_keys=True, default=str))

    if failures:
        print("FAILED: %s" % "; ".join(failures))
        return 1
    print("PASS: the classes, the registry and the manifest agree%s"
          % (" (%d claims skipped for want of the datasets)" % len(skipped) if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
