#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Gather one array's results back into a single tree after they scattered across commits.

Run::

    PYTHONPATH=src:scripts python scripts/consolidate_outputs.py \\
        --sources out/<hashA> out/<hashB> out/<hashC> \\
        --target out/task2_final --out out/task2_final/CONSOLIDATION.json

The array scripts used to resolve their output directory from ``git rev-parse HEAD`` at task
start. Slurm reads a batch script at submit time but each task resolves that when it BEGINS, so a
commit landing mid-array sent later tasks somewhere else and split one array's results across two
trees. The scripts now pin the directory; this puts the already-scattered results back together.

**A name collision is a hard stop unless the bytes agree.** Two trees can each hold
``SAM_neck.json`` and there is no safe way to pick one by timestamp or by path order. If the two
copies are byte-identical the duplicate is harmless and the file is taken once; if they differ,
nothing is copied for that name and the run fails, because a silent choice between two different
results is exactly the failure this consolidation exists to prevent.

Nothing is deleted or moved: every source tree stays where it is. The manifest records, per file,
which source it came from and the commit that source directory is named for, so the README can
say which arm came from which commit without anyone re-deriving it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

SUBTREES = ("reports/radial_decoding", "reports/radial_2d", "results/radial_means",
            "results/radial_2d_means")


def digest(path: Path) -> str:
    got = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            got.update(block)
    return got.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    target = Path(args.target)
    found: dict = {}
    for source in args.sources:
        root = Path(source)
        commit = root.name
        for subtree in SUBTREES:
            folder = root / subtree
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if not path.is_file():
                    continue
                key = "%s/%s" % (subtree, path.name)
                found.setdefault(key, []).append(
                    {"path": path, "commit": commit, "md5": digest(path),
                     "bytes": path.stat().st_size})

    conflicts, copied, duplicates = [], [], []
    for key, holders in sorted(found.items()):
        digests = {h["md5"] for h in holders}
        if len(digests) > 1:
            conflicts.append({"file": key,
                              "copies": [{"commit": h["commit"], "md5": h["md5"],
                                          "bytes": h["bytes"]} for h in holders]})
            continue
        if len(holders) > 1:
            duplicates.append({"file": key, "md5": holders[0]["md5"],
                               "commits": [h["commit"] for h in holders]})
        chosen = holders[0]
        destination = target / key
        if not args.dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not (destination.exists() and digest(destination) == chosen["md5"]):
                shutil.copy2(chosen["path"], destination)
        copied.append({"file": key, "from_commit": chosen["commit"], "md5": chosen["md5"],
                       "bytes": chosen["bytes"],
                       "also_in": [h["commit"] for h in holders[1:]]})

    by_commit: dict = {}
    for entry in copied:
        by_commit.setdefault(entry["from_commit"], []).append(entry["file"])

    report = {"target": str(target), "sources": list(args.sources),
              "n_files": len(copied), "n_conflicts": len(conflicts),
              "n_identical_duplicates": len(duplicates),
              "files_by_source_commit": {k: sorted(v) for k, v in sorted(by_commit.items())},
              "identical_duplicates": duplicates, "conflicts": conflicts, "files": copied,
              "rule": ("a name present in two sources is taken once when the bytes agree, and is "
                       "a hard failure when they do not")}
    if args.out and not args.dry_run:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))

    for commit, files in sorted(by_commit.items()):
        print("%s  %d file(s)" % (commit[:7], len(files)), flush=True)
    print("\n%d files consolidated, %d identical duplicates, %d conflicts"
          % (len(copied), len(duplicates), len(conflicts)), flush=True)
    for entry in duplicates:
        print("  duplicate (identical): %s in %s"
              % (entry["file"], ", ".join(c[:7] for c in entry["commits"])), flush=True)
    for entry in conflicts:
        print("  CONFLICT: %s differs between %s"
              % (entry["file"],
                 ", ".join("%s=%s" % (c["commit"][:7], c["md5"][:8]) for c in entry["copies"])),
              flush=True)
    if conflicts:
        print("\nCONSOLIDATION_FAILED", flush=True)
        return 1
    print("\nCONSOLIDATION_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
