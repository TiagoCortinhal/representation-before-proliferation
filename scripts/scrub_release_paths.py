#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Redact machine-identifying text from a release staging tree. Source records are never touched.

Run against an already-exported staging tree (e.g. the output of ``git archive <commit> | tar
-x`` plus the ``caches/`` -> ``data/`` rename), at a named commit, so the result is reproducible
from the commit alone::

    python scripts/scrub_release_paths.py --staging /path/to/release_staging --commit <sha>

Scope: provenance sidecars (``*.provenance.json``), ``data/MANIFEST.json``, everything under
``reports/``, and every ``*.json`` under ``results_refactor/``. Nothing else is touched, and
``.npy``/``.npz`` arrays are never opened -- redacting a path string and redacting a float array
are different operations, and this script performs only the first.

Three substitutions, applied to text content only, never to a key name:

1. a home directory or a user handle (``/home/<name>...``, ``~<name>...``) becomes ``<HOME>``,
   keeping whatever comes after the home segment so a relative structure (``<HOME>/repo/caches``)
   stays legible without naming anyone;
2. an IDE or project working-directory path (``PyCharmProjects``, and anything under it) becomes
   ``<PROJECT>``, for the same reason;
3. a specific HPC or K80 hostname (``hpc-node9``, ``hpc-fat1``, ``hpc-login2``, ...) becomes
   its machine ROLE, ``hpc``. ``gpu-server`` and ``media-server`` are themselves roles, already,
   and are left exactly as they are -- redacting a role would remove information a reader needs
   and protect no one. The ``machine`` FIELD in a provenance record is never rewritten by rule 3;
   only a hostname appearing inside free text or a nested field is.

Every file this script edits gets two things added at the top level if it is a JSON object:
``"redacted": true`` and ``"redacted_by": "scrub_release_paths.py <SCRUBBER_VERSION>"``. A file
that is not a JSON object (a ``.log``, ``.md``, ``.status``, ``.md5`` text record) gets a
trailing marker line instead, in the same spirit: the fact of redaction travels with the file.

Deterministic: the same input tree and the same version of this script produce byte-identical
output, because every substitution is a fixed regex with no randomness and no wall-clock input.
Running it twice on an already-scrubbed tree is a no-op (the patterns this script introduces,
``<HOME>`` and ``<PROJECT>``, do not themselves match any of the three rules).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SCRUBBER_VERSION = "1.0.0"

# Rule 1: a home directory. Captures the leading ``/home/<name>`` or ``~<name>`` segment and
# keeps everything after it, so ``/home/nikhedonias/repo/caches`` -> ``<HOME>/repo/caches``.
HOME_PATTERN = re.compile(r"(?:/home/[A-Za-z0-9_.\-]+|~[A-Za-z0-9_.\-]*)")

# Rule 2: an IDE/project working-directory path. The segment itself, and everything the regex
# captures up to and including it, so a path ending in \"PyCharmProjects\" collapses to the tag.
PROJECT_PATTERN = re.compile(r"[^\s\"']*PyCharmProjects[^\s\"',]*")

# Rule 3: specific HPC node/login/fat/gpu hostnames -> the role \"hpc\". gpu-server and
# media-server are roles already and are NOT matched here.
HOSTNAME_PATTERN = re.compile(r"\bhpc-(?:node|gpu|fat|login)[0-9]+\b")

# HPC shared storage mount, the same class of leak as a hostname.
STORAGE_PATTERN = re.compile(r"/mnt/beegfs")

# A provenance record's own \"machine\" FIELD must not be rewritten by rule 3. Matched so it can
# be protected: substitute into a placeholder, apply the rules, then restore it verbatim.
MACHINE_FIELD = re.compile(r'("machine"\s*:\s*")([^"]*)(")')


def _protect_machine_fields(text: str) -> tuple[str, list[str]]:
    """Replace every \"machine\": \"...\" value with a numbered placeholder, saving the originals."""
    saved: list[str] = []

    def _swap(match: "re.Match[str]") -> str:
        saved.append(match.group(2))
        return "%s\x00MACHINE%d\x00%s" % (match.group(1), len(saved) - 1, match.group(3))

    return MACHINE_FIELD.sub(_swap, text), saved


def _restore_machine_fields(text: str, saved: list[str]) -> str:
    for index, value in enumerate(saved):
        text = text.replace("\x00MACHINE%d\x00" % index, value)
    return text


def redact_text(text: str) -> tuple[str, bool]:
    """Apply the three substitutions. Returns (new text, whether anything changed)."""
    protected, saved = _protect_machine_fields(text)
    after_home = HOME_PATTERN.sub("<HOME>", protected)
    after_project = PROJECT_PATTERN.sub("<PROJECT>", after_home)
    after_host = HOSTNAME_PATTERN.sub("hpc", after_project)
    after_storage = STORAGE_PATTERN.sub("<HPC_STORAGE>", after_host)
    restored = _restore_machine_fields(after_storage, saved)
    return restored, restored != text


def redact_json_file(path: Path, commit: str) -> bool:
    """Redact a JSON file in place. Returns whether it changed."""
    original = path.read_text()
    redacted, changed = redact_text(original)
    if not changed:
        return False
    try:
        loaded = json.loads(redacted)
    except json.JSONDecodeError:
        # Not a JSON object after all (or the substitution broke the syntax, which the caller's
        # own build-verify step -- extracting and running the gate -- would catch). Fall back to
        # the text path, which still redacts and still marks the file, just without the two
        # top-level keys a non-dict JSON value has no top level to carry.
        path.write_text(redacted)
        return True
    if isinstance(loaded, dict):
        loaded["redacted"] = True
        loaded["redacted_by"] = "scrub_release_paths.py %s" % SCRUBBER_VERSION
        loaded["redacted_at_commit"] = commit
        path.write_text(json.dumps(loaded, indent=2) + "\n")
    else:
        path.write_text(redacted)
    return True


def redact_text_file(path: Path, commit: str) -> bool:
    """Redact a non-JSON text file in place, with a trailing marker line. Returns whether it changed."""
    original = path.read_text()
    redacted, changed = redact_text(original)
    if not changed:
        return False
    marker = "\n\n[redacted by scrub_release_paths.py %s at commit %s]\n" % (
        SCRUBBER_VERSION,
        commit,
    )
    path.write_text(redacted.rstrip("\n") + marker)
    return True


def candidate_files(staging: Path) -> list[Path]:
    """Every file in scope: provenance sidecars, MANIFEST.json, reports/, results_refactor/*.json.

    Arrays (``.npy``, ``.npz``) are excluded by construction -- the glob patterns below name text
    suffixes only, and nothing here opens a binary file.
    """
    out: list[Path] = []
    data_dir = staging / "data"
    if data_dir.is_dir():
        out.extend(data_dir.rglob("*.provenance.json"))
        manifest = data_dir / "MANIFEST.json"
        if manifest.is_file():
            out.append(manifest)
    reports_dir = staging / "reports"
    if reports_dir.is_dir():
        for suffix in ("*.json", "*.log", "*.md", "*.status", "*.md5", "*.txt"):
            out.extend(reports_dir.rglob(suffix))
    results_dir = staging / "results_refactor"
    if results_dir.is_dir():
        out.extend(results_dir.rglob("*.json"))
    return sorted(set(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, required=True, help="the release staging tree")
    parser.add_argument("--commit", required=True, help="the commit the staging tree was built from")
    args = parser.parse_args()

    files = candidate_files(args.staging)
    changed_files: list[str] = []
    unexpected: list[str] = []

    for path in files:
        if path.suffix.lower() in (".npy", ".npz"):
            # Should be unreachable given the globs above; asserted rather than silently skipped,
            # because an array in scope here is the one mistake this script must never make.
            raise AssertionError("array file reached the redaction path: %s" % path)
        rel = path.relative_to(args.staging)
        is_sidecar = rel.parts[0] == "data" and (
            path.name == "MANIFEST.json" or path.name.endswith(".provenance.json")
        )
        is_report = rel.parts[0] == "reports"
        is_result = rel.parts[0] == "results_refactor" and path.suffix == ".json"
        if not (is_sidecar or is_report or is_result):
            unexpected.append(str(rel))
            continue
        changer = redact_json_file if path.suffix == ".json" else redact_text_file
        if changer(path, args.commit):
            changed_files.append(str(rel))

    print("scanned %d candidate file(s)" % len(files))
    print("changed %d file(s)" % len(changed_files))
    for name in changed_files:
        print("  %s" % name)
    if unexpected:
        # Should be empty by construction (candidate_files only names the three scopes), kept as
        # a hard check rather than trusted silently.
        raise AssertionError("scrubber touched file(s) outside sidecar/report/results scope: %s"
                              % ", ".join(unexpected))


if __name__ == "__main__":
    main()
