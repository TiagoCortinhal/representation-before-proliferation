#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Re-derive, from a bare clone, everything in the evidence-regime record that a clone can check.

``reports/<commit>/evidence_regime.json`` states how each cache cell merged at that commit was
*evidenced*: which cells predate the lane-status regime, which carry a status file, and which one
is admitted by a ruling rather than by evidence. The ``.provenance.json`` beside each array records
what produced it; neither it nor anything else in the repository records how it was *evidenced*,
which is why the record exists. This check keeps the record honest about the part it shares with
the repository.

What is re-derived here, per cell, from the committed bytes:

* the ``.npy`` header's declared shape and dtype against the file's own size, exactly -- a
  truncated array has a correct header and a short body, so a count of files proves nothing and
  the arithmetic does;
* the array's shape against the record's ``rows`` and ``dim``;
* the ``.provenance.json`` against the record's ``producing_commit``, ``head_at_write``,
  ``condition``, ``encoder`` and ``machine``;
* the record's own ``file_bytes`` and ``header_bytes`` against the file on disk. These cannot admit
  a bad array -- integrity is measured against the real file, above, not against the recorded count
  -- but in a record whose point is that every claim is checkable, a recorded number nothing reads
  is a claim with no check behind it.

What is **not** re-derivable and is therefore only asserted for internal consistency: the regime
itself. It is classified on the array's mtime at handover, and git does not preserve mtimes. The
record's ``mtime_CET`` is the only committed home of that fact. A clone can confirm the record is
self-consistent and agrees with the arrays; it cannot re-measure the boundary.

Unknown *keys* are a failure too, and for the same reason an unread field was. The cell schema
is declared here, in ``CELL_FIELDS``, not read off the record -- a schema taken from the thing
under test cannot reject it. A cell that gains a field nobody reads, loses one, or changes a
field's type fails here. This also makes a malformed check report itself as malformed: a tamper
control that edits ``produced_by_commit`` or ``shape`` -- neither of which this schema has -- is
told the key does not exist, instead of passing silently and reading as a hole in the check.

Unknown labels are a failure, never a default. The regime vocabulary is closed by the record's own
``regimes`` map, and a cell carrying anything else -- including the retired label
``post-11:25 (lane status)``, which once named a cell that has no status file -- fails here rather
than being admitted on a label no longer backed by anything.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402

ITEMSIZE = {"<f4": 4, "<f8": 8, "<i8": 8, "<i4": 4}

# The cell schema, declared here rather than derived from the record: a schema read off the thing
# under test cannot reject it. Each entry is (types, nullable).
CELL_FIELDS = {
    "cohort": ((str,), False),
    "condition": ((str,), False),
    "encoder": ((str,), False),
    "array": ((str,), False),
    "provenance_file": ((str,), False),
    "rows": ((int,), False),
    "dim": ((int,), False),
    "dtype": ((str,), False),
    "file_bytes": ((int,), False),
    "header_bytes": ((int,), False),
    "producing_commit": ((str,), False),
    "head_at_write": ((str,), True),
    "machine": ((str,), False),
    "accelerator": ((str,), False),
    "mtime_CET": ((str,), False),
    "regime": ((str,), False),
    "regime_id": ((str,), False),
    "lane_status": ((str,), True),
}

TOP_LEVEL_FIELDS = {
    "schema", "written_by", "title", "machine_readable", "statement", "merge_commit", "cohort",
    "slice", "boundary", "regimes", "retired_labels", "ruling", "lane_status_files",
    "evidence_sources", "checked_against_artefacts", "cells",
}


def npy_header(path: Path):
    """Return the .npy header dict and the offset at which its data begins."""
    with path.open("rb") as handle:
        if handle.read(6) != b"\x93NUMPY":
            raise ValueError("%s is not a .npy file" % path)
        major = handle.read(1)[0]
        handle.read(1)
        width = 2 if major == 1 else 4
        length = struct.unpack("<H" if major == 1 else "<I", handle.read(width))[0]
        header = ast.literal_eval(handle.read(length).decode("latin1"))
        return header, handle.tell()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", required=True,
                    help="the evidence_regime.json to check, e.g. reports/<commit>/evidence_regime.json")
    ap.add_argument("--root", default=".", help="repository root the record's paths are relative to")
    ap.add_argument("--out", default="checks/reports/evidence_regime.json")
    args = ap.parse_args()

    root = Path(args.root)
    record = json.loads(Path(args.record).read_text())

    comparisons = []
    failures = []

    def check(what, ok, detail=""):
        comparisons.append({"what": what, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            failures.append(what)

    check("record declares schema evidence_regime/1",
          record.get("schema") == "evidence_regime/1", record.get("schema"))

    check("the record carries exactly the declared top-level fields",
          set(record) == TOP_LEVEL_FIELDS,
          "unknown: %s; missing: %s" % (sorted(set(record) - TOP_LEVEL_FIELDS),
                                        sorted(TOP_LEVEL_FIELDS - set(record))))

    cells = record["cells"]

    unknown_keys, missing_keys, wrong_types = [], [], []
    for index, cell in enumerate(cells):
        where = cell.get("array", "cell %d" % index)
        for key in sorted(set(cell) - set(CELL_FIELDS)):
            unknown_keys.append("%s: %s" % (where, key))
        for key in sorted(set(CELL_FIELDS) - set(cell)):
            missing_keys.append("%s: %s" % (where, key))
        for key, (types, nullable) in CELL_FIELDS.items():
            if key not in cell:
                continue
            value = cell[key]
            if value is None:
                if not nullable:
                    wrong_types.append("%s: %s is null" % (where, key))
            elif not isinstance(value, types) or isinstance(value, bool):
                wrong_types.append("%s: %s is %s, expected %s"
                                   % (where, key, type(value).__name__,
                                      "/".join(t.__name__ for t in types)))

    check("no cell carries a field the schema does not declare",
          not unknown_keys, "%d unknown: %s" % (len(unknown_keys), unknown_keys[:5]))
    check("no cell is missing a field the schema declares",
          not missing_keys, "%d missing: %s" % (len(missing_keys), missing_keys[:5]))
    check("every cell field has the declared type",
          not wrong_types, "%d wrong: %s" % (len(wrong_types), wrong_types[:5]))

    known = record["regimes"]
    retired = set(record.get("retired_labels", {}))

    check("every cell carries a regime in the record's own vocabulary",
          all(c["regime"] in known for c in cells),
          "unknown: %s" % sorted({c["regime"] for c in cells} - set(known)))
    check("no cell carries a retired label",
          not any(c["regime"] in retired for c in cells),
          "retired in use: %s" % sorted({c["regime"] for c in cells} & retired))

    counted = collections.Counter(c["regime"] for c in cells)
    declared = {label: spec["count"] for label, spec in known.items()}
    check("per-regime counts match the record's own totals",
          all(counted.get(label, 0) == n for label, n in declared.items()),
          "counted %s, declared %s" % (dict(counted), declared))
    check("regime counts sum to the number of cells",
          sum(declared.values()) == len(cells), "%d vs %d" % (sum(declared.values()), len(cells)))

    admitted_id = "post_boundary_admitted_no_status"
    admitted = [c["array"] for c in cells if c.get("regime_id") == admitted_id]
    check("the cells admitted by ruling are exactly those the ruling names",
          sorted(admitted) == sorted(record["ruling"]["applies_to"]),
          "%s vs %s" % (sorted(admitted), sorted(record["ruling"]["applies_to"])))

    with_status = sorted(c["array"] for c in cells if c.get("lane_status"))
    named = sorted(sum((spec["covers"] for spec in record["lane_status_files"].values()), []))
    check("the cells claiming a lane status file are exactly those a status file covers",
          with_status == named, "%s vs %s" % (with_status, named))
    check("no cell admitted by ruling also claims a lane status file",
          not any(c.get("lane_status") for c in cells if c.get("regime_id") == admitted_id))

    cohort = record["cohort"]
    check("every array path names the cohort rather than a bare condition",
          all(c["array"].startswith("data/%s/" % cohort) for c in cells), cohort)

    missing, short, mismatched, provenance_off, recorded_off = [], [], [], [], []
    for cell in cells:
        path = root / cell["array"]
        if not path.exists():
            missing.append(cell["array"])
            continue

        header, offset = npy_header(path)
        shape, dtype = tuple(header["shape"]), header["descr"]
        size = path.stat().st_size
        expected = offset + shape[0] * shape[1] * ITEMSIZE[dtype]
        if size != expected:
            short.append("%s: %d bytes, header declares %d" % (cell["array"], size, expected))
        for field, got, want in (("file_bytes", size, cell["file_bytes"]),
                                  ("header_bytes", offset, cell["header_bytes"])):
            if got != want:
                recorded_off.append("%s: %s is %d on disk, record says %d"
                                    % (cell["array"], field, got, want))
        if shape != (cell["rows"], cell["dim"]) or dtype != cell["dtype"]:
            mismatched.append("%s: %s %s vs record %s %s"
                              % (cell["array"], shape, dtype,
                                 (cell["rows"], cell["dim"]), cell["dtype"]))

        prov_path = root / cell["provenance_file"]
        if not prov_path.exists():
            missing.append(cell["provenance_file"])
            continue
        prov = json.loads(prov_path.read_text())
        head = prov.get("provenance", {}).get("repository", {}).get("commit")
        for field, got, want in (
                ("commit", prov.get("commit"), cell["producing_commit"]),
                ("head_at_write", head, cell["head_at_write"]),
                ("n_rows", prov.get("n_rows"), cell["rows"]),
                ("width", prov.get("width"), cell["dim"]),
                ("condition", prov.get("condition"), cell["condition"]),
                ("space", prov.get("space"), cell["encoder"]),
                ("host", prov.get("provenance", {}).get("machine", {}).get("host"), cell["machine"]),
        ):
            if got != want:
                provenance_off.append("%s: %s is %r, record says %r"
                                      % (cell["array"], field, got, want))

    check("every array and provenance file named by the record is present",
          not missing, "%d missing: %s" % (len(missing), missing[:5]))
    check("every .npy's declared shape accounts for its file size exactly",
          not short, "%d short or long: %s" % (len(short), short[:5]))
    check("every array's shape and dtype match the record",
          not mismatched, "%d mismatched: %s" % (len(mismatched), mismatched[:5]))
    check("every recorded byte count matches the file on disk",
          not recorded_off, "%d disagreements: %s" % (len(recorded_off), recorded_off[:5]))
    check("every provenance file agrees with the record",
          not provenance_off, "%d disagreements: %s" % (len(provenance_off), provenance_off[:5]))

    check("the record states the boundary is not recomputable from a clone",
          record["boundary"]["recomputable_from_clone"] is False,
          record["boundary"].get("why_not"))

    for what in comparisons:
        print("  %-4s %-66s %s" % ("ok" if what["ok"] else "FAIL", what["what"], what["detail"]),
              flush=True)

    report = {"design": __doc__, "stamp": stamp(), "record": str(args.record),
              "n_cells": len(cells),
              "regime_counts": dict(counted),
              "n_comparisons": len(comparisons), "n_failed": len(failures),
              "comparisons": comparisons}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\n  %d cells, %d comparisons, %d failed -> %s"
          % (len(cells), len(comparisons), len(failures), "PASS" if not failures else "FAIL"),
          flush=True)
    print("  wrote %s" % out, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
