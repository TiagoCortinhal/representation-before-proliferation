#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Derive the frame list a released cache does not carry, and prove it before writing it.

A released cache is a directory of ``E_<encoder>.npy`` with one row per frame and **no record of
which frame each row is**. The release-era script built its rows from ``df["path"].tolist()`` and
saved only the label file, so the identity of row i exists nowhere in the artefact. Everything
downstream that indexes those caches has been relying on reconstructing that order from the
cohort CSV, and on the reconstruction being right.

This writes the reconstruction down as a DERIVED file, and refuses to write it unless it agrees
with the labels the cache does carry, on every row.

**Derived, not recovered.** The output is this code's reconstruction of the order, not a record
recovered from the original run. It is marked derived in its own payload and in its filename, it
names the commit and the CSV it came from, and it replaces no existing record. If the original
extraction order ever differs from ``cache_order()`` in a way the labels cannot see -- two frames
of the same machine and operator transposed, say -- this file would be confidently wrong in
exactly that way, and the proof counts below are the whole of what rules it out.

**The proof, and the two ways a column can pass it.** For every row of the cache, the label the
cohort assigns the reconstructed frame is compared against the code the shipped label file stores
at that row.

* *identical*: the two agree outright, on every row. That is what machine, operator and patient
  do, and patient is the one that settles it -- it has hundreds of distinct values, so an order
  that were wrong anywhere would disagree almost everywhere.
* *consistent relabelling*: the two use different codebooks but the shipped code determines the
  derived label on every row, single-valued across the whole cache. The plane column is this:
  the label file stores the raw CSV names ('Fetal brain', 'Fetal thorax', 'Maternal cervix', ...)
  while the cohort maps them to its own short set with everything outside brain/abdomen/femur
  collapsed to 'other', so six stored codes map onto four derived labels. A coarsening is still a
  function; a WRONG ORDER is not, because it would scatter derived labels across stored codes.

A column whose mapping is not single-valued fails and the file is not written. FETAL PLANES'
``load()`` sorts by image name and agrees with ``cache_order()`` on 32.4% of 12,400 positions, so
none of this is a formality: it is the difference between a frame list and a plausible-looking
permutation.
"""

from __future__ import annotations

import argparse
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from representation_analysis.config import paths as repo_paths
from representation_analysis.cohorts import COHORTS
from representation_analysis.config import Config

#: Label column in the shipped file -> the Frames attribute it should agree with, and whether the
#: label is a code into a names array or a direct value.
CHECKS = (("machine", "machine", "mach_names"),
          ("operator", "operator", "op_names"),
          ("plane", "plane", "plane_names"),
          ("patient", "patient", None))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--cohort-root", default=None)
    ap.add_argument("--cache", required=True, help="the released cache directory")
    ap.add_argument("--labels", required=True, help="the label file shipped with that cache")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True, help="destination .npz; a .json sidecar goes beside it")
    args = ap.parse_args()

    config = Config()
    root = Path(args.cohort_root) if args.cohort_root else repo_paths.cohort_root(args.cohort)
    cohort = COHORTS[args.cohort](root)
    frames = cohort.cache_order()
    labels = np.load(args.labels, allow_pickle=False)

    vectors = sorted(Path(args.cache).glob("E_*.npy"))
    widths = {}
    for path in vectors:
        with open(path, "rb") as handle:
            version = np.lib.format.read_magic(handle)
            shape, _, _ = np.lib.format._read_array_header(handle, version)
        widths[path.name] = list(shape)

    n_frames = len(frames.paths)
    print("cohort     %s at %s" % (args.cohort, root))
    print("frames     %d in cache_order()" % n_frames)
    print("labels     %s" % args.labels)
    print("caches     %d E_*.npy, row counts %s"
          % (len(vectors), sorted({shape[0] for shape in widths.values()})))

    rows_in_caches = sorted({shape[0] for shape in widths.values()})
    if rows_in_caches != [n_frames]:
        print("REFUSED the caches hold row counts %s and cache_order() yields %d. These are not "
              "the same frame set." % (rows_in_caches, n_frames))
        return 1

    proof, mismatches = [], 0
    for column, attribute, names_key in CHECKS:
        if column not in labels.files:
            proof.append({"column": column, "status": "absent from the label file"})
            continue
        values = getattr(frames, attribute, None)
        if values is None:
            proof.append({"column": column, "status": "cohort exposes no %s" % attribute})
            continue
        stored = np.asarray(labels[column])
        if names_key and names_key in labels.files:
            index = {str(name): position for position, name in enumerate(labels[names_key])}
            derived = np.array([index.get(str(v).strip(), -1) for v in values])
        else:
            derived = np.array([int(v) if str(v).strip().lstrip("-").isdigit() else -1
                                for v in values])
        agree = int((derived == stored).sum())
        entry = {"column": column, "n_rows": n_frames, "via": names_key or "direct",
                 "n_distinct_stored": int(len(set(stored.tolist()))),
                 "n_distinct_derived": int(len({str(v) for v in values}))}
        if agree == n_frames:
            entry.update({"status": "compared", "verdict": "identical",
                          "n_agree": agree, "n_disagree": 0})
            print("  %-9s identical              %6d of %6d rows   (%d distinct)"
                  % (column, agree, n_frames, entry["n_distinct_stored"]))
        else:
            # Different codebooks are allowed; a different ORDER is not. The shipped code must
            # determine the derived label on every row. A coarsening is single-valued, a
            # permutation is not.
            mapping: dict = {}
            broken = []
            for code, value in zip(stored.tolist(), [str(v).strip() for v in values]):
                if code in mapping and mapping[code] != value:
                    broken.append((code, mapping[code], value))
                mapping.setdefault(code, value)
            if broken:
                entry.update({"status": "compared", "verdict": "NOT A FUNCTION",
                              "n_agree": agree, "n_disagree": int(n_frames - agree),
                              "examples": broken[:5]})
                mismatches += len(broken)
                print("  %-9s NOT A FUNCTION         stored code %s maps to both %r and %r"
                      % (column, broken[0][0], broken[0][1], broken[0][2]))
            else:
                entry.update({"status": "compared", "verdict": "consistent relabelling",
                              "n_agree": agree, "n_disagree": 0,
                              "mapping": {str(k): v for k, v in sorted(mapping.items())}})
                print("  %-9s consistent relabelling %6d of %6d rows   (%d stored codes -> %d "
                      "derived labels, single-valued)"
                      % (column, n_frames, n_frames, entry["n_distinct_stored"],
                         len(set(mapping.values()))))
        proof.append(entry)

    compared = [entry for entry in proof if entry["status"] == "compared"]
    if not compared:
        print("REFUSED nothing could be compared, so the order would be an assertion")
        return 1
    if mismatches:
        print("REFUSED %d column(s) where the shipped code does not determine the derived label. "
              "cache_order() is not the order this cache was written in." % mismatches)
        return 1
    identical = [e["column"] for e in compared if e.get("verdict") == "identical"]
    relabelled = [e["column"] for e in compared if e.get("verdict") == "consistent relabelling"]

    names = np.array([Path(str(p)).name for p in frames.paths])
    payload = {
        "derived": True,
        "what": "the frame list for %s's released cache, DERIVED from cohort.cache_order()"
                % args.cohort,
        "not_a_recovered_record": "the released cache carries no frame list; this is this code's "
                                  "reconstruction of the order, proven against the shipped "
                                  "labels, and it replaces no existing record",
        "cohort": args.cohort, "cohort_root": str(root), "csv": str(getattr(cohort, "csv", "")),
        "cache": str(args.cache), "labels": str(args.labels),
        "n_frames": n_frames, "cache_row_counts": rows_in_caches,
        "cache_widths": widths,
        "alignment_proof": proof,
        "commit": args.commit, "derived_on": socket.gethostname(),
        "derived_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "machine": config.machine(),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, filename=names, path=np.array([str(p) for p in frames.paths]),
             row=np.arange(n_frames), derived=np.array([True]))
    out.with_suffix(".json").write_text(json.dumps(payload, indent=1, default=str))
    print("\nwrote %s and %s" % (out, out.with_suffix(".json")))
    print("DERIVED_FRAME_LIST_OK %d frames; identical on %s; consistent relabelling on %s"
          % (n_frames, ", ".join(identical) or "nothing",
             ", ".join(relabelled) or "nothing"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
