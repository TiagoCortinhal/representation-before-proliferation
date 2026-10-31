#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Did the dense-dispatch fix change any map it was not supposed to change?

Run::

    PYTHONPATH=src:scripts python scripts/check_dense_equivalence.py \\
        --fresh <dir of freshly extracted maps> --stored <task2_dense> \\
        --out <folder>/dense_equivalence.json

The eighteen dense maps come from three commits. ``d26f953`` rewrote the branch test in
``Spatial.dense`` and the stage hook in ``timm_map``, and the eleven oldest maps were produced
before it at ``dbb55aa``. The fix was meant to be inert for the models that already worked --
DINOv2-B and ResNet50 go down the timm branch either way, SAM has ``neck`` set and goes down the
SAM branch either way -- but "meant to be inert" is an argument, and a map that quietly changed
would move every R4 number computed from it.

So a handful of frames are re-extracted through the current code and compared against the stored
arrays **by row ID**, not by position: the fresh run uses a 24-row subset and the stored maps hold
2,677 rows, so a positional comparison would be meaningless.

Byte-identical is the expected result and the only one that needs no further thought. Anything
else is reported as a maximum absolute difference, per model, with the row and cell where it
occurs, so that a float16 rounding difference can be told apart from a changed code path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    fresh_dir, stored_dir = Path(args.fresh), Path(args.stored)
    results, failures = [], []

    for fresh_path in sorted(fresh_dir.glob("*.npy")):
        stem = fresh_path.stem
        stored_path = stored_dir / ("%s.npy" % stem)
        if not stored_path.exists():
            failures.append("%s has no stored counterpart" % stem)
            continue

        with np.load(fresh_path.with_suffix(".geometry.npz"), allow_pickle=True) as got:
            fresh_rows = got["rows"]
        with np.load(stored_path.with_suffix(".geometry.npz"), allow_pickle=True) as got:
            stored_rows = got["rows"]
        position_of = {int(row): index for index, row in enumerate(stored_rows.tolist())}
        missing = [int(r) for r in fresh_rows.tolist() if int(r) not in position_of]
        if missing:
            failures.append("%s: %d fresh rows are absent from the stored map" % (stem, len(missing)))
            continue
        take = np.array([position_of[int(r)] for r in fresh_rows.tolist()])

        fresh = np.load(fresh_path, mmap_mode="r")
        stored = np.load(stored_path, mmap_mode="r")
        if fresh.shape[1:] != stored.shape[1:]:
            failures.append("%s: grid or width differs, fresh %s against stored %s"
                            % (stem, fresh.shape[1:], stored.shape[1:]))
            continue

        left = np.asarray(fresh)
        right = np.asarray(stored[take])
        identical = bool(np.array_equal(left, right))
        difference = np.abs(left.astype(np.float32) - right.astype(np.float32))
        worst = float(difference.max()) if difference.size else 0.0
        where = np.unravel_index(int(np.argmax(difference)), difference.shape) if not identical \
            else None
        entry = {"model": stem, "n_rows_compared": int(len(fresh_rows)),
                 "grid": list(fresh.shape[1:]), "byte_identical": identical,
                 "max_abs_difference": worst,
                 "mean_abs_difference": float(difference.mean()) if difference.size else 0.0,
                 "n_differing_values": int((difference > 0).sum()),
                 "n_values": int(difference.size)}
        if where is not None:
            entry["worst_at"] = {"fresh_index": int(where[0]),
                                 "row_id": int(fresh_rows[where[0]]),
                                 "cell": [int(v) for v in where[1:]]}
        results.append(entry)
        print("%-26s rows %2d  %s  max|diff| %.3e  differing %d of %d"
              % (stem, len(fresh_rows), "IDENTICAL" if identical else "DIFFERS",
                 worst, entry["n_differing_values"], entry["n_values"]), flush=True)

    changed = [r for r in results if not r["byte_identical"]]
    report = {"n_models": len(results), "n_identical": len(results) - len(changed),
              "n_changed": len(changed), "results": results, "failures": failures,
              "note": ("compared by row ID, not position: the fresh run uses a 24-row subset and "
                       "the stored maps hold 2,677 rows")}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))

    print("\n%d models compared, %d byte-identical, %d changed"
          % (len(results), len(results) - len(changed), len(changed)), flush=True)
    for line in failures:
        print("  FAILURE %s" % line, flush=True)
    if failures or changed:
        print("EQUIVALENCE_FAILED", flush=True)
        return 1
    print("EQUIVALENCE_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
