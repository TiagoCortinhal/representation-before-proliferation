#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""An SD-DIFT row must be a property of the row, not of its position in its extraction batch.

Two measurements on the same frames and the same device, so the comparison is like for like:

  A. EFFECT SIZE, per_batch keying. Embed N frames twice, once in natural order and once under a
     fixed permutation, and compare row by row. Under the historical draw the rows whose batch
     index moved differ by whole units; the rows that kept their index must be byte-identical,
     and that control is what proves batch position is the only mechanism involved.
  B. THE FIX, per_row keying. The same two orders with each batch's row ids supplied. Every row
     must now agree to float noise, including the rows that moved.

Why it is worth a check of its own rather than a note: the defect is invisible in any single run.
`_noised` re-seeds one generator with the same constant on every call, so a run is perfectly
reproducible and only disagrees with a DIFFERENTLY BATCHED run. Every value check, finiteness
check and width check passes either way.

Exit status 0 if B removes the dependence (max abs over the moved rows below --tol), 1 otherwise,
2 on a usage or load error. A exits 0 whatever it measures: the effect size is reported, not
asserted, because the historical mode is deliberately still reachable.

Run (CPU is fine and is slow; 24 frames at batch 4 is 48 forward passes per mode)::

    PYTHONPATH=src python checks/check_dift_noise_keying.py --frames DIR --rows 24 --batch 4 \\
        --out reports/dift_noise_keying.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402


def frame_paths(directory: str, count: int) -> list:
    found = []
    for root, _dirs, files in os.walk(directory):
        for name in sorted(files):
            if name.lower().endswith((".png", ".jpg", ".jpeg")):
                found.append(os.path.join(root, name))
        if len(found) >= count:
            break
    return found[:count]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="directory to take probe frames from")
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="max abs difference still accepted under per_row keying. Not 0: the VAE "
                         "and the UNet are run batched, so a row that changes batch COMPANIONS "
                         "can move by a float-noise amount even with identical noise")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from PIL import Image

    from representation_analysis.config import Config
    from representation_analysis.encoders import loading, registry

    Config().apply_threads()
    spec = registry.get("SD-DIFT")
    paths = frame_paths(a.frames, a.rows)
    if len(paths) < a.rows:
        print("need %d frames under %s, found %d" % (a.rows, a.frames, len(paths)))
        return 2
    try:
        model = loading.load(spec, a.device)
    except Exception as exc:
        print("SD-DIFT did not load (%s: %s)" % (type(exc).__name__, exc))
        return 2
    if not hasattr(model.embed, "set_row_ids"):
        print("BAD this build of dift.py has no set_row_ids, so the noise cannot be keyed to rows")
        return 1

    images = [Image.open(p).convert("RGB") for p in paths]
    n = a.rows
    natural = list(range(n))
    shuffled = [int(v) for v in np.random.default_rng(0).permutation(n)]
    row_ids = [1_000_000 + i for i in range(n)]
    moved = [i for i in range(n)
             if natural.index(i) % a.batch != shuffled.index(i) % a.batch]
    kept = [i for i in range(n) if i not in moved]

    def run(order, keyed):
        out = np.zeros((n, spec.dim), dtype=np.float32)
        for start in range(0, n, a.batch):
            idx = order[start:start + a.batch]
            model.embed.set_row_ids([row_ids[i] for i in idx] if keyed else None)
            block = np.asarray(model.embed([images[i] for i in idx]), dtype=np.float32)
            for position, i in enumerate(idx):
                out[i] = block[position]
        return out, model.embed.noise_mode

    def cosine(x, y):
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

    report = {"stamp": stamp(), "frames": len(paths), "rows": n, "batch": a.batch,
              "device": a.device,
              "dim": int(spec.dim), "n_moved": len(moved), "n_kept": len(kept),
              "tolerance": a.tol, "modes": {}}
    verdicts = {}
    for keyed in (False, True):
        left, mode = run(natural, keyed)
        right, mode_again = run(shuffled, keyed)
        assert mode == mode_again, (mode, mode_again)
        diff = np.abs(left.astype(np.float64) - right.astype(np.float64))
        per_row = diff.max(axis=1)
        entry = {
            "rows_differing": int((left != right).any(axis=1).sum()),
            "max_abs": float(per_row.max()),
            "max_abs_moved": float(per_row[moved].max()) if moved else 0.0,
            "max_abs_kept": float(per_row[kept].max()) if kept else 0.0,
            "median_abs_moved": float(np.median(per_row[moved])) if moved else 0.0,
            "worst_cosine": min(cosine(left[i], right[i]) for i in range(n)),
            "embedding_scale": float(np.abs(left).max()),
        }
        entry["max_abs_share_of_scale"] = entry["max_abs"] / (entry["embedding_scale"] or 1.0)
        report["modes"][mode] = entry
        verdicts[mode] = entry
        print("%-10s rows differing %2d/%2d   max abs %.6f   moved %.6f   kept %.3e   "
              "worst cos %.9f   %.1f%% of scale"
              % (mode, entry["rows_differing"], n, entry["max_abs"], entry["max_abs_moved"],
                 entry["max_abs_kept"], entry["worst_cosine"],
                 100.0 * entry["max_abs_share_of_scale"]))

    ok = True
    per_row_entry = verdicts.get("per_row")
    if per_row_entry is None:
        print("BAD per_row keying never ran")
        ok = False
    elif per_row_entry["max_abs_moved"] > a.tol:
        print("BAD per_row keying still depends on batch position: max abs %.6f over the %d moved "
              "rows, above the %.1e tolerance"
              % (per_row_entry["max_abs_moved"], len(moved), a.tol))
        ok = False
    batch_entry = verdicts.get("per_batch")
    if batch_entry is not None and kept and batch_entry["max_abs_kept"] > a.tol:
        print("NOTE under per_batch keying even the rows that kept their index moved by %.3e; the "
              "control is not clean, so something beyond batch position is involved"
              % batch_entry["max_abs_kept"])
    report["passed"] = ok
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2))
        print("json -> %s" % a.out)
    where, who = report["stamp"]["repository"], report["stamp"]["machine"]
    print("CHECK_DIFT_NOISE_KEYING %s  [%s %s%s on %s]"
          % ("OK" if ok else "FAILED", where.get("commit_short", "?"), where.get("branch", "?"),
             "" if where.get("clean_source", True) else " DIRTY", who.get("host", "?")))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
