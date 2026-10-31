#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for `experiments.spatial`, against the I.1 pilot's pooled caches.

`spatial.py` keeps each model's native token grid; the pilot pooled everything onto a common
7 x 7 grid in screen coordinates. The two therefore produce different arrays by design, and the
only way to compare them is to take the port's native map and apply the pilot's own pooling to
it. Where the two definitions coincide they must agree to float tolerance, and if they do not the
difference is the port's.

**The pooling is the pilot's, not a reimplementation.** `pool_matrix`, `stretch_edges` and
`padded_edges` are imported from `i1_dense_maps.py` itself, so a disagreement cannot be an
artefact of my rewriting the area weights. That is the same-path rule applied to an authority:
the thing being compared against has to be the thing, not a copy of it.

What the comparison is sensitive to, and what it is not:

* it IS sensitive to the token grid, the layer, the preprocessing, the masking condition, the
  padding handling and the row order. Any of those wrong and the cosines fall away from 1;
* it is NOT sensitive to anything the pooling destroys. Two native maps that differ only within a
  7 x 7 cell pool to the same thing, so this cannot certify the native resolution itself. What it
  certifies is that the port reads the same features from the same pixels in the same places,
  which is the part a radial profile depends on.

The pilot's 1,000 frames are a stratified sample of the whole cohort and the port's rows are the
brain plane, so the comparison runs on the INTERSECTION, matched by cohort path rather than by
position. Frames in one and not the other are counted and reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import Equivalence  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", required=True, help="the pilot's out_spatial directory")
    ap.add_argument("--dense", required=True, help="the port's task2_dense directory")
    ap.add_argument("--source", required=True,
                    help="the directory holding i1_dense_maps.py, imported for its own pooling")
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--models", nargs="*", default=["DINOv2-B", "ResNet50"])
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default="checks/reports/spatial.json")
    args = ap.parse_args()

    # The pilot's own pooling, imported rather than rewritten.
    sys.path.insert(0, str(Path(args.source).resolve()))
    import i1_dense_maps as pilot

    pilot_dir, dense_dir = Path(args.pilot), Path(args.dense)
    report = json.loads((pilot_dir / "i1_pilot.json").read_text())
    pilot_paths = [str(p) for p in report["paths"]]
    position_of_pilot = {path: index for index, path in enumerate(pilot_paths)}

    check = Equivalence("spatial", {"commit": args.commit, "grid": args.grid,
                                    "pilot_frames": len(pilot_paths),
                                    "pooling": "imported from i1_dense_maps.py"})
    check.exact("the pilot's pooling was imported, not reimplemented",
                np.array([hasattr(pilot, "pool_matrix") and hasattr(pilot, "stretch_edges")]),
                np.array([True]))

    summary = {}
    for model, filename in ((m, "%s_final.npy" % m) for m in args.models):
        theirs_path = pilot_dir / ("%s.npy" % model)
        mine_path = dense_dir / filename
        if not theirs_path.exists() or not mine_path.exists():
            check.exact("%s: both caches are present" % model,
                        np.array([False]), np.array([True]))
            continue

        geometry = np.load(mine_path.with_suffix(".geometry.npz"), allow_pickle=True)
        mine_paths = [str(p) for p in geometry["paths"]]

        shared = [p for p in mine_paths if p in position_of_pilot]
        check.exact("%s: the two row sets overlap" % model,
                    np.array([len(shared) > 0]), np.array([True]))
        if not shared:
            continue
        mine_rows = np.array([mine_paths.index(p) for p in shared])
        their_rows = np.array([position_of_pilot[p] for p in shared])

        native = np.load(mine_path, mmap_mode="r")
        theirs = np.load(theirs_path, mmap_mode="r")
        grid_h, grid_w = int(native.shape[1]), int(native.shape[2])

        # A stretch model: uniform edges, one pooling matrix for every frame.
        xs, ys = pilot.stretch_edges(grid_h, grid_w)
        weights, gone = pilot.pool_matrix(xs, ys, args.grid)

        pooled = np.zeros((len(shared), args.grid * args.grid, native.shape[3]),
                          dtype=np.float64)
        for position, row in enumerate(mine_rows):
            flat = np.asarray(native[row], dtype=np.float64).reshape(-1, native.shape[3])
            pooled[position] = weights @ flat
        reference = np.asarray(theirs[their_rows], dtype=np.float64)

        check.exact("%s: pooled shape matches the pilot's" % model,
                    np.array(pooled.shape), np.array(reference.shape))
        check.exact("%s: the pilot marks no cell missing for a stretch model" % model,
                    np.array([bool(gone.any())]), np.array([False]))

        # float16 on both sides, so the floor is the quantisation step of the larger values, not
        # 1e-10. Reported as a RELATIVE figure beside the absolute one so the number is readable.
        difference = np.abs(pooled - reference)
        scale = max(float(np.abs(reference).max()), 1e-12)
        norms = np.linalg.norm(pooled, axis=2) * np.linalg.norm(reference, axis=2)
        cosine = np.sum(pooled * reference, axis=2) / np.maximum(norms, 1e-12)

        summary[model] = {
            "n_shared_frames": len(shared),
            "n_mine_only": int(len(mine_paths) - len(shared)),
            "n_pilot_only": int(len(pilot_paths) - len(shared)),
            "native_grid": [grid_h, grid_w],
            "channels": int(native.shape[3]),
            "max_abs_difference": float(difference.max()),
            "max_relative_difference": float(difference.max() / scale),
            "mean_abs_difference": float(difference.mean()),
            "min_cell_cosine": float(cosine.min()),
            "mean_cell_cosine": float(cosine.mean()),
            "share_cells_below_0.9999": float((cosine < 0.9999).mean()),
        }
        print("%-12s %5d shared  max|d| %.4g  rel %.3g  min cos %.6f  mean cos %.6f"
              % (model, len(shared), difference.max(), difference.max() / scale,
                 cosine.min(), cosine.mean()), flush=True)

        # float16 holds about 3 decimal digits, so a relative agreement of 1e-3 is the floor the
        # two caches can possibly reach. The cosine is the stricter statement and the one that
        # catches a wrong layer, a wrong grid or a shifted row order, any of which would move it
        # far from 1 while leaving the absolute difference unremarkable.
        check.exact("%s: every pooled cell agrees in direction to 0.9999" % model,
                    np.array([float(cosine.min()) >= 0.9999]), np.array([True]))
        check.close("%s: relative difference is at the float16 floor" % model,
                    float(difference.max() / scale), 0.0, tolerance=2e-3)

    payload = check.report(args.out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({**payload, "per_model": summary}, indent=1))
    print("\nwrote %s" % args.out)
    sys.exit(0 if check.passed else 1)


if __name__ == "__main__":
    main()
