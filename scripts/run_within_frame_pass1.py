#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R3 pass 1: sample one arm's dense map at the 16 x 16 points and measure the position correction.

One array task per dense map, pixels included, for the reason R4 runs that way: each arm's sampled
points depend on its own token grid and on nothing else, and the caches run 0.2 to 5.6 GB.

Run::

    PYTHONPATH=src:scripts python scripts/run_within_frame_pass1.py \\
        --samples out/<commit>/results/samples16.npz \\
        --dense-dir .../task2_dense_v100s --model SAM_neck \\
        --rows .../block_m_rows_both_windows.npy \\
        --commit <hash> --cache-dir out/<commit>/results/within_frame \\
        --out out/<commit>/reports/within_frame_pass1/SAM_neck.json

**Two outputs, and the split is the point.** The sampled points -- ``(frames, 256, width)`` in
float16, the dtype the dense maps already use, so nothing is promoted on disk for nothing -- let
pass 2 read two small arrays instead of two dense maps. Sampling SAM's 4,096 tokens down to 256
points is a sixteen-fold reduction, and pass 2 runs once per PAIR, so without this cache the 85
pairs would re-read the 43 GB of maps on the order of a hundred times.

The position correction is the ``256 x 256`` mean similarity per ordered pair of screen positions,
over every frame where both positions are usable. It is computed here because it needs one pass
over this arm and is the same for every pair the arm enters.

**Usable points.** A point is dropped for this arm if it falls under the burnt-in annotation mask
or outside the extent this model's transform holds image for -- SAM's zero padding being the case
that matters, since the padded share depends on aspect ratio and so on the scanner. The mask is
per arm and pass 2 intersects the two.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True, help="npz written by run_radial_sample.py --side 16")
    ap.add_argument("--dense-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test only: an even stride of this many frames, which spreads the "
                         "kept frames over all three scanners")
    ap.add_argument("--cache-dir", required=True, help="where the sampled points are written")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse()

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.maps import radial, radial_decoding, within_frame
    from representation_analysis.experiments.frames.head_masks import png_size

    started = time.time()
    config = Config()
    config.apply_threads()

    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        cohort_paths = np.array([str(p) for p in stored["path"]])[cohort.keep]

    rows = np.load(args.rows)
    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    if side != within_frame.SAMPLE_SIDE:
        raise ValueError("R3 is specified on a %d x %d grid and this sample file is %d x %d; "
                         "a pass 2 mixing two grids would correlate different locations"
                         % (within_frame.SAMPLE_SIDE, within_frame.SAMPLE_SIDE, side, side))

    sample_rows = samples["row"].reshape(-1, per_frame)
    if not (sample_rows == sample_rows[:, :1]).all():
        raise ValueError("the sample file does not hold %d consecutive points per frame; it was "
                         "written by a different sampler and the reshape would mix frames"
                         % per_frame)
    frame_rows = sample_rows[:, 0]
    xs_all = samples["x"].reshape(-1, per_frame)
    ys_all = samples["y"].reshape(-1, per_frame)
    text_all = samples["inside_text"].reshape(-1, per_frame)

    missing = np.setdiff1d(frame_rows, rows)
    if missing.size:
        raise ValueError("%d sampled frames are not in the row set %s" % (missing.size, args.rows))

    if args.limit and args.limit < len(frame_rows):
        step = len(frame_rows) / float(args.limit)
        pick = np.floor(np.arange(args.limit) * step).astype(np.int64)
        frame_rows, xs_all, ys_all, text_all = (frame_rows[pick], xs_all[pick],
                                                ys_all[pick], text_all[pick])
        print("SMOKE: %d of %d frames, even stride" % (len(frame_rows), len(sample_rows)),
              flush=True)

    stem = args.model
    dense_dir = Path(args.dense_dir)
    provenance = json.loads((dense_dir / ("%s.provenance.json" % stem)).read_text())
    geometry = radial_decoding.token_geometry(provenance)
    with np.load(dense_dir / ("%s.geometry.npz" % stem), allow_pickle=True) as stored:
        dense_rows = stored["rows"]
        dense_paths = np.array([str(p) for p in stored["paths"]])
        dense_visible = stored["visible"]
    features = np.load(dense_dir / ("%s.npy" % stem), mmap_mode="r")

    # Keyed by path, not by position: the dense maps were built on the 2,677 masked rows and this
    # runs on the 2,563 shared ones. Same join, and same guard, as R4.
    index_of_path = {path: position for position, path in enumerate(dense_paths.tolist())}
    dense_index = np.array([index_of_path.get(cohort_paths[row], -1) for row in frame_rows])
    if (dense_index < 0).any():
        raise ValueError("%d sampled frames have no dense map in %s"
                         % (int((dense_index < 0).sum()), stem))
    if not (dense_rows[dense_index] == frame_rows).all():
        raise ValueError("the dense cache's own row record disagrees with the path join for %s; "
                         "one of the two is stale and neither may be guessed at" % stem)

    width_features = int(features.shape[-1])
    grid_cells = geometry["grid"][0] * geometry["grid"][1]
    n_frames = len(frame_rows)

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    sampled = np.lib.format.open_memmap(
        cache / ("%s.points.npy" % stem), mode="w+", dtype=np.float16,
        shape=(n_frames, per_frame, width_features))

    usable_all = np.zeros((n_frames, per_frame), dtype=bool)
    tokens_distinct = np.zeros(n_frames, dtype=np.int64)
    position_sum = np.zeros((per_frame, per_frame), dtype=np.float64)
    position_count = np.zeros((per_frame, per_frame), dtype=np.int64)
    excluded_points = np.zeros(n_frames, dtype=np.int64)

    for position, row in enumerate(frame_rows.tolist()):
        frame_width, frame_height = png_size(config.paths.local_frame(cohort_paths[row]))
        flat_cell, outside = radial_decoding.token_index(
            geometry, dense_visible[dense_index[position]],
            xs_all[position], ys_all[position], frame_width, frame_height)
        usable = ~text_all[position] & ~outside
        excluded_points[position] = int(outside.sum())
        usable_all[position] = usable
        tokens_distinct[position] = within_frame.distinct_tokens(flat_cell, usable)

        tokens = np.asarray(features[dense_index[position]]).reshape(grid_cells, width_features)
        block = tokens[flat_cell]
        sampled[position] = block.astype(np.float16)

        # The correction is over every frame where BOTH positions are usable, so the mask is the
        # outer product and the count is per position pair rather than per frame.
        pair_mask = np.outer(usable, usable)
        frame_similarity = within_frame.similarity(block).astype(np.float64)
        position_sum += np.where(pair_mask, frame_similarity, 0.0)
        position_count += pair_mask
        if position % 250 == 0:
            print("  sampled %d/%d  %.1fs" % (position, n_frames, time.time() - started),
                  flush=True)

    sampled.flush()
    with np.errstate(invalid="ignore", divide="ignore"):
        position_mean = np.where(position_count > 0,
                                 position_sum / np.maximum(position_count, 1), 0.0)

    np.savez_compressed(cache / ("%s.meta.npz" % stem),
                        position_mean=position_mean, position_count=position_count,
                        usable=usable_all, tokens_distinct=tokens_distinct,
                        row=frame_rows, width=np.int64(width_features),
                        side=np.int64(side))

    scanner = np.array([cohort.machine_names[m] for m in cohort.machine])[frame_rows]
    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "model": stem, "sample_side": side, "points_per_frame": per_frame,
        "n_frames": n_frames, "feature_width": width_features,
        "token_grid": geometry["grid"], "token_cells": int(grid_cells),
        "transform": geometry["transform"],
        "granularity": {
            "token_cells": int(grid_cells),
            "sample_points": per_frame,
            "median_distinct_tokens_per_frame": float(np.median(tokens_distinct)),
            "min_distinct_tokens_per_frame": int(tokens_distinct.min()),
            "ties_forced": bool(float(np.median(tokens_distinct)) < per_frame),
            "note": ("the sample grid asks for %d points; this arm resolves a median of %.0f "
                     "distinct tokens over them, so where that is below %d its similarity rows "
                     "carry ties no representation can break"
                     % (per_frame, float(np.median(tokens_distinct)), per_frame)),
        },
        "points_excluded_by_transform": {
            "total": int(excluded_points.sum()),
            "share": float(excluded_points.sum()) / float(n_frames * per_frame),
            "per_scanner": {machine: float(excluded_points[scanner == machine].mean())
                            for machine in sorted(set(scanner.tolist()))},
            "note": ("points this model holds no image pixel for, dropped for this arm only. "
                     "SAM pads a non-square frame, and the padded share depends on aspect ratio, "
                     "which differs by scanner -- so this number is itself scanner-dependent and "
                     "is reported per scanner for that reason."),
        },
        "usable_points": {
            "mean_per_frame": float(usable_all.sum(axis=1).mean()),
            "min_per_frame": int(usable_all.sum(axis=1).min()),
        },
        "cache": {"points": str(cache / ("%s.points.npy" % stem)),
                  "meta": str(cache / ("%s.meta.npz" % stem))},
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s in %.1fs" % (out, time.time() - started), flush=True)


if __name__ == "__main__":
    main()
