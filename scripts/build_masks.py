#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Detect the burnt-in text of every frame of a cohort and store it as masks.

Run in ``envs/paddle.yml``::

    PYTHONPATH=src:scripts python scripts/build_masks.py --frames cone_frames_all.json \\
        --cohort FETAL_PLANES --shard 0 --shards 10 --workers 8 --out masks

Each shard writes ``<cohort>_shardNN_masks.npz`` (packed ``text_%06d`` and ``cone_%06d`` masks and
``shape_%06d`` per frame index) and ``<cohort>_shardNN_text.json`` (the recognised strings and
boxes). Only the text mask is used; the cone mask is stored as the whole frame. CPU only, about
0.2 frames per second per worker.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from representation_analysis.experiments.frames import text_masks


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="the frame listing")
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="worker processes")
    return parser.parse_args()


def one_frame(row: dict) -> dict:
    """Detect the text of one frame and return its packed masks and record."""
    grey = np.asarray(Image.open(row["path"]).convert("L"), dtype=np.uint8)
    status = "ok"
    try:
        detections = text_masks.detect(grey)
    except Exception as error:  # a failed frame is recorded, never stored as text-free silently
        detections, status = [], "text_failed: %s" % error
    mask, kept, rejected, repaired = text_masks.text_mask(detections, grey.shape)
    texts = [d.text for d in kept]
    return {
        "index": int(row["index"]),
        "text": np.packbits(mask),
        "cone": np.packbits(np.ones(grey.shape, dtype=bool)),
        "shape": np.array(grey.shape, dtype=np.int32),
        "record": {
            "index": int(row["index"]),
            "path": row["path"],
            "machine": row["machine"],
            "plane": row.get("plane", ""),
            "status": status,
            "text_fraction": float(mask.mean()),
            "n_boxes": len(kept),
            "texts": texts,
            "scores": [d.score for d in kept],
            "boxes": [list(d.box) for d in kept],
            "rejected": [{"box": list(d.box), "text": d.text} for d in rejected],
            "repaired": repaired,
            "device_string": text_masks.names_device(texts),
            "readout_string": text_masks.names_readout(texts),
        },
    }


def main() -> None:
    args = parse()
    rows = [row for row in json.loads(args.frames.read_text()) if row["cohort"] == args.cohort]
    mine = rows[args.shard :: args.shards]
    target = args.out / args.cohort
    target.mkdir(parents=True, exist_ok=True)
    print(
        "%s shard %d/%d: %d frames" % (args.cohort, args.shard, args.shards, len(mine)), flush=True
    )

    if args.workers > 1:
        import multiprocessing as mp

        # One frame per task: the cost varies with how much text a frame carries.
        pool = mp.get_context("fork").Pool(args.workers)
        results = pool.imap_unordered(one_frame, mine, chunksize=1)
    else:
        pool, results = None, map(one_frame, mine)

    arrays, records = {}, []
    started = time.time()
    for position, result in enumerate(results):
        index = result["index"]
        arrays["text_%06d" % index] = result["text"]
        arrays["cone_%06d" % index] = result["cone"]
        arrays["shape_%06d" % index] = result["shape"]
        records.append(result["record"])
        if position % 100 == 0:
            rate = (position + 1) / max(1e-9, time.time() - started)
            print("  %d of %d | %.2f frames/s" % (position, len(mine), rate), flush=True)
    if pool is not None:
        pool.close()

    records.sort(key=lambda record: record["index"])
    stem = "%s_shard%02d" % (args.cohort, args.shard)
    np.savez_compressed(target / (stem + "_masks.npz"), **arrays)
    (target / (stem + "_text.json")).write_text(json.dumps(records, indent=1))
    print(
        "%s shard %d: %d frames, %d redrawn with the box filter, mean text share %.4f"
        % (
            args.cohort,
            args.shard,
            len(records),
            sum(record["repaired"] for record in records),
            float(np.mean([record["text_fraction"] for record in records])) if records else 0.0,
        )
    )


if __name__ == "__main__":
    main()
