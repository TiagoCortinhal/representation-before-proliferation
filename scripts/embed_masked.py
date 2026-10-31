# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Re-embed every model on frames with the burned-in text filled, the paper's input caches.

Run::

    PYTHONPATH=src:scripts python scripts/embed_masked.py --cohort FETAL_PLANES \\
        --masks masks --frames cone_frames_all.json --out fp_emb_notext

The detected text pixels are filled with the mean grey of the kept pixels; the frame is not
cropped, and resizing is left to each encoder's transform. The text region comes from a detector;
a brightness threshold agreed with it at an intersection-over-union of only 0.40. The mask is
applied as a transform, which keeps the frame paths that annotations are joined on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths as cohort_paths
from representation_analysis.cohorts import COHORTS
from representation_analysis.inputs import EmbeddingCache, build
from representation_analysis.encoders import registry
from representation_analysis.experiments.frames.detector_masks import MaskStore, masking_transform

CONDITION = "no-text"

FRAMES_FILE = {"UCL": "ucl_frames.npz"}
"""Cohorts whose caches store the frame order under their own file name."""


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse()
    store = MaskStore(args.masks, args.cohort)
    rows = [row for row in json.loads(args.frames.read_text()) if row["cohort"] == args.cohort]
    index_of = {str(row["path"]): int(row["index"]) for row in rows}

    built = COHORTS[args.cohort](str(cohort_paths.cohort_root(args.cohort)))
    frames = built.cache_order() if hasattr(built, "cache_order") else built.load()
    print(
        "%s [%s]: %d frames in cache order, %d masks stored, %d listed"
        % (args.cohort, CONDITION, len(frames.paths), len(store), len(rows)),
        flush=True,
    )

    unknown = [p for p in frames.paths if str(p) not in index_of]
    if unknown:
        raise SystemExit(
            "%d frame(s) in cache order have no entry in the frame list, e.g. %s"
            % (len(unknown), unknown[0])
        )

    cache = EmbeddingCache(args.out, FRAMES_FILE.get(args.cohort, "frames.npz"))
    # Without frames=, build() uses load(), whose order differs from cache_order().
    failures = build(
        built,
        cache,
        args.encoders,
        args.device,
        transform=masking_transform(store, index_of, CONDITION),
        frames=frames,
    )
    print("\ncached: %s" % ", ".join(cache.cached()), flush=True)
    if failures:
        print("FAILED: %s" % ", ".join("%s (%s)" % item for item in failures.items()), flush=True)
        raise SystemExit(1)

    # A cache in another frame order has the right files but misaligned rows.
    stored = [str(path) for path in cache.read_frames()["path"]]
    if stored != [str(path) for path in frames.paths]:
        raise SystemExit("%s is not in cache order" % args.out)
    for name in cache.cached():
        if len(np.load(cache.vectors_path(name), mmap_mode="r")) != len(stored):
            raise SystemExit("E_%s.npy does not have one row per frame" % name)
    print("verified: %s is in cache order with %d frames" % (args.out, len(stored)))


if __name__ == "__main__":
    main()
