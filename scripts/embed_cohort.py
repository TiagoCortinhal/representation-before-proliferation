# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Cache the embeddings of one cohort in the registry.

Run::

    PYTHONPATH=src:scripts python scripts/embed_cohort.py \\
        --cohort FETAL_PLANES --out "$ACQAUDIT_CACHE/fp_emb"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.cohorts import COHORTS
from representation_analysis.inputs import EmbeddingCache, build


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=sorted(COHORTS))
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoders", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--order",
        default="load",
        choices=("load", "cache", "file"),
        help="which frame order to write; must match the cache being added to",
    )
    parser.add_argument(
        "--order-file",
        type=Path,
        default=None,
        help="npz whose column gives the order, for --order file",
    )
    parser.add_argument(
        "--order-key", default="filename", help="column in --order-file holding the file names"
    )
    return parser.parse_args()


def ordered_frames(cohort, args):
    """Return the frames in the order the target cache is indexed by.

    A cache written in the wrong order has the right files but misaligned rows. FETAL PLANES'
    cache_order() and load() agree on 32.4% of 12,400 positions; the African label file and load()
    agree on 0 of 450.
    """
    frames = cohort.load()
    if args.order == "cache":
        if not hasattr(cohort, "cache_order"):
            raise SystemExit("%s exposes no cache_order()" % args.cohort)
        return cohort.cache_order()
    if args.order == "file":
        if args.order_file is None:
            raise SystemExit("--order file needs --order-file")
        stored = np.load(args.order_file, allow_pickle=True)
        wanted = [Path(str(v)).name for v in stored[args.order_key]]
        # Fall back to the stem: the African label column holds names without an extension.
        index = {Path(str(p)).name: i for i, p in enumerate(frames.paths)}
        index.update(
            {
                Path(str(p)).stem: i
                for i, p in enumerate(frames.paths)
                if Path(str(p)).stem not in index
            }
        )
        wanted = [n if n in index else Path(n).stem for n in wanted]
        missing = [n for n in wanted if n not in index]
        if missing or len(wanted) != len(frames.paths):
            raise SystemExit(
                "the order file lists %d names and the cohort has %d, with %d not found: "
                "these are not the same frame set" % (len(wanted), len(frames.paths), len(missing))
            )
        return frames.reindex([index[n] for n in wanted])
    return frames


def main() -> None:
    args = parse()
    root = args.root or paths.cohort_root(args.cohort)
    cohort = COHORTS[args.cohort](root)
    cache = EmbeddingCache(args.out)

    frames = ordered_frames(cohort, args)
    print(
        "order: %s | %d frames | first %s"
        % (args.order, len(frames.paths), Path(str(frames.paths[0])).name),
        flush=True,
    )
    failures = build(cohort, cache, args.encoders, args.device, frames=frames)

    print("\ncached: %s" % ", ".join(cache.cached()))
    if failures:
        print("failed: %s" % json.dumps(failures, indent=1))


if __name__ == "__main__":
    main()
