#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Probe and purity ranges of six untrained networks, the random baselines of Table 1B.

Run::

    PYTHONPATH=src:scripts python scripts/run_random_networks.py \\
        --cache fp_emb_notext --labels fp_emb --pixels pixels32.npy \\
        --random-encoders rand --out results/random_networks.json

Ranges are the minimum and maximum over randomly initialised ResNet-50 and ViT-B/16 at seeds 0, 1
and 2. The 32x32 downsampled images are reported beside them. Embeddings are read from the cache,
since re-initialising the networks is not reproducible across library versions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.experiments.agreement import random_networks as rn
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.inputs import FrameSource


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--pixels", type=Path, required=True, help="the 32x32 pixel features")
    parser.add_argument("--random-encoders", type=Path, required=True, help="directory of E_*.npy")
    parser.add_argument("--k", type=int, default=rn.K)
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def columns(stored: dict, keep: np.ndarray) -> dict[str, np.ndarray]:
    """Machine, plane and operator labels on the kept frames."""
    return {
        "machine": stored["machine"][keep].astype(int),
        "plane": stored["plane"][keep].astype(int),
        "operator": stored["operator"][keep].astype(int),
    }


def measure(args: argparse.Namespace, n_frames: int, labels: dict, patient: np.ndarray) -> dict:
    """Measure each baseline space in turn."""
    paths_by_name = {rn.PIXELS: args.pixels}
    paths_by_name.update(rn.network_paths(args.random_encoders))
    spaces = {}
    for name, path in paths_by_name.items():
        rows = rn.load_space(path, n_frames)
        spaces[name] = rn.one_space(rows, labels, patient, args.k)
        del rows
        probe = spaces[name]["probe"]
        print(
            "  %-14s dim %4d | scanner %.4f  operator %.4f  plane %.4f"
            % (
                name,
                spaces[name]["dim"],
                probe["machine"]["corrected"],
                probe["operator"]["corrected"],
                probe["plane"]["corrected"],
            ),
            flush=True,
        )
    return spaces


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored)
    patient = np.asarray(stored["patient"])[keep].astype(str)
    labels = columns(stored, keep)
    print("%d frames | k = %d" % (int(keep.sum()), args.k), flush=True)

    spaces = measure(args, int(keep.sum()), labels, patient)
    report = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "k": args.k,
        "neighbour_width": rn.NEIGHBOUR_WIDTH,
        "chance": rn.chances(),
        "random_networks": sorted(name for name in spaces if name != rn.PIXELS),
        "ranges_over_random_networks": rn.ranges(spaces),
        "per_space": spaces,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % args.out, flush=True)
    for label, block in report["ranges_over_random_networks"].items():
        print(
            "  %-15s %.4f .. %.4f   prints %.2f--%.2f"
            % (label, block["min"], block["max"], block["printed"][0], block["printed"][1])
        )


if __name__ == "__main__":
    main()
