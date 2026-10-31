#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Add the second-pass text boxes to a cohort's masks and grow every text mask.

Run::

    PYTHONPATH=src:scripts python scripts/rebuild_masks.py --masks masks --recheck recheck \\
        --cohort UCL --dilate 4 --out masks_ucl

The UCL masks the paper uses come from this step. A second-pass box is added when its own string
names a scanner or a biometry label; every text mask is then dilated by ``--dilate`` pixels, since
a 2-pixel margin can leave the rim of a glyph. The cone masks are copied unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.experiments.frames import detector_masks, text_masks

SHARD = 250


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", type=Path, required=True, help="the store to widen")
    parser.add_argument("--recheck", type=Path, required=True, help="output of recheck_text.py")
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--dilate", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def second_pass_boxes(root: Path, cohort: str) -> dict[int, list]:
    """Second-pass boxes whose string names a scanner or a biometry label, by frame index."""
    found: dict[int, list] = {}
    for shard in sorted((root / cohort).glob("*_text.json")):
        for record in json.loads(shard.read_text()):
            boxes = [
                box
                for text, box in zip(record.get("texts", []), record.get("boxes", []))
                if text_masks.names_acquisition(text)
            ]
            if boxes:
                found[int(record["index"])] = boxes
    return found


def main() -> None:
    args = parse()
    store = detector_masks.MaskStore(args.masks, args.cohort)
    added = second_pass_boxes(args.recheck, args.cohort)
    print(
        "%s: %d masks, %d frames with %d second-pass boxes, dilating by %d px"
        % (args.cohort, len(store), len(added), sum(map(len, added.values())), args.dilate),
        flush=True,
    )
    if not added:
        raise SystemExit("no second-pass box names a scanner or a label in %s" % args.recheck)

    target = args.out / args.cohort
    target.mkdir(parents=True, exist_ok=True)
    indices = store.indices()
    shares = {}
    for start in range(0, len(indices), SHARD):
        payload = {}
        for index in indices[start : start + SHARD]:
            masks = store[index]
            text = masks.text | text_masks.paint(masks.text.shape, added.get(index, []))
            text = text_masks.dilate(text, args.dilate)
            payload["shape_%06d" % index] = np.array(masks.cone.shape)
            payload["cone_%06d" % index] = np.packbits(masks.cone)
            payload["text_%06d" % index] = np.packbits(text)
            shares[index] = float(text.mean())
        np.savez_compressed(target / ("%06d_masks" % indices[start]), **payload)

    # The first-pass records are carried over with the new text share.
    for shard in sorted((args.masks / args.cohort).glob("*_text.json")):
        records = json.loads(shard.read_text())
        for record in records:
            if int(record["index"]) in shares:
                record["text_fraction"] = shares[int(record["index"])]
        (target / shard.name).write_text(json.dumps(records, indent=1))
    print("wrote %s" % target)


if __name__ == "__main__":
    main()
