#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Run the text detector again on text-filled frames, to find text the first pass missed.

Run in ``envs/paddle.yml``::

    PYTHONPATH=src:scripts python scripts/recheck_text.py --masks masks --cohort UCL \\
        --out recheck

By default the frames are those whose first-pass strings name a scanner or a biometry label;
``--only-frames`` names them instead. Each frame is filled as for the embeddings, padded as in the
first pass and read again. The strings and their boxes (no margin) go to ``<out>/<cohort>``, where
``rebuild_masks.py`` reads them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from representation_analysis.experiments.frames import detector_masks, text_masks

SHARD = 250


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", type=Path, required=True, help="the first-pass mask store")
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only-frames", nargs="*", type=int, default=None)
    return parser.parse_args()


def first_pass(masks: Path, cohort: str) -> dict[int, dict]:
    records = {}
    for shard in sorted((masks / cohort).glob("*_text.json")):
        for record in json.loads(shard.read_text()):
            records[int(record["index"])] = record
    return records


def at_risk(record: dict) -> bool:
    """Whether any first-pass string, kept or rejected, names a scanner or a biometry label."""
    texts = list(record.get("texts", [])) + [
        r.get("text") or "" for r in record.get("rejected", [])
    ]
    return text_masks.names_device(texts) or text_masks.names_readout(texts)


def main() -> None:
    args = parse()
    records = first_pass(args.masks, args.cohort)
    if args.only_frames:
        chosen = sorted(args.only_frames)
    else:
        chosen = sorted(index for index, record in records.items() if at_risk(record))
    print("%s: %d of %d frames" % (args.cohort, len(chosen), len(records)), flush=True)

    store = detector_masks.MaskStore(args.masks, args.cohort)
    out = []
    for position, index in enumerate(chosen):
        grey = np.asarray(Image.open(records[index]["path"]).convert("L"), dtype=np.uint8)
        filled = detector_masks.fill_flat(grey, store[index].visible("no-text"))
        detections = text_masks.detect(filled, margin=0)
        texts = [d.text for d in detections]
        out.append(
            {
                "index": index,
                "path": records[index]["path"],
                "texts": texts,
                "scores": [d.score for d in detections],
                "boxes": [list(d.box) for d in detections],
                "device_string": text_masks.names_device(texts),
                "readout_string": text_masks.names_readout(texts),
            }
        )
        if (position + 1) % 100 == 0:
            print("  %d of %d" % (position + 1, len(chosen)), flush=True)

    target = args.out / args.cohort
    target.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(out), SHARD):
        name = "%06d_text.json" % out[start]["index"]
        (target / name).write_text(json.dumps(out[start : start + SHARD], indent=1))
    residual = [r["index"] for r in out if r["device_string"] or r["readout_string"]]
    print("%d frames still show a scanner word or a label: %s" % (len(residual), residual))


if __name__ == "__main__":
    main()
