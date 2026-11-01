#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Do the fixed scanner patterns fall INSIDE the Task 1 window crops? CPU.

`check_fixed_patterns.py` says a pattern exists at a fixed position and how many of a scanner's
frames carry it. That alone does not touch any result: the head-only control does not embed whole
frames, it embeds a 179 px square inside the Brain mask and another the same size outside it. A
burned-in band that always falls in the margin is a property of the data and nothing more. A band
that lands inside the crops is a candidate explanation for the scanner being decodable from
``head_window``, which is a Task 1 result the K80 has already measured.

So this reports, per frame, the share of the crop's COLUMNS that sit in a recurring band column,
and summarises it as the three numbers that decide the question:

* the MEDIAN share, which says what a typical crop contains;
* the share of crops with ANY overlap, which bounds how much of the result could involve a band
  at all -- if this is near zero the band cannot be carrying the scanner;
* the share above 10%, which is the part where a band is a substantial fraction of the input
  rather than a few columns at an edge.

**Columns, not area.** The patterns are column runs spanning the full height, so a crop's overlap
is decided entirely by its horizontal extent; computing an area would multiply every share by the
same factor and suggest a two-dimensional measurement that was not made.

**This is evidence of opportunity, not of use.** A band inside a crop could carry the scanner; it
does not follow that the encoder reads it, and nothing here measures that. The honest claim this
supports is conditional, and a near-zero result is the informative direction: it would RULE OUT
the bands as the mechanism, which is the stronger of the two possible findings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.frames import block_m, head_windows
from representation_analysis.experiments.frames.detector_masks import masking_transform

CONDITIONS = ("head_window", "outside_window")


def summarise(shares: list) -> dict:
    """The three numbers, plus the quantiles that show the shape behind them."""
    if not shares:
        return {"n": 0, "note": "no crop was placed for this scanner"}
    values = np.asarray(shares, dtype=float)
    return {
        "n": int(values.size),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "share_with_any_overlap": float((values > 0).mean()),
        "share_above_10pc": float((values > 0.10).mean()),
        "quantiles": {q: float(np.quantile(values, q))
                      for q in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patterns", required=True,
                    help="the report written by check_fixed_patterns.py")
    ap.add_argument("--crops", required=True, help="window_crops_179.npz")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N frames, for the smoke test")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from PIL import Image

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        every = np.array([str(p) for p in stored["path"]])[cohort.keep]
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    if args.rows:
        rows = np.load(args.rows)
        row_record = {"source": args.rows}
    else:
        rows = np.load(config.row_set(block_m.SHARED_ROWS))
        row_record = config.row_set_record(block_m.SHARED_ROWS)

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")

    # The crop cache names the row set it was placed on. Reading that from the FILE rather than
    # assuming the 2,563 set is the point: load_crops refuses a row-set mismatch, and the cache
    # was written during extraction, which places on the mask-bearing set and not on this one.
    with np.load(args.crops) as stored_crops:
        placed_rows = np.asarray(stored_crops["row"], dtype=np.int64)
    crops = head_windows.load_crops(args.crops, placed_rows, head_windows.CHOSEN_SIDE, (661, 959))
    print("crops cover %d rows; the row set here has %d" % (placed_rows.size, len(rows)),
          flush=True)

    # The recurring column patterns, keyed by scanner and by EXACT frame size. Keyed by size
    # because that is how check_fixed_patterns computed them: a column index is only meaningful
    # beside the width it was measured on.
    patterns = json.loads(Path(args.patterns).read_text())
    bands_by: dict = {}
    for machine, block in patterns.get("per_scanner", {}).items():
        for key, group in (block.get("groups") or {}).items():
            found = (group.get("fixed_patterns") or {}).get("columns")
            if found:
                bands_by[(machine, key)] = found

    if not bands_by:
        print("no recurring column pattern was reported for any scanner; nothing to overlap",
              flush=True)

    record: dict = {"design": __doc__, "commit": args.commit,
                    "provenance": config.provenance(), "row_set": row_record,
                    "patterns_from": args.patterns, "crops_from": args.crops,
                    "side": head_windows.CHOSEN_SIDE,
                    "scanners_with_patterns": sorted({m for m, _ in bands_by}),
                    "per_scanner": {}}

    for machine in sorted({str(s) for s in scanner_all[rows].tolist()}):
        chosen = [int(r) for r in rows if scanner_all[r] == machine]
        if args.limit:
            chosen = chosen[:args.limit]
        shares: dict = {c: [] for c in CONDITIONS}
        skipped = {"not_placed": 0, "no_pattern_for_size": 0, "no_crop_record": 0}

        for row in chosen:
            frame = masked(Image.open(str(every[row])).convert("RGB"), str(every[row]))
            width, height = frame.size
            found = bands_by.get((machine, "%dx%d" % (height, width)))
            if not found:
                skipped["no_pattern_for_size"] += 1
                continue
            in_band = np.zeros(width, dtype=bool)
            for band in found:
                in_band[band["start"]:band["stop"]] = True

            for condition in CONDITIONS:
                crop = crops.get(condition, {}).get(int(row))
                if crop is None:
                    skipped["no_crop_record"] += 1
                    continue
                if not crop.placed:
                    skipped["not_placed"] += 1
                    continue
                left, _, right, _ = crop.on(height, width)
                left, right = max(0, left), min(width, right)
                if right <= left:
                    continue
                shares[condition].append(float(in_band[left:right].mean()))

        record["per_scanner"][machine] = {
            "n_frames": len(chosen),
            "has_recurring_pattern": any(m == machine for m, _ in bands_by),
            "skipped": skipped,
            **{condition: summarise(shares[condition]) for condition in CONDITIONS},
        }
        print("\n%s  (%d frames)" % (machine, len(chosen)), flush=True)
        for condition in CONDITIONS:
            got = record["per_scanner"][machine][condition]
            if got.get("n"):
                print("  %-15s n=%4d  median %.4f  any overlap %.3f  above 10%% %.3f"
                      % (condition, got["n"], got["median"], got["share_with_any_overlap"],
                         got["share_above_10pc"]), flush=True)
            else:
                print("  %-15s %s" % (condition, got.get("note", "nothing measured")), flush=True)
        if any(skipped.values()):
            print("  skipped: %s" % skipped, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
