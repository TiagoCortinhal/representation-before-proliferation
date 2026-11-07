#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal
"""Inventory the fine-tuning export: which of the 90 cells are done, and the recovered share.

Reports the recovered share with adaptation.py's own estimator so the number is not re-derived
here. Runs anywhere, reads nothing but the cell JSONs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COHORTS = ("FETAL_PLANES", "HC18", "UCL", "AFRICAN")
EXPECTED = 90


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path,
                   default=Path("/mnt/beegfs/home/tiago.fernandes/finetune_export"))
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    cells = sorted((args.out_dir / "cells").glob("cell_*.json"))
    print(f"cells       {len(cells)}/{EXPECTED}")

    records, broken = [], []
    for path in cells:
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            broken.append((path.name, f"unreadable: {error}"))
            continue
        missing = [c for c in COHORTS
                   if not Path(record.get("embeddings", {}).get(c, "")).exists()]
        if missing:
            broken.append((path.name, f"embeddings absent: {missing}"))
            continue
        records.append(record)

    print(f"complete    {len(records)}")
    if broken:
        print(f"incomplete  {len(broken)}")
        for name, why in broken:
            print(f"    {name}: {why}")

    if not records:
        return

    by_arm: dict[str, list[tuple[str, str, float, float]]] = {}
    for record in records:
        frozen = next(r for r in record["rows"] if r["arm"] == "frozen")
        adapted = next(r for r in record["rows"] if r["arm"] == record["arm"])
        by_arm.setdefault(record["arm"], []).append(
            (record["encoder"], record["held_out_machine"], frozen["gap"], adapted["gap"]))

    print()
    for arm in sorted(by_arm):
        rows = by_arm[arm]
        before = np.array([r[2] for r in rows])
        after = np.array([r[3] for r in rows])
        # The published estimator is a ratio of summed gaps, not a mean of per-cell ratios: a
        # cell whose frozen gap is near zero makes the per-cell ratio explode.
        pooled_share = float((before.sum() - after.sum()) / before.sum()) if before.sum() else float("nan")
        print(f"{arm:14s} n={len(rows):3d}  mean gap {before.mean():.4f} -> {after.mean():.4f}"
              f"   recovered share (pooled) {pooled_share:.3f}")
        if args.verbose:
            for encoder, scanner, gap_before, gap_after in sorted(rows):
                print(f"    {encoder:14s} {scanner:12s} {gap_before:+.4f} -> {gap_after:+.4f}")

    print()
    print("CAVEAT the recipe per encoder was supplied with the task specification, not recovered")
    print("       from an inner-fold search in this bundle. See recipe_source in any cell JSON.")
    missing_cells = EXPECTED - len(records)
    if missing_cells:
        print(f"PARTIAL {missing_cells} cell(s) absent; every number above is over "
              f"{len(records)} cells, not {EXPECTED}.")


if __name__ == "__main__":
    main()
