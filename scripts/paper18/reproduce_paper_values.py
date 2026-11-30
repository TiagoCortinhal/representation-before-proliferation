#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""CLI wrapper for `representation_analysis.paper.PaperResultsLoader` (Tables 3, 4, 5)."""

from __future__ import annotations

import os
from pathlib import Path

from representation_analysis.paper import PaperResultsLoader


def main() -> int:
    root = Path(os.environ.get("REFACTOR_ROOT", Path(__file__).resolve().parents[2]))
    loader = PaperResultsLoader(root / "results" / "paper18")

    print("=== Tables 3 & 4: Procrustes Pretraining Group Contrasts ===")
    for cohort, contrasts in loader.pretraining_contrasts().items():
        for cname, stats in contrasts.items():
            lo, hi = stats["ci95_models"]
            print(
                f"  {cohort:12s} | {cname:14s}: same={stats['same']:.2f} diff={stats['different']:.2f} "
                f"diff={stats['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            )

    print("\n=== Table 5: Mean Similarity Before and After Calibration ===")
    for cohort, measures in loader.calibration_summary().items():
        for mname, vals in measures.items():
            print(f"  {cohort:12s} | {mname:16s}: before={vals['before']:.2f}, after={vals['after']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
