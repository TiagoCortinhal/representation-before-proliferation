#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Build summary JSON and regenerate manifold figures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from representation_analysis.paper import COHORTS, MODELS


def build_tables_summary(reference_dir: Path) -> dict[str, object]:
    """Collect model specs, cohort specs, and manifold quality metrics."""
    mq_data = json.loads((reference_dir / "manifold_quality.json").read_text())["results"]
    raw_block = next(iter(mq_data.values()))
    return {
        "models": [m.__dict__ for m in MODELS],
        "cohorts": [c.__dict__ for c in COHORTS],
        "manifold_quality": {
            c: {k: v for k, v in cv.items() if k != "coords_2d"}
            for c, cv in raw_block["per_cohort"].items()
        },
        "common_groups_all_four_cohorts": raw_block["common_groups_all_four_cohorts"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-manifolds", action="store_true", help="Regenerate manifold figures.")
    args = parser.parse_args()

    root = Path(os.environ.get("REPR_ROOT", Path(__file__).resolve().parents[1]))
    reference_dir = root / "results" / "reference"
    summary = build_tables_summary(reference_dir)
    out_path = reference_dir / "tables_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")

    if args.with_manifolds:
        subprocess.run([sys.executable, str(root / "scripts" / "plot_manifolds.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
