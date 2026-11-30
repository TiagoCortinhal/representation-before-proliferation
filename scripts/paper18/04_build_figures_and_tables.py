#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Build summary JSON and regenerate manifold figures."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from panel18 import COHORTS_18, PANEL_18, repo_root


def build_paper_tables_summary(paper_dir) -> dict[str, object]:
    """Collect model specs, cohort specs, and manifold quality metrics."""
    mq = json.loads((paper_dir / "wv_manifold_quality.json").read_text())["results"]["today_raw"]
    return {
        "table1_models": [m.__dict__ for m in PANEL_18],
        "cohorts": [c.__dict__ for c in COHORTS_18],
        "manifold_quality_today_raw": {
            c: {k: v for k, v in cv.items() if k != "coords_2d"}
            for c, cv in mq["per_cohort"].items()
        },
        "common_groups_all_four_cohorts": mq["common_groups_all_four_cohorts"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-manifolds", action="store_true", help="Regenerate manifold figures.")
    args = parser.parse_args()

    root = repo_root()
    paper_dir = root / "results" / "paper18"
    summary = build_paper_tables_summary(paper_dir)
    out_path = paper_dir / "paper_tables_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")

    if args.with_manifolds:
        subprocess.run([sys.executable, str(root / "scripts" / "plot_trained18_manifolds.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
