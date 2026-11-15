# SPDX-License-Identifier: CC-BY-4.0
"""Generate standalone ResNet capacity vs. convergence figures."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from representation_analysis.experiments.capacity.capacity_plots import (
    generate_capacity_suite,
)


def main() -> int:
    repo_root = Path(os.environ.get("REFACTOR_ROOT", Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "results" / "resnet_depth_ladder" / "item16b_resnet_series.json",
        help="Path to a resnet_series JSON record.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "figures" / "resnet_capacity_convergence",
        help="Output directory for figures and summary JSON.",
    )
    parser.add_argument("--slug", default="resnet_a1_capacity")
    parser.add_argument("--formats", default="png,pdf")
    parser.add_argument("--no-title", action="store_true", default=False)
    args = parser.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    summary = generate_capacity_suite(
        args.input,
        args.out_dir,
        slug=args.slug,
        formats=formats,
        show_title=not args.no_title,
    )
    print(f"Wrote {len(summary['files'])} figure(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
