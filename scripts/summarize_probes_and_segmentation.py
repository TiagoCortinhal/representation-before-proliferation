#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Linear probe and segmentation head summaries."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from representation_analysis.paper import MODEL_NAMES


def summarize_probes_and_seg(reference_dir: Path) -> dict[str, object]:
    """Load probe kappa and segmentation Dice summaries."""
    probes = json.loads((reference_dir / "probes.json").read_text())["tasks"]
    dice_fp = json.loads((reference_dir / "dice_per_model_FETAL_PLANES.json").read_text())
    dice_hc = json.loads((reference_dir / "dice_per_model_HC18.json").read_text())
    return {
        "models": list(MODEL_NAMES),
        "probe_tasks": sorted(probes.keys()),
        "dice_fp_models": len(dice_fp.get("per_model", dice_fp)),
        "dice_hc_models": len(dice_hc.get("per_model", dice_hc)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    parser.parse_args()
    root = Path(os.environ.get("REPR_ROOT", Path(__file__).resolve().parents[1]))
    print(json.dumps(summarize_probes_and_seg(root / "results" / "reference"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
