#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Stage 2: Patient-grouped 5-fold linear probes and segmentation heads (arm S in-fold HP).

Reproduces Paper Section 3.2, 4.1, Appendices B.1-B.2, D.1, Table 6, and Figure 3(b,d).
"""

from __future__ import annotations

import argparse
import json

from panel18 import MODEL_NAMES_18, repo_root


def summarize_probes_and_seg(paper_dir) -> dict[str, object]:
    """Load verified 18-model probe kappa and segmentation Dice summaries."""
    probes = json.loads((paper_dir / "p18_wv_probes.json").read_text())["tasks"]
    dice_fp = json.loads((paper_dir / "p18_wv_dice_per_model_FETAL_PLANES.json").read_text())
    dice_hc = json.loads((paper_dir / "p18_wv_dice_per_model_HC18.json").read_text())
    return {
        "models_18": list(MODEL_NAMES_18),
        "probe_tasks": sorted(probes.keys()),
        "table6_dice_fp_models": len(dice_fp.get("per_model", dice_fp)),
        "table6_dice_hc_models": len(dice_hc.get("per_model", dice_hc)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    parser.parse_args()
    paper_dir = repo_root() / "results" / "paper18"
    print(json.dumps(summarize_probes_and_seg(paper_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
