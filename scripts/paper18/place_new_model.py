#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""CLI wrapper for `representation_analysis.paper.ModelPlacer`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.paper import ModelPlacer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--cohort", default="FETAL_PLANES", choices=("FETAL_PLANES", "HC18", "UCL", "AFRICAN"))
    ap.add_argument("--model-name", default="CandidateModel")
    ap.add_argument("--embeddings", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    placer = ModelPlacer(args.bundle_dir, args.cohort)
    if args.draws is not None:
        placer.calibrator.draws = int(args.draws)
    placer.calibrator.seed = int(args.seed)

    res = placer.place(np.load(args.embeddings), model_name=args.model_name)
    print(f"Placement of {args.model_name} on {args.cohort} (n={res['n_selected']}, K={res['calibration_draws_K']}):")
    for idx, r in enumerate(res["ranked_models"], 1):
        dcka = f" dCKA={r['deconfounded_cka']['calibrated']:.3f}" if "deconfounded_cka" in r else ""
        print(
            f"  {idx:2d}. {r['reference_model']:14s}  "
            f"Procr={r['procrustes']['calibrated']:.3f}  "
            f"CKA={r['debiased_cka']['calibrated']:.3f}{dcka}  "
            f"mKNN={r['mutual_knn']['calibrated']:.3f}  "
            f"CKNNA={r['cknna']['calibrated']:.3f}"
        )
    if args.out is not None:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
