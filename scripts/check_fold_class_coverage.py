#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Which (bin, fold, target) combinations train a probe that has never seen one of the classes.

Run::

    PYTHONPATH=src:scripts python scripts/check_fold_class_coverage.py \\
        --means out/<commit>/results/radial_means --out <folder>/fold_class_coverage.json

``probe_once`` gives a frame probability 0.0 for its true class when that class is absent from its
fold's training rows: the probe genuinely cannot put mass there. That is the right number, but it
is not a measurement of the representation, and a figure built on the mean probability of the true
class needs to know how often it happened and where.

**This needs no probe and no rerun.** Whether a class reaches a fold's training set is a property
of three things that are all already on disk -- the frames present in the bin, the patient-grouped
fold split, and the labels -- and of nothing the probe does. Recomputing it from the stored bin
means is therefore exact rather than an estimate, and it stays correct if the probe is ever
re-tuned.

The fold split comes from ``ProbeSuite.folds``, the same call the probe makes, so this cannot
drift from what actually ran.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TARGETS = ("scanner", "subplane")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--means", required=True, help="directory of <arm>.npz bin means")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial, radial_decoding
    from representation_analysis.measures import ProbeSuite

    config = Config()
    config.apply_threads()
    suite = ProbeSuite(config)
    labels = radial.bin_labels()

    affected = []
    arms = 0
    combinations = 0

    for path in sorted(Path(args.means).glob("*.npz")):
        arms += 1
        with np.load(path, allow_pickle=True) as stored:
            counts = stored["counts"]
            patient = stored["patient"]
            values = {"scanner": np.array([str(s) for s in stored["scanner"]]),
                      "subplane": np.array([str(s) for s in stored["subplane"]])}
        for position, label in enumerate(labels):
            present = counts[:, position] > 0
            if present.sum() < radial_decoding.MIN_FRAMES_FOR_PROBE:
                continue
            folds = suite.folds(patient[present])
            for target in TARGETS:
                mine = values[target][present]
                every = set(np.unique(mine).tolist())
                for number, mask in enumerate(folds):
                    combinations += 1
                    trained = set(np.unique(mine[~mask]).tolist())
                    missing = sorted(every - trained)
                    if missing:
                        affected.append({
                            "arm": path.stem, "bin": label, "target": target,
                            "fold": number, "missing_classes": missing,
                            "n_held_out_frames_of_missing_class":
                                int(np.isin(mine[mask], missing).sum())})

    report = {"n_arms": arms, "n_combinations_checked": combinations,
              "n_affected": len(affected), "affected": affected,
              "rule": ("probe_once gives probability 0.0 for a true class absent from the fold's "
                       "training rows; this lists every (arm, bin, target, fold) where that "
                       "happens")}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))

    print("arms %d, (arm, bin, target, fold) combinations checked %d"
          % (arms, combinations), flush=True)
    print("affected by a missing training class: %d" % len(affected), flush=True)
    for entry in affected:
        print("  %-26s %-14s %-9s fold %d  missing %s  (%d held-out frames)"
              % (entry["arm"], entry["bin"], entry["target"], entry["fold"],
                 ",".join(entry["missing_classes"]),
                 entry["n_held_out_frames_of_missing_class"]), flush=True)
    print("\n%s" % ("CHECK_OK: no fold ever missed a class"
                    if not affected else
                    "NOTE: %d combinations affected, listed above" % len(affected)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
