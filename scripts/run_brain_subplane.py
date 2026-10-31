#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Scanner against brain sub-plane within the fetal brain plane.

Run::

    PYTHONPATH=src:scripts python scripts/run_brain_subplane.py \\
        --out results/brain_subplane.json

The three brain sub-planes (trans-thalamic, trans-cerebellum, trans-ventricular) are the same
anatomy at three section levels, a finer label than the six planes. CPU only, from cached
embeddings. Labels and cell counts come from ``BrainSubplanes``; "Other" and "Not A Brain" are
excluded.

1. Image and patient counts per scanner and sub-plane, dropping cells under ``--min-cell``.
2. Chance-corrected sub-plane and scanner accuracy per model.
3. Scanner and sub-plane purity, neighbours from brain images of other patients.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.cohorts import SUBPLANES, BrainSubplanes
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import stitching
from representation_analysis.cohorts.fp_labels import add_labels_argument
from representation_analysis.measures import ProbeSuite

NEIGHBOUR_WIDTH = 150
"""Width of the whitened neighbourhood space."""


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=paths.cohort_root("FETAL_PLANES"))
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument(
        "--min-cell",
        type=int,
        default=40,
        help="drop scanner-by-sub-plane cells with fewer images",
    )
    parser.add_argument("--k", type=int, default=10, help="number of neighbours")
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def corrected(accuracy: float, classes: int) -> float:
    """Chance correction (a - 1/k) / (1 - 1/k)."""
    chance = 1.0 / classes
    return (accuracy - chance) / (1.0 - chance)


def decodability(
    features: dict, subplane: np.ndarray, machine: np.ndarray, patient: np.ndarray
) -> dict:
    """Part 2: chance-corrected sub-plane and scanner accuracy."""
    probe = ProbeSuite()
    rows, n_sub, n_mach = {}, len(set(subplane.tolist())), len(set(machine.tolist()))
    for name, values in features.items():
        sub = ProbeSuite.balanced_accuracy(subplane, probe.out_of_fold(values, subplane, patient))
        mach = ProbeSuite.balanced_accuracy(machine, probe.out_of_fold(values, machine, patient))
        rows[name] = {
            "subplane": sub,
            "scanner": mach,
            "subplane_corrected": corrected(sub, n_sub),
            "scanner_corrected": corrected(mach, n_mach),
        }
    beats = [n for n, r in rows.items() if r["scanner_corrected"] > r["subplane_corrected"]]
    return {
        "n_subplane_classes": n_sub,
        "n_scanner_classes": n_mach,
        "mean_subplane_corrected": float(np.mean([r["subplane_corrected"] for r in rows.values()])),
        "mean_scanner_corrected": float(np.mean([r["scanner_corrected"] for r in rows.values()])),
        "models_scanner_above_subplane": "%d/%d" % (len(beats), len(rows)),
        "exceptions": sorted(set(rows) - set(beats)),
        "per_model": rows,
    }


def purity_of(values: np.ndarray, labels: np.ndarray, patient: np.ndarray, k: int) -> float:
    """Chance-corrected purity, neighbours from other patients.

    Chance is the sum of squared class shares, far from 1/k under the scanner imbalance.
    """
    found = stitching.neighbours_outside_group(
        stitching.whitened(values, NEIGHBOUR_WIDTH), patient, k
    )
    shares = np.array([float((labels == value).mean()) for value in np.unique(labels)])
    return stitching.purity(found, labels, float((shares**2).sum()))["corrected"]


def purity(
    features: dict, subplane: np.ndarray, machine: np.ndarray, patient: np.ndarray, k: int
) -> dict:
    """Part 3: scanner and sub-plane purity among brain images."""
    rows = {
        name: {
            "scanner": purity_of(values, machine, patient, k),
            "subplane": purity_of(values, subplane, patient, k),
        }
        for name, values in features.items()
    }
    beats = [n for n, r in rows.items() if r["scanner"] > r["subplane"]]
    return {
        "k": k,
        "space": "%d whitened components" % NEIGHBOUR_WIDTH,
        "neighbours": "drawn from brain images of other patients only",
        "mean_scanner": float(np.mean([r["scanner"] for r in rows.values()])),
        "mean_subplane": float(np.mean([r["subplane"] for r in rows.values()])),
        "models_scanner_above_subplane": "%d/%d" % (len(beats), len(rows)),
        "exceptions": sorted(set(rows) - set(beats)),
        "per_model": rows,
    }


def main() -> None:
    args = parse()
    view = BrainSubplanes.from_labels(
        args.cache, args.labels, args.cache.parent / paths.RAW_FETAL_PLANES_CACHE, args.root
    )
    brain = view.brain_rows

    cells = view.cells(brain, args.min_cell)
    part_one = cells.to_json()
    print(
        "part 1: %d brain images, %d cells, dropped %s"
        % (brain.sum(), len(cells.per_cell), cells.cells_dropped or "nothing"),
        flush=True,
    )

    full = brain & view.keep_full_cells(cells.cells_dropped)
    subplane, machine, patient = view.restricted(full)
    print(
        "        %d images kept after the %d-image floor" % (full.sum(), args.min_cell), flush=True
    )

    features = {}
    for name in args.encoders:
        path = args.cache / ("E_%s.npy" % name)
        if path.exists():
            features[name] = np.load(path)[full]
    if not features:
        raise SystemExit("no cached embeddings found in %s" % args.cache)
    print("        %d encoders" % len(features), flush=True)

    report = {
        "design": __doc__,
        "cache": args.cache.name,
        "cohort": args.root.name,
        "provenance": dict(view.provenance),
        "n_brain_images": int(brain.sum()),
        "n_kept": int(full.sum()),
        "subplanes": list(SUBPLANES),
        "counts": part_one,
    }

    report["decodability"] = decodability(features, subplane, machine, patient)
    print(
        "part 2: scanner %.4f against sub-plane %.4f, scanner wins in %s"
        % (
            report["decodability"]["mean_scanner_corrected"],
            report["decodability"]["mean_subplane_corrected"],
            report["decodability"]["models_scanner_above_subplane"],
        ),
        flush=True,
    )

    report["purity"] = purity(features, subplane, machine, patient, args.k)
    print(
        "part 3: scanner purity %.4f against sub-plane %.4f, scanner wins in %s"
        % (
            report["purity"]["mean_scanner"],
            report["purity"]["mean_subplane"],
            report["purity"]["models_scanner_above_subplane"],
        ),
        flush=True,
    )

    args.out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
