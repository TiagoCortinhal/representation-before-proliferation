# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Linear CKA and mutual k-NN between models, with a permuted floor and a within-category null."""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np

from ...registry import analyses, Analysis, Requirements
from ...config import Config
from ...encoders import registry
from ...inputs import FrameSource
from ...measures import Similarity, encoder_bootstrap
from .stitching import Stitching


@analyses.register()
class CKA(Analysis):
    """Linear CKA and mutual k-NN between models, with a permuted floor and a within-category null.

    Both are computed on the held-out rows of each patient fold for the unordered model pairs,
    in 150 unwhitened components (whitened cancelled 5 Nov 2026). The within-category null
    shuffles rows inside each scanner-by-plane cell.
    """

    name = "cka"
    design = (
        "Linear CKA and mutual k-NN between models, with a permuted floor and a within-category null. "
        "Computed on held-out rows of each patient fold for unordered model pairs, "
        "in 150 unwhitened components."
    )
    requires = Requirements(
        columns=("plane", "machine", "patient"),
        min_encoders=2,
        description="pairwise across encoders, needs plane/machine/patient for within-cell null"
    )

    def __init__(self, config: Config | None = None, width: int = 150, k: int = 10, seed: int = 0) -> None:
        super().__init__(config)
        self.width = width
        self.k = k
        self.seed = seed

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--cache", type=Path,
                            help="Cache directory (default: cohort's text-filled cache)")
        parser.add_argument("--labels", type=Path,
                            help="Labels file path (default: cohort's default)")
        parser.add_argument("--encoders", nargs="*",
                            help="Encoder names (default: paper audit set)")
        parser.add_argument("--width", type=int, default=150,
                            help="PCA width (default: 150)")
        parser.add_argument("--k", type=int, default=10,
                            help="k for k-NN (default: 10)")
        parser.add_argument("--seed", type=int, default=0,
                            help="Random seed (default: 0)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        plane = np.asarray(labels.plane).astype(int)
        machine = np.asarray(labels.machine).astype(int)
        patient = np.asarray(labels.patient).astype(str)
        cell = np.asarray(["%d|%d" % (m, p) for m, p in zip(machine, plane)])

        stitching = Stitching(self.config, width=self.width)
        spaces = stitching.load_spaces_for_features(features, encoders, self.width)
        folds = stitching.folds(plane, patient)
        pairs = list(itertools.combinations(sorted(spaces), 2))

        store: dict[str, dict] = {}
        rng = np.random.default_rng(self.seed)

        for number, fold in enumerate(folds, start=1):
            started = time.time()
            rows = fold.test
            group = patient[rows]
            order = rng.permutation(len(rows))
            cell_order = Similarity.within_cell_permutation(cell[rows], self.seed)
            found = {
                name: stitching.neighbours_outside_group(spaces[name][rows], group, self.k)
                for name in spaces
            }
            for left, right in pairs:
                a, b = spaces[left][rows], spaces[right][rows]
                for measure, value in [
                    ("mutual_knn", Stitching.mutual_overlap(found[left], found[right])),
                    (
                        "mutual_knn_permuted_floor",
                        stitching.permuted_overlap(found[left], found[right]),
                    ),
                    (
                        "mutual_knn_within_cell",
                        Stitching.within_cell_overlap(found[left], found[right], cell_order),
                    ),
                    ("linear_cka", Stitching.linear_cka(a, b)),
                    ("linear_cka_permuted_floor", Stitching.linear_cka(a[order], b)),
                    ("linear_cka_within_cell", Stitching.within_cell_cka(a, b, cell_order)),
                ]:
                    store.setdefault(measure, {}).setdefault("|".join((left, right)), []).append(value)
            print(
                "  fold %d  %d pairs in %5.1f s" % (number, len(pairs), time.time() - started),
                flush=True,
            )

        pooled = {
            measure: {key: float(np.mean(values)) for key, values in table.items()}
            for measure, table in store.items()
        }
        means = {measure: float(np.mean(list(table.values()))) for measure, table in pooled.items()}

        pair_tuples = [tuple(p.split("|")) for p in pairs_keys] if (pairs_keys := list(pooled.get("linear_cka", {}).keys())) else []
        intervals = {}
        if pair_tuples:
            for measure in ("linear_cka", "mutual_knn"):
                if measure in pooled:
                    vals = [pooled[measure]["|".join(p)] for p in pair_tuples]
                    intervals[measure] = encoder_bootstrap(pair_tuples, vals, encoders=encoders)

        return {
            "n_frames": labels.n_frames,
            "width": self.width,
            "k": self.k,
            "folds": len(folds),
            "n_pairs": len(pairs),
            "encoders": encoders,
            "means": means,
            "intervals": intervals,
            "per_pair": pooled,
        }


def _run_legacy(
    cache: Path,
    labels_path: Path | None,
    encoders: list[str] | None,
    width: int,
    k: int,
    out: Path,
) -> None:
    """Legacy script shim - maintained for compatibility."""
    from ...cohorts.labels.fp_labels import load_fp_labels

    config = Config()
    _, provenance = load_fp_labels(cache, labels_path)

    labels_obj = FrameSource(config).cohort("FETAL_PLANES", labels_path=labels_path, include_catch_all=False)
    encoders = encoders or list(registry.PAPER_AUDIT)
    encoders = FrameSource.available(cache, encoders)

    features = {}
    for name in encoders:
        features[name] = np.load(cache / f"E_{name}.npy")[labels_obj.keep].astype(np.float32)

    analysis = CKA(config, width=width, k=k)
    result = analysis.execute(labels_obj, features, encoders)
    result.payload["cache"] = str(cache)
    result.payload["labels"] = provenance
    result.write(out)
    print("wrote %s" % out)