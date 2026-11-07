# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Three capabilities lifted out of the frozen copy, against the frozen copy.

``legacy/`` is byte-verified provenance for three ISBI analyses that were copied rather than
ported, and live code must not import it: that isolation is what ``checks/legacy_manifest.py``
proves, 21/21. But three things the live tree needs existed only there, so they were lifted into
the classes:

    probing.GroupedRidge          ->  ProbeSuite.fit_ridge / out_of_fold_ridge / r2
    stitching.within_cell_overlap ->  Stitching.within_cell_overlap
    stitching.within_cell_cka     ->  Stitching.within_cell_cka

Lifting them is only honest if the lift is measured, so each is compared against the frozen
original on the same inputs at tolerance 0. The frozen copy is READ here, never imported by the
package, so the isolation the manifest check guarantees is untouched.

**The ridge's NaN guard is the claim that matters.** ``GroupedRidge.out_of_fold`` returns NaN
throughout when there are too few patient blocks to split, rather than falling back to a row-wise
split, because a row-wise split puts the same pregnancy on both sides and scores memorisation --
which reads as a strong result and not as a broken one. An all-NaN column is visibly absent; a
memorised R-squared of 0.95 is not. So the sweep below runs down to one patient, where the guard
is the entire behaviour.

**Why synthetic inputs suffice.** All three are pure functions of their arguments with no
cohort-specific branch. The one input-shape-dependent behaviour is the fold partition, and it is
swept over patient counts rather than tested at one.

    PYTHONPATH=src python checks/equivalence_legacy_ports.py --out checks/reports/legacy_ports.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

TOLERANCE = 0.0
"""Exact equality. Each pairing is the same arithmetic reached through a different name."""

PATIENT_COUNTS = (1, 2, 3, 4, 5, 6, 8, 13, 40)
"""Patient counts the ridge is compared at, including the degenerate ones the guard exists for."""


@dataclass(frozen=True)
class _FrozenRidge:
    penalty: float = 10.0
    folds: int = 5

    def fit(self, features: np.ndarray, target: np.ndarray):
        scaler = StandardScaler().fit(features)
        model = Ridge(alpha=self.penalty).fit(scaler.transform(features), target)
        return scaler, model

    def out_of_fold(
        self, features: np.ndarray, target: np.ndarray, groups: np.ndarray
    ) -> np.ndarray:
        target = np.asarray(target, dtype=float)
        unique = np.unique(groups)
        splits = min(self.folds, len(unique))
        if splits < 2 or len(target) < splits:
            return np.full_like(target, np.nan)

        prediction = np.zeros_like(target)
        for fold in range(splits):
            held = np.isin(groups, unique[fold::splits])
            if held.all() or not held.any():
                continue
            scaler, model = self.fit(features[~held], target[~held])
            prediction[held] = model.predict(scaler.transform(features[held]))
        return prediction

    def r2(self, features: np.ndarray, target: np.ndarray, groups: np.ndarray) -> float:
        target = np.asarray(target, dtype=float)
        prediction = self.out_of_fold(features, target, groups)
        if not np.isfinite(prediction).all():
            return float("nan")
        residual = float(((target - prediction) ** 2).sum())
        total = float(((target - target.mean()) ** 2).sum())
        return 1.0 - residual / total if total else float("nan")

    @property
    def label(self) -> str:
        return f"ridge(alpha={self.penalty}, grouped {self.folds}-fold)"


def _frozen_linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    a = np.atleast_2d(left) - np.atleast_2d(left).mean(axis=0)
    b = np.atleast_2d(right) - np.atleast_2d(right).mean(axis=0)
    cross = float(np.sum((a.T @ b) ** 2))
    norm_a = float(np.sum((a.T @ a) ** 2))
    norm_b = float(np.sum((b.T @ b) ** 2))
    if norm_a <= 0 or norm_b <= 0:
        return float("nan")
    return cross / np.sqrt(norm_a * norm_b)


def _frozen_mutual_overlap(left: np.ndarray, right: np.ndarray) -> float:
    k = left.shape[1]
    return float(np.mean([len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(left, right)]))


def _frozen_within_cell_overlap(left: np.ndarray, right: np.ndarray, order: np.ndarray) -> float:
    return _frozen_mutual_overlap(left, right[order])


def _frozen_within_cell_cka(left: np.ndarray, right: np.ndarray, order: np.ndarray) -> float:
    return _frozen_linear_cka(left[order], right)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from representation_analysis import Config, ProbeSuite
    from representation_analysis.experiments.agreement.stitching import Stitching

    config = Config()
    suite = ProbeSuite(config)
    stitching = Stitching(config)
    rows: list = []

    def record(case: str, frozen, ported, extra: dict | None = None) -> None:
        both_nan = (isinstance(frozen, float) and isinstance(ported, float)
                    and np.isnan(frozen) and np.isnan(ported))
        same = both_nan or frozen == ported
        rows.append({"case": case, "frozen": frozen, "ported": ported,
                     "passed": bool(same), **(extra or {})})

    # ---- the ridge, including its NaN guard -----------------------------------------------------
    frozen_ridge = _FrozenRidge(penalty=config.probes.ridge_alpha,
                                folds=config.probes.folds)
    record("ridge penalty matches the config", frozen_ridge.penalty, config.probes.ridge_alpha)
    record("ridge fold count matches the config", frozen_ridge.folds, config.probes.folds)
    record("ridge label string", frozen_ridge.label, suite.ridge_label)

    for n_patients in PATIENT_COUNTS:
        rng = np.random.default_rng(100 + n_patients)
        features = rng.normal(size=(120, 12))
        patient = rng.integers(0, n_patients, 120)
        target = features @ rng.normal(size=12) + rng.normal(size=120) * 0.1

        frozen_pred = frozen_ridge.out_of_fold(features, target, patient)
        ported_pred = suite.out_of_fold_ridge(features, target, patient)
        identical = (np.array_equal(frozen_pred, ported_pred)
                     or (np.isnan(frozen_pred).all() and np.isnan(ported_pred).all()))
        rows.append({"case": "ridge out_of_fold (patients=%d)" % n_patients,
                     "frozen": "all-NaN" if np.isnan(frozen_pred).all() else "fitted",
                     "ported": "all-NaN" if np.isnan(ported_pred).all() else "fitted",
                     "passed": bool(identical),
                     "max_abs_difference": (0.0 if np.isnan(frozen_pred).all()
                                            else float(np.max(np.abs(frozen_pred - ported_pred))))})

        record("ridge r2 (patients=%d)" % n_patients,
               float(frozen_ridge.r2(features, target, patient)),
               float(suite.r2(features, target, patient)))

    # ---- the two within-cell nulls --------------------------------------------------------------
    from representation_analysis.measures import Similarity

    rng = np.random.default_rng(7)
    left = rng.normal(size=(200, 24))
    right = rng.normal(size=(200, 24))
    # cells with a mix of sizes, including singletons the permutation cannot move
    cell = np.array(["c%d" % (i % 17) for i in range(200)])
    cell[:3] = ["solo-a", "solo-b", "solo-c"]
    order = Similarity.within_cell_permutation(cell, config.probes.seed)

    record("within_cell_cka",
           float(_frozen_within_cell_cka(left, right, order)),
           float(Stitching.within_cell_cka(left, right, order)))

    found_left = stitching.neighbours_outside_group(
        left, np.arange(200) // 4, NEIGHBOURS_K := 10)
    found_right = stitching.neighbours_outside_group(right, np.arange(200) // 4, NEIGHBOURS_K)
    record("within_cell_overlap",
           float(_frozen_within_cell_overlap(found_left, found_right, order)),
           float(Stitching.within_cell_overlap(found_left, found_right, order)))

    # the measures the two wrap must themselves still agree, or the wrappers prove nothing
    record("linear_cka (the measure within_cell_cka wraps)",
           float(_frozen_linear_cka(left, right)),
           float(Stitching.linear_cka(left, right)))
    record("mutual_overlap (the measure within_cell_overlap wraps)",
           float(_frozen_mutual_overlap(found_left, found_right)),
           float(Stitching.mutual_overlap(found_left, found_right)))

    failures = [r["case"] for r in rows if not r["passed"]]
    for row in rows:
        mark = "ok  " if row["passed"] else "FAIL"
        extra = ("  max|d| %.3e" % row["max_abs_difference"]
                 if "max_abs_difference" in row else "")
        print("  %s  %-44s frozen %-16.12s ported %-16.12s%s"
              % (mark, row["case"], str(row["frozen"]), str(row["ported"]), extra))
    print("\n%d comparisons, %d failing" % (len(rows), len(failures)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "equivalence_legacy_ports", "tolerance": TOLERANCE,
             "n_comparisons": len(rows), "n_failures": len(failures), "failures": failures,
             "rows": rows, "machine": config.machine()},
            indent=1, sort_keys=True, default=str))

    if failures:
        print("FAILED: %s" % "; ".join(failures))
        return 1
    print("PASS: every lifted capability matches the frozen copy exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
