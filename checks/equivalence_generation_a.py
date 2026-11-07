# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The retired helpers against the classes that replaced them, on the same inputs.

Three module-level helpers were retired when the script layer moved onto the class API, and each
one had call sites that produced published numbers. This check holds the retired copy in
``superseded/generation_a/`` beside its replacement and asserts they agree, so "the port moved no
number" is a measurement here rather than a claim in a commit message.

    probing.GroupedProbe.out_of_fold   ->  ProbeSuite.out_of_fold
    probing.balanced_accuracy          ->  ProbeSuite.balanced_accuracy
    probing.corrected                  ->  Config.probes.corrected
    spaces.restricted                  ->  FrameSource.restricted
    spaces.available                   ->  FrameSource.available
    legacy.stitching.whitened          ->  Stitching.reduced

**Why synthetic inputs are enough here, and where they are not.** Each of these is a pure function
of its arguments with no cohort-specific branch, so a random matrix exercises the same code path
the cache does; the fold partition is the one thing that depends on the data's shape, and it is
swept over patient counts below rather than tested at one. What this check does NOT establish is
that the experiment modules calling them produce the published rows: that needs the caches and is
the gate's job, not this file's.

**The fold partition is the only non-obvious equivalence.** ``GroupedProbe`` took
``splits = min(folds, len(unique))`` and strided by ``splits``; ``ProbeSuite`` always strides by
``Probes.folds`` and drops the folds that come back empty. Those agree for every patient count,
which is why the sweep below starts at one patient rather than at five.

Run it with:

    PYTHONPATH=src python checks/equivalence_generation_a.py --out checks/reports/generation_a.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

TOLERANCE = 0.0
"""Exact equality, deliberately.

Every pairing here is the same arithmetic reached through a different name, not a reimplementation,
so a non-zero difference means a behaviour change rather than floating-point noise. A tolerance
would hide exactly the thing the check exists to catch.
"""

PLANE_CHANCE, MACHINE_CHANCE = 1.0 / 6.0, 1.0 / 3.0


def _retired_balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
    classes = np.unique(truth)
    recalls = [float((prediction[truth == c] == c).mean()) for c in classes if (truth == c).any()]
    return float(np.mean(recalls)) if recalls else float("nan")


def _retired_corrected(value: float, chance: float = PLANE_CHANCE) -> float:
    return (value - chance) / (1.0 - chance)


@dataclass(frozen=True)
class _RetiredFittedProbe:
    scaler: StandardScaler
    reducer: PCA | None
    model: LogisticRegression

    def transform(self, features: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(features)
        return scaled if self.reducer is None else self.reducer.transform(scaled)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict(self.transform(features))


@dataclass(frozen=True)
class _RetiredGroupedProbe:
    width: int | None = None
    whiten: bool = False
    penalty: float = 0.1
    max_iter: int = 2000
    seed: int = 0
    svd_solver: str = "auto"

    def fit(self, features: np.ndarray, labels: np.ndarray) -> _RetiredFittedProbe:
        scaler = StandardScaler().fit(features)
        scaled = scaler.transform(features)
        reducer = None
        if self.width is not None and self.width < scaled.shape[1]:
            reducer = PCA(n_components=self.width, whiten=self.whiten, random_state=self.seed,
                          svd_solver=self.svd_solver).fit(scaled)
            scaled = reducer.transform(scaled)
        model = LogisticRegression(C=self.penalty, max_iter=self.max_iter).fit(scaled, labels)
        return _RetiredFittedProbe(scaler, reducer, model)

    def out_of_fold(
        self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray, folds: int = 5
    ) -> np.ndarray:
        unique = np.unique(groups)
        splits = min(folds, len(unique))
        prediction = np.empty_like(labels)
        for fold in range(splits):
            held = np.isin(groups, unique[fold::splits])
            if held.all() or not held.any():
                continue
            fitted = self.fit(features[~held], labels[~held])
            prediction[held] = fitted.predict(features[held])
        return prediction


def _retired_reduced(features: np.ndarray, width: int, seed: int, whiten: bool) -> np.ndarray:
    scaled = StandardScaler().fit_transform(features.astype(np.float64))
    if width <= 0 or width >= scaled.shape[1]:
        return scaled
    return PCA(min(width, *scaled.shape), whiten=whiten, random_state=seed).fit_transform(scaled)


def _retired_restricted(labels, include_catch_all: bool = False) -> np.ndarray:
    from representation_analysis.config import CATCH_ALL

    machines = labels["machine"]
    if include_catch_all:
        return np.ones(len(machines), dtype=bool)
    names = [str(x) for x in labels["mach_names"]]
    return machines != names.index(CATCH_ALL)


def probe_cases() -> list:
    """Patient counts the fold partition is compared at, including the degenerate ones."""
    return [1, 2, 3, 4, 5, 6, 7, 9, 12, 30]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--dim", type=int, default=64)
    args = parser.parse_args()

    from representation_analysis import Config, FrameSource, ProbeSuite
    from representation_analysis.experiments.agreement.stitching import Stitching

    config = Config()
    suite = ProbeSuite(config)
    rows = []

    # ---- balanced accuracy -----------------------------------------------------------------------
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 6, 500)
    guess = rng.integers(0, 6, 500)
    rows.append({
        "name": "balanced_accuracy",
        "retired": float(_retired_balanced_accuracy(truth, guess)),
        "ported": float(ProbeSuite.balanced_accuracy(truth, guess)),
    })

    # ---- chance correction -----------------------------------------------------------------------
    for value, chance, classes in ((0.5, PLANE_CHANCE, 6),
                                   (0.8, MACHINE_CHANCE, 3)):
        rows.append({
            "name": "corrected(%.1f, 1/%d)" % (value, classes),
            "retired": float(_retired_corrected(value, chance)),
            "ported": float(config.probes.corrected(value, classes)),
        })

    # ---- the fold partition and the out-of-fold probe ---------------------------------------------
    for n_patients in probe_cases():
        rng = np.random.default_rng(n_patients)
        features = rng.normal(size=(args.rows, args.dim))
        labels = rng.integers(0, 3, args.rows)
        patient = rng.integers(0, n_patients, args.rows)

        retired_probe = _RetiredGroupedProbe(width=None, penalty=config.probes.logistic_c,
                                             svd_solver="full")
        retired = retired_probe.out_of_fold(features, labels, patient,
                                            folds=config.probes.folds)
        ported = suite.out_of_fold(features, labels, patient)

        # Degenerate folds leave entries untouched in both routes; compare where both assigned one.
        decided = np.zeros(len(labels), bool)
        for mask in suite.folds(patient):
            decided |= mask
        rows.append({
            "name": "out_of_fold(patients=%d)" % n_patients,
            "retired": float(ProbeSuite.balanced_accuracy(labels[decided], retired[decided]))
            if decided.any() else 0.0,
            "ported": float(ProbeSuite.balanced_accuracy(labels[decided], ported[decided]))
            if decided.any() else 0.0,
            "rows_decided": int(decided.sum()),
            "predictions_identical": bool(np.array_equal(retired[decided], ported[decided])),
        })

    # ---- the whitened space ----------------------------------------------------------------------
    stitching = Stitching(config)
    rng = np.random.default_rng(7)
    block = rng.normal(size=(400, 256))
    for width, whiten in ((150, True), (150, False), (16, True), (512, True)):
        # 512 exceeds the block's 256 columns, which is the branch that returns the standardised
        # features unrotated; included because it is the one case the two routes could disagree on.
        retired = _retired_reduced(block, width, config.probes.seed, whiten)
        ported = stitching.reduced(block, whiten=whiten, width=width)
        rows.append({
            "name": "whitened(width=%d, whiten=%s)" % (width, whiten),
            "retired": float(np.abs(retired).sum()),
            "ported": float(np.abs(ported).sum()),
            "max_abs_difference": float(np.abs(retired - ported).max()),
            "shapes_equal": retired.shape == ported.shape,
        })

    # ---- the label restriction -------------------------------------------------------------------
    labels = {"machine": np.array([0, 1, 2, 2, 1, 0]),
              "mach_names": np.array(["Voluson", "Aloka", "Other"], dtype=object)}
    for include in (False, True):
        retired = _retired_restricted(labels, include)
        ported = FrameSource.restricted(labels, include)
        rows.append({
            "name": "restricted(include_catch_all=%s)" % include,
            "retired": int(retired.sum()), "ported": int(ported.sum()),
            "masks_identical": bool(np.array_equal(retired, ported)),
        })

    failures = []
    for row in rows:
        if "error" in row:
            failures.append(row["name"]); continue
        if abs(row["retired"] - row["ported"]) > TOLERANCE:
            failures.append(row["name"])
        if row.get("predictions_identical") is False or row.get("masks_identical") is False:
            failures.append(row["name"])
        if row.get("max_abs_difference", 0.0) > TOLERANCE:
            failures.append(row["name"])

    report = {"check": "equivalence_generation_a", "tolerance": TOLERANCE,
              "n_comparisons": len(rows), "n_failures": len(failures),
              "failures": sorted(set(failures)), "rows": rows,
              "machine": config.machine()}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1, sort_keys=True))

    for row in rows:
        if "error" in row:
            print("  %-38s ERROR %s" % (row["name"], row["error"]))
            continue
        extra = ""
        if "max_abs_difference" in row:
            extra = "  max|d| %.3e" % row["max_abs_difference"]
        print("  %-38s retired %-14.10g ported %-14.10g%s"
              % (row["name"], row["retired"], row["ported"], extra))
    print("\n%d comparisons, %d failures" % (len(rows), len(failures)))
    if failures:
        print("FAILED: %s" % ", ".join(sorted(set(failures))))
        return 1
    print("PASS: every retired helper agrees exactly with the class that replaced it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
