#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Scanner accuracy after LEACE erasure, and plane accuracy on an unseen scanner after erasure.

Run::

    PYTHONPATH=src:scripts python scripts/run_leace_diagnostic.py \\
        --cache fp_emb_notext --labels fp_emb --out results/leace_diagnostic.json

The scanner is erased with LEACE in 150 whitened components and a scanner probe on the erased
features is compared with always predicting the training majority. Plane accuracy, pooled and on
an unseen scanner, is measured with no erasure, LEACE and a random eraser of the same rank, each
eraser fitted on training rows only. The change in unseen-scanner accuracy after LEACE gets a 95%
percentile bootstrap interval over models, with one index set drawing both arms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import stitching
from representation_analysis.experiments.concepts.erasure import leace_fit, random_eraser
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource

SEED = 0
"""Seed of the random eraser."""
PENALTY = 0.1
MAX_ITER = 2000
FOLDS = 5
ARMS = ("none", "leace", "random_rank_matched")
DRAWS = 10000


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--width", type=int, default=150)
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def paired_interval(after: np.ndarray, before: np.ndarray) -> list[float]:
    """95% bootstrap interval of the mean of ``after - before`` over models."""
    index = np.random.default_rng(SEED).integers(0, after.size, size=(DRAWS, after.size))
    drawn = after[index].mean(axis=1) - before[index].mean(axis=1)
    return [float(np.percentile(drawn, 2.5)), float(np.percentile(drawn, 97.5))]


def fit_probe(features: np.ndarray, target: np.ndarray) -> LogisticRegression:
    """Fit the logistic probe on features as they are, without re-standardising."""
    return LogisticRegression(C=PENALTY, max_iter=MAX_ITER, multi_class="multinomial").fit(
        features, target
    )


def folds_over(patient: np.ndarray, count: int = FOLDS) -> list[np.ndarray]:
    unique = np.unique(patient)
    return [np.isin(patient, unique[index::count]) for index in range(min(count, len(unique)))]


def scanner_after_leace(rows: np.ndarray, machine: np.ndarray, patient: np.ndarray) -> dict:
    """Held-out scanner accuracy after erasing the scanner from all rows."""
    eraser, rank = leace_fit(rows, machine)
    erased = eraser(rows)
    held = np.empty_like(machine)
    majorities = []
    for mask in folds_over(patient):
        if mask.all() or not mask.any():
            continue
        held[mask] = fit_probe(erased[~mask], machine[~mask]).predict(erased[mask])
        counts = np.bincount(machine[~mask])
        majorities.append(float(counts.max() / counts.sum()))
    return {
        "held_out_top_one": float((machine == held).mean()),
        "held_out_balanced": float(ProbeSuite.balanced_accuracy(machine, held)),
        "training_majority": float(np.mean(majorities)),
        "rank": int(rank),
    }


def transfer(
    rows: np.ndarray, plane: np.ndarray, machine: np.ndarray, patient: np.ndarray, names: list
) -> dict:
    """Pooled and unseen-scanner plane accuracy with no erasure, LEACE and a random eraser."""
    out: dict[str, dict] = {}
    for arm in ARMS:

        def erase(train_rows: np.ndarray, train_machine: np.ndarray):
            if arm == "none":
                return lambda x: x
            eraser, rank = leace_fit(train_rows, train_machine)
            if arm == "random_rank_matched":
                eraser = random_eraser(rows.shape[1], rank, SEED)
            return eraser

        pooled = np.empty_like(plane)
        for mask in folds_over(patient):
            if mask.all() or not mask.any():
                continue
            eraser = erase(rows[~mask], machine[~mask])
            model = fit_probe(eraser(rows[~mask]), plane[~mask])
            pooled[mask] = model.predict(eraser(rows[mask]))

        unseen = np.empty_like(plane)
        covered = np.zeros(len(plane), dtype=bool)
        for index in range(len(names)):
            mask = machine == index
            if not mask.any() or mask.all():
                continue
            eraser = erase(rows[~mask], machine[~mask])
            model = fit_probe(eraser(rows[~mask]), plane[~mask])
            unseen[mask] = model.predict(eraser(rows[mask]))
            covered |= mask
        out[arm] = {
            "plane_pooled_balanced": float(ProbeSuite.balanced_accuracy(plane, pooled)),
            "plane_unseen_scanner_balanced": float(
                ProbeSuite.balanced_accuracy(plane[covered], unseen[covered])
            ),
        }
    return out


def main() -> None:
    args = parse()
    stored, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(stored, False)
    plane = stored["plane"][keep].astype(int)
    machine = stored["machine"][keep].astype(int)
    patient = np.asarray(stored["patient"])[keep].astype(str)
    names = [str(name) for name in stored["mach_names"]]

    encoders = FrameSource.available(args.cache, args.encoders)
    print("%d encoders | %d frames | width %d" % (len(encoders), keep.sum(), args.width))

    per_model: dict[str, dict] = {}
    for name in encoders:
        started = time.time()
        rows = stitching.whitened(np.load(args.cache / ("E_%s.npy" % name))[keep], args.width)
        per_model[name] = {
            "scanner_after_leace": scanner_after_leace(rows, machine, patient),
            "transfer": transfer(rows, plane, machine, patient, names),
        }
        scanner = per_model[name]["scanner_after_leace"]
        print(
            "  %-14s scanner after LEACE %.4f against majority %.4f  (%.0f s)"
            % (
                name,
                scanner["held_out_top_one"],
                scanner["training_majority"],
                time.time() - started,
            ),
            flush=True,
        )
        del rows

    def mean(arm: str, field: str) -> float:
        return float(np.mean([b["transfer"][arm][field] for b in per_model.values()]))

    transfer_summary = {
        arm: {
            field: mean(arm, field)
            for field in ("plane_pooled_balanced", "plane_unseen_scanner_balanced")
        }
        for arm in ARMS
    }
    for arm in ("leace", "random_rank_matched"):
        transfer_summary[arm]["unseen_minus_none"] = (
            transfer_summary[arm]["plane_unseen_scanner_balanced"]
            - transfer_summary["none"]["plane_unseen_scanner_balanced"]
        )
    unseen = {
        arm: np.array(
            [b["transfer"][arm]["plane_unseen_scanner_balanced"] for b in per_model.values()]
        )
        for arm in ARMS
    }
    transfer_summary["leace"]["unseen_minus_none_ci95"] = paired_interval(
        unseen["leace"], unseen["none"]
    )
    summary = {
        "models_at_or_below_the_majority": int(
            sum(
                b["scanner_after_leace"]["held_out_top_one"]
                < b["scanner_after_leace"]["training_majority"]
                for b in per_model.values()
            )
        ),
        "models_where_leace_raises_unseen": int(
            sum(
                b["transfer"]["leace"]["plane_unseen_scanner_balanced"]
                > b["transfer"]["none"]["plane_unseen_scanner_balanced"]
                for b in per_model.values()
            )
        ),
        "transfer": transfer_summary,
        "n_encoders": len(per_model),
    }

    result = {
        "design": __doc__,
        "cache": str(args.cache),
        "labels": provenance,
        "n_frames": int(keep.sum()),
        "width": args.width,
        "probe": "logreg(C=%s, max_iter=%d), patient-grouped %d folds" % (PENALTY, MAX_ITER, FOLDS),
        "encoders": encoders,
        "summary": summary,
        "per_model": per_model,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print("\nwrote %s" % args.out, flush=True)
    for arm, block in transfer_summary.items():
        print(
            "  %-20s pooled %.4f  unseen %.4f"
            % (arm, block["plane_pooled_balanced"], block["plane_unseen_scanner_balanced"])
        )
    print(
        "  LEACE change in unseen accuracy %.4f [%.4f, %.4f]"
        % (
            transfer_summary["leace"]["unseen_minus_none"],
            *transfer_summary["leace"]["unseen_minus_none_ci95"],
        )
    )
    print(
        "  scanner at or below the majority in %d of %d"
        % (summary["models_at_or_below_the_majority"], summary["n_encoders"])
    )


if __name__ == "__main__":
    main()
