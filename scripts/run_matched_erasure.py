#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Item 11: erasure at matched difficulty, per encoder.

Run::

    PYTHONPATH=src:scripts python scripts/run_matched_erasure.py \\
        --means-dir out/task2_final/results/radial_means --model DINOv2-B_final \\
        --commit <hash> --out <folder>/<model>.json

The matched-difficulty test asks which target training improves more where both start equally
hard. This asks what is left once the linear form of the answer is removed: erase the pair's own
label, then see what a nonlinear probe can still recover. A target whose signal survives linear
erasure is encoded differently from one whose does not, and that difference is not visible in any
accuracy.

**The eraser is fitted inside each training fold, on training patients only.** This is Tiago's
specification and it is NOT what ``ProbeSuite.erasure`` does: that method fits LEACE on every row
and argues, in its own docstring, that doing so keeps the erasure one operator with one rank
rather than a different operator per fold. Both readings are defensible and they answer different
questions. Fitting in-fold makes the erased test fold genuinely unseen, so the surviving MLP
accuracy is a generalisation number rather than a statement about a space the eraser already saw;
the cost is that the rank becomes a per-fold quantity, which is why it is reported per fold here
rather than as a single number. The published ISBI erasure numbers are unaffected -- this is a new
measurement, not a revision of that one.

**The rank-matched random control is kept even though item 11 does not ask for it.** Removing any
rank-r subspace of a 150-dimensional space costs accuracy, and without the control a fall after
LEACE says nothing: only the excess over the random arm belongs to the concept. The module's own
docstring makes the same point, and reporting the LEACE arm alone would invite exactly the reading
it warns against.

**Order of operations, per fold.** Fit the scaler and the PCA on the training rows; transform both
sides; fit LEACE on the reduced TRAINING rows; apply the eraser to both sides; fit the probe on the
erased training rows; predict the erased held-out rows. The erasure therefore lives in the same
150-whitened space every other matched-difficulty number lives in.

**The MLP cannot be class-weighted.** ``ProbeSuite.fit`` refuses ``class_weight`` for the MLP
because ``MLPClassifier`` has none and reweighting it would need sample weights, making it a
different arm from the ISBI MLP check. The linear arms are weighted; the MLP arms are not, and
balanced accuracy corrects the metric after the fit either way. On an uneven pair this leaves the
MLP arm exposed to exactly the prior lean the three-class check found, which is why the per-class
recall is recorded for every MLP arm here rather than only the accuracy.

Architecture, stated as item 11a requires: one hidden layer of 256 units, alpha 1e-4, max_iter
2000, early stopping on an inner validation split of 0.2, seed 0 -- the ISBI MLP check exactly,
including its known flaw that the inner split is drawn at random so frames of one patient sit on
both sides of it. The score is still measured on a held-out patient fold.

**Cross-erasure (11b)** erases the OTHER target's full three-class label and then measures the
pair's binary task. Three classes rather than the pair's two because the concept being removed is
the whole of scanner identity, not the part of it that distinguishes two machines; frames are
restricted to those carrying both labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_matched_difficulty import (INSIDE_HEAD, MIN_FRAMES, MIN_PER_CLASS, OUTSIDE_CONE,
                                    SCANNER_PAIRS, SIZE, SUBPLANE_PAIRS, WHOLE_FRAME,
                                    inside_head_counts, inside_head_features,
                                    patient_block_subset, scope_features)

BINARY_CLASSES = 2


def per_class_recall(truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Recall per class, because an unweighted MLP on an uneven pair can lean on the prior."""
    out = {}
    for value in np.unique(truth):
        mine = truth == value
        out[str(int(value))] = round(float((predicted[mine] == value).mean()), 4)
    return out


def erased_out_of_fold(features: np.ndarray, labels: np.ndarray, patient: np.ndarray,
                       concept: np.ndarray | None, suite, components: int | None,
                       seed: int, arm: str, estimator: str) -> dict:
    """Out-of-fold predictions under one erasure arm, with the reduction refitted per fold.

    ``arm`` is ``none``, ``leace`` or ``random``. ``concept`` is the label LEACE removes, which is
    the pair's own label for self-erasure and the other target's three-class label for cross
    erasure. The random arm removes the same rank LEACE removed in that fold, so the two are
    comparable fold by fold rather than only on average.
    """
    from representation_analysis.experiments.maps.radial_decoding import fit_reduction

    labels = np.asarray(labels)
    folds = suite.folds(patient)
    if not folds or len(np.unique(labels)) < 2:
        return {"measured": False, "why": "folds undefined or label collapsed"}
    predicted = np.empty_like(labels)
    covered = np.zeros(len(labels), dtype=bool)
    ranks, widths = [], []
    for position, mask in enumerate(folds):
        if len(np.unique(labels[~mask])) < 2:
            return {"measured": False, "why": "a training fold holds one class"}
        transform, record = fit_reduction(features[~mask], components)
        widths.append(record["components"])
        train = transform(features[~mask])
        test = transform(features[mask])
        if arm != "none":
            if concept is None or len(np.unique(concept[~mask])) < 2:
                return {"measured": False, "why": "the concept collapses in a training fold"}
            # Fitted on TRAINING rows only, so the held-out fold is unseen by the eraser.
            eraser, rank = suite.leace(np.asarray(train, dtype=np.float64), concept[~mask])
            if arm == "random":
                eraser = suite.random_erasure(train.shape[1], rank, seed + position)
            ranks.append(int(rank))
            train, test = eraser(train), eraser(test)
        # The MLP refuses class_weight; the linear arm takes it. Both are scored out of fold.
        fitted = suite.fit(train, labels[~mask], estimator,
                           None if estimator == "mlp" else "balanced")
        predicted[mask] = fitted.predict(test)
        covered[mask] = True
    accuracy = float(suite.balanced_accuracy(labels[covered], predicted[covered]))
    return {"measured": True, "estimator": estimator, "arm": arm,
            "balanced_accuracy": accuracy,
            "corrected": float(2.0 * accuracy - 1.0),
            "class_weight": None if estimator == "mlp" else "balanced",
            "rank_per_fold": ranks, "components_per_fold": widths,
            "per_class_recall": per_class_recall(labels[covered], predicted[covered]),
            "predicted": [int(v) for v in predicted[covered].tolist()],
            "truth": [int(v) for v in labels[covered].tolist()],
            "patient": [int(v) for v in patient[covered].tolist()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--means-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--components", default="150")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.measures import ProbeSuite

    config = Config()
    config.apply_threads()
    suite = ProbeSuite(config)
    components = None if args.components == "none" else int(args.components)
    seed = config.probes.seed

    with np.load(Path(args.means_dir) / ("%s.npz" % args.model), allow_pickle=True) as stored:
        means, counts = stored["means"], stored["counts"]
        labels = [str(v) for v in stored["labels"].tolist()]
        scanner = np.array([str(v) for v in stored["scanner"].tolist()])
        subplane = np.array([str(v) for v in stored["subplane"].tolist()])
        patient, rows = stored["patient"], stored["row"]

    record = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "model": args.model, "components_requested": components, "size_budget": int(args.size),
        "mlp": {"hidden": config.probes.mlp_hidden, "alpha": config.probes.mlp_alpha,
                "max_iter": config.probes.max_iter,
                "validation_fraction": config.probes.mlp_validation, "seed": seed,
                "class_weight": None,
                "note": ("the ISBI MLP check exactly, including its inner validation split being "
                         "drawn at random rather than by patient")},
        "eraser": ("LEACE fitted inside each training fold on training patients only, in the "
                   "150-whitened space, with a rank-matched random control per fold"),
        "chance": 0.5, "correction": "(2a - 1)", "pairs": {}}

    for target, pairs, truth, other in (("scanner", SCANNER_PAIRS, scanner, subplane),
                                        ("subplane", SUBPLANE_PAIRS, subplane, scanner)):
        for first, second in pairs:
            name = "%s: %s vs %s" % (target, first, second)
            selected = (truth == first) | (truth == second)
            # Cross-erasure needs both labels present; the same restriction is applied to every
            # arm of this pair so the arms are comparable rather than each on its own frame set.
            selected &= (other != "") & (other != "nan")
            if selected.sum() < MIN_FRAMES:
                record["pairs"][name] = {"measured": False, "why": "too few frames"}
                continue
            binary = (truth[selected] == second).astype(np.int64)
            own_patient = patient[selected]
            keep = patient_block_subset(own_patient, binary, args.size, seed)
            other_three = other[selected]
            other_codes = np.unique(other_three)
            other_index = np.searchsorted(other_codes, other_three)

            entry = {"target": target, "classes": [first, second],
                     "n_frames_matched": int(keep.sum()),
                     "n_patients_matched": int(np.unique(own_patient[keep]).size),
                     "kept_rows": [int(v) for v in rows[selected][keep].tolist()],
                     "cross_concept_classes": [str(v) for v in other_codes.tolist()],
                     "per_scope": {}}

            for scope in (WHOLE_FRAME, INSIDE_HEAD):
                if scope == WHOLE_FRAME:
                    features_all = scope_features(means[selected], counts[selected], labels, scope)
                    cells = (counts[selected].sum(axis=1)
                             - counts[selected][:, labels.index(OUTSIDE_CONE)])
                else:
                    features_all = inside_head_features(means[selected], counts[selected], labels)
                    cells = inside_head_counts(counts[selected], labels)
                usable = keep & np.isfinite(features_all).all(axis=1) & (cells > 0)
                smallest = (min((binary[usable] == v).sum() for v in (0, 1))
                            if usable.any() else 0)
                counted = {"n_frames": int(usable.sum()),
                           "n_patients": int(np.unique(own_patient[usable]).size),
                           "measured_cells": int(cells[usable].sum())}
                if usable.sum() < MIN_FRAMES or smallest < MIN_PER_CLASS:
                    entry["per_scope"][scope] = dict(counted, measured=False,
                                                     why="too few usable frames or one class")
                    continue

                block = dict(counted, measured=True, arms={})
                for estimator in ("linear", "mlp"):
                    for arm, concept in (("none", None),
                                         ("leace", binary),
                                         ("random", binary),
                                         ("cross_leace", other_index),
                                         ("cross_random", other_index)):
                        got = erased_out_of_fold(
                            features_all[usable], binary[usable], own_patient[usable],
                            None if concept is None else concept[usable], suite, components,
                            seed, "none" if arm == "none" else
                            ("random" if arm.endswith("random") else "leace"), estimator)
                        block["arms"]["%s|%s" % (estimator, arm)] = got
                entry["per_scope"][scope] = block
                shown = block["arms"].get("mlp|leace", {})
                base = block["arms"].get("linear|none", {})
                print("  %-46s %-12s linear none a=%s  mlp after leace a=%s"
                      % (name, scope,
                         "%.3f" % base["balanced_accuracy"] if base.get("measured") else "-",
                         "%.3f" % shown["balanced_accuracy"] if shown.get("measured") else "-"),
                      flush=True)
            record["pairs"][name] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    print("wrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
