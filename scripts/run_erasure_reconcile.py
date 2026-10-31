#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Why does LEACE leave the MLP at 0.93 in ISBI and at chance here? One factor at a time.

Run::

    PYTHONPATH=src:scripts python scripts/run_erasure_reconcile.py \\
        --model DINOv2-B --rung a --commit <hash> --out <folder>/a_DINOv2-B.json

Two measurements disagree. The ISBI erasure reports the MLP still near **0.93** after LEACE; the
matched-difficulty erasure reports it at **chance** after rank-1 LEACE on binary pairs at 472
frames. Both cannot describe the same thing, and five settings differ between them at once, so
neither is reportable until the ladder below says which difference carries the disagreement.

The rungs, each changing exactly ONE thing from the one above:

======  ======================================================================================
rung    setting
======  ======================================================================================
``a``   the ISBI setting exactly: 3-class label, full set, whole-image embedding, LEACE fitted
        on ALL rows, the ISBI MLP. Expected to reproduce about 0.93. If it does not, the
        disagreement is not about any of the choices below and the ladder stops here.
``b``   the same, with LEACE fitted INSIDE each training fold on training patients only.
``c``   binary pairs instead of the 3-class label, at full size.
``d``   binary pairs subsampled to 472 frames by patient block.
``e``   ring means inside the head instead of the whole-image embedding.
======  ======================================================================================

Rung ``e`` is the matched-difficulty setting, so if the ladder is sound the value at ``e`` should
match what that run reported and the rung where the number moves is the explanation.

**Every row reports the MLP BEFORE erasure next to the linear probe**, and a row whose MLP sits
below its linear probe on the same untouched features is flagged ``underpowered``. That is the
suspicion driving this: an instrument that reads 0.81 where a linear probe reads 1.000 has already
failed to find a signal that is demonstrably there, so its reading after erasure cannot be
evidence of absence. The flag is computed, not asserted.

**The rank-matched random control is in every row.** Removing any rank-r subspace costs accuracy;
only the excess over that cost belongs to the concept.

Rungs ``a`` and ``b`` at rank 1 on the full set are also the first step of the scanner-locus
erasure curve, which is why the per-fold machinery here is written to take a rank rather than
assuming one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RUNGS = ("a", "b", "c", "d", "e")
UNDERPOWERED_MARGIN = 0.02
"""How far below the linear probe the MLP must sit before the row is called underpowered.

By margin rather than by sign. A 0.003 difference is noise and flagging it buries the rows that
matter, which are the 472-frame ones where the MLP is 0.14 or more below a linear probe on the
same untouched features."""
SIZE = 472
INSIDE_HEAD_RINGS = 4
SCANNER_PAIR = ("Voluson E6", "Voluson S10")
"""The scanner pair that is not pinned at the trained ceiling, so it can move under erasure."""

GLOBAL_ANATOMY_PAIR = ("Fetal brain", "Fetal abdomen")
RING_ANATOMY_PAIR = ("trans-thalamic", "trans-cerebellum")
"""The anatomy label is NOT the same thing on the two feature sets, and conflating them would
make the ladder meaningless.

The release cache carries the six-class acquisition plane -- Fetal brain, abdomen, femur, thorax,
Maternal cervix, Other -- over all 12,058 frames. The Task 2 ring means carry the three-class
sub-plane -- trans-thalamic, trans-cerebellum, trans-ventricular -- over the 2,563 brain frames
that have a head mask. Rungs a to d therefore erase and probe the PLANE, and rung e the SUB-PLANE.
That is a real discontinuity in the ladder and it is recorded per rung rather than hidden: a jump
between d and e may be the feature set, the label, or both, and only the scanner column is the
same quantity the whole way down.

The two largest plane classes are chosen for the binary rung, mirroring `TT vs TC` being the
largest two sub-planes, so neither binary task is starved of frames."""


def balanced(truth: np.ndarray, predicted: np.ndarray) -> float:
    per_class = []
    for value in np.unique(truth):
        mine = truth == value
        per_class.append(float((predicted[mine] == value).mean()))
    return float(np.mean(per_class))


def erase_and_probe(features: np.ndarray, labels: np.ndarray, patient: np.ndarray,
                    suite, arm: str, estimator: str, seed: int, rank_wanted: int = 1,
                    in_fold: bool = True, components: int | None = None) -> dict:
    """Out-of-fold accuracy under one erasure arm.

    ``arm`` is ``none``, ``leace`` or ``random``. ``in_fold`` chooses where LEACE is fitted: on
    the training rows of each fold (the matched-difficulty setting) or on every row once (the
    ISBI setting). Fitting on every row is a weaker claim about generalisation and a stronger one
    about the operator being a single object, which is the trade the ISBI docstring argues for;
    this takes it as a parameter rather than a position.

    ``rank_wanted`` repeats LEACE that many times, re-fitting on the already-erased features, so
    the same routine serves the scanner-locus rank curve.
    """
    from representation_analysis.experiments.maps.radial_decoding import fit_reduction

    labels = np.asarray(labels)
    folds = suite.folds(patient)
    if not folds or len(np.unique(labels)) < 2:
        return {"measured": False, "why": "folds undefined or label collapsed"}

    global_eraser = None
    global_rank = None
    if arm != "none" and not in_fold:
        # The ISBI setting: one operator, one rank, fitted on everything.
        base, _ = fit_reduction(features, components)
        whole = np.asarray(base(features), dtype=np.float64)
        global_eraser, global_rank = _stacked_leace(suite, whole, labels, rank_wanted)

    predicted = np.empty_like(labels)
    covered = np.zeros(len(labels), dtype=bool)
    ranks = []
    for position, mask in enumerate(folds):
        if len(np.unique(labels[~mask])) < 2:
            return {"measured": False, "why": "a training fold holds one class"}
        transform, _ = fit_reduction(features[~mask], components)
        train = np.asarray(transform(features[~mask]), dtype=np.float64)
        test = np.asarray(transform(features[mask]), dtype=np.float64)
        if arm != "none":
            if in_fold:
                eraser, rank = _stacked_leace(suite, train, labels[~mask], rank_wanted)
            else:
                eraser, rank = global_eraser, global_rank
            if arm == "random":
                eraser = suite.random_erasure(train.shape[1], rank, seed + position)
            ranks.append(int(rank))
            train, test = eraser(train), eraser(test)
        fitted = suite.fit(train, labels[~mask], estimator,
                           None if estimator == "mlp" else "balanced")
        predicted[mask] = fitted.predict(test)
        covered[mask] = True

    accuracy = balanced(labels[covered], predicted[covered])
    return {"measured": True, "arm": arm, "estimator": estimator,
            "balanced_accuracy": round(accuracy, 4),
            "class_weight": None if estimator == "mlp" else "balanced",
            "rank_per_fold": ranks, "rank_requested": int(rank_wanted),
            "leace_fitted": ("in each training fold" if in_fold else "once on every row"),
            "n_frames": int(covered.sum()),
            "per_class_recall": {str(v): round(float((predicted[covered][labels[covered] == v]
                                                      == v).mean()), 4)
                                 for v in np.unique(labels[covered])}}


def _stacked_leace(suite, rows: np.ndarray, concept: np.ndarray, times: int):
    """LEACE applied ``times`` over, each fit on the output of the last. Returns (map, rank)."""
    maps = []
    total = 0
    working = rows
    for _ in range(max(1, int(times))):
        eraser, rank = suite.leace(working, concept)
        if rank <= 0:
            break
        maps.append(eraser)
        total += int(rank)
        working = eraser(working)

    def apply(matrix):
        for step in maps:
            matrix = step(matrix)
        return matrix

    return apply, max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="cache stem, e.g. DINOv2-B or ResNet50")
    ap.add_argument("--rung", required=True, choices=RUNGS)
    ap.add_argument("--means-dir", default="",
                    help="radial_means, needed only by rung e")
    ap.add_argument("--means-stem", default="",
                    help="the radial_means stem for this model, needed only by rung e")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.measures import ProbeSuite
    from representation_analysis.measures import ReleaseSpace

    config = Config()
    config.apply_threads()
    suite = ProbeSuite(config)
    seed = config.probes.seed

    record = {"commit": args.commit, "rung": args.rung, "model": args.model,
              "rank_requested": int(args.rank), "rows": [],
              "ladder": {r: RUNGS.index(r) for r in RUNGS},
              "design": __doc__}

    if args.rung == "e":
        if not (args.means_dir and args.means_stem):
            raise SystemExit("rung e needs --means-dir and --means-stem")
        with np.load(Path(args.means_dir) / ("%s.npz" % args.means_stem),
                     allow_pickle=True) as stored:
            means, counts = stored["means"], stored["counts"]
            labels_list = [str(v) for v in stored["labels"].tolist()]
            scanner = np.array([str(v) for v in stored["scanner"].tolist()])
            subplane = np.array([str(v) for v in stored["subplane"].tolist()])
            patient = np.asarray(stored["patient"])
        keep = [i for i, n in enumerate(labels_list)
                if n.startswith("[") and float(n[1:5]) < 1.0]
        weights = counts[:, keep].astype(np.float64)
        total = weights.sum(axis=1, keepdims=True)
        taken = np.where(weights[:, :, None] > 0,
                         np.nan_to_num(means[:, keep].astype(np.float64)), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            features = np.where(total > 0, (taken * weights[:, :, None]).sum(axis=1)
                                / np.maximum(total, 1.0), np.nan)
        usable = np.isfinite(features).all(axis=1)
        features, scanner, subplane, patient = (features[usable], scanner[usable],
                                                subplane[usable], patient[usable])
        space_note = "ring means inside the head (r < 1), from the Task 2 dense maps"
    else:
        source = FrameSource(config)
        cohort = source.cohort("FETAL_PLANES",
                               labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
        cache = config.paths.cohort_cache("FETAL_PLANES")
        features = ReleaseSpace(config).load(cache, args.model, keep=cohort.keep).whitened
        scanner = np.array([str(cohort.machine_names[m]) for m in cohort.machine])
        subplane = np.array([str(v) for v in np.asarray(cohort.plane_label).tolist()])
        patient = np.asarray(cohort.patient)
        space_note = "whole-image embedding from the release space (150 whitened components)"

    record["space"] = space_note
    record["n_frames_available"] = int(len(features))

    in_fold = args.rung != "a"
    binary = args.rung in ("c", "d", "e")
    subsample = args.rung in ("d", "e")

    anatomy_pair = RING_ANATOMY_PAIR if args.rung == "e" else GLOBAL_ANATOMY_PAIR
    anatomy_name = "subplane" if args.rung == "e" else "plane"
    record["anatomy_label"] = anatomy_name
    record["anatomy_classes_available"] = sorted(set(subplane.tolist()))
    for target, truth in (("scanner", scanner), (anatomy_name, subplane)):
        rows = np.ones(len(truth), dtype=bool)
        if binary:
            first, second = SCANNER_PAIR if target == "scanner" else anatomy_pair
            rows = (truth == first) | (truth == second)
            if rows.sum() < 50:
                record["rows"].append({"target": target, "measured": False,
                                       "why": "binary pair absent from this cache: saw %s"
                                              % sorted(set(truth.tolist()))[:6]})
                continue
            values = (truth[rows] == second).astype(np.int64)
        else:
            codes = sorted(set(truth.tolist()))
            values = np.searchsorted(np.array(codes), truth[rows])
        own_patient = patient[rows]
        block = features[rows]

        if subsample:
            from run_matched_difficulty import patient_block_subset
            keep = patient_block_subset(own_patient, values, SIZE, seed)
            block, values, own_patient = block[keep], values[keep], own_patient[keep]

        entry = {"target": target, "n_frames": int(len(values)),
                 "n_patients": int(np.unique(own_patient).size),
                 "n_classes": int(np.unique(values).size),
                 "classes": (list(SCANNER_PAIR if target == "scanner" else anatomy_pair)
                             if binary else sorted(set(truth.tolist()))),
                 "arms": {}}
        for estimator in ("linear", "mlp"):
            for arm in ("none", "leace", "random"):
                entry["arms"]["%s|%s" % (estimator, arm)] = erase_and_probe(
                    block, values, own_patient, suite, arm, estimator, seed,
                    rank_wanted=args.rank, in_fold=in_fold)

        before_linear = entry["arms"]["linear|none"].get("balanced_accuracy")
        before_mlp = entry["arms"]["mlp|none"].get("balanced_accuracy")
        entry["mlp_before_erasure"] = before_mlp
        entry["linear_before_erasure"] = before_linear
        # Tiago's ruling of 29 October: flag by MARGIN, not by sign. At rung a the ResNet50
        # scanner row read 0.972 against a linear 0.975 and tripped a flag on 0.003, which is
        # noise; the rows that matter are the 472-frame ones where the gap is 0.14 or more.
        entry["underpowered_margin"] = (None if before_mlp is None or before_linear is None
                                        else round(before_linear - before_mlp, 4))
        entry["underpowered"] = bool(entry["underpowered_margin"] is not None
                                     and entry["underpowered_margin"] > UNDERPOWERED_MARGIN)
        entry["underpowered_why"] = (
            ("the MLP reads %.3f where the linear probe reads %.3f on the SAME untouched "
             "features, a margin of %.3f, so it has already failed to find a signal that is "
             "demonstrably there and its value after erasure is not evidence of absence"
             % (before_mlp, before_linear, entry["underpowered_margin"]))
            if entry["underpowered"] else None)
        record["rows"].append(entry)

        got = entry["arms"]
        print("  %-9s %-9s n=%5d  linear %.3f -> leace %.3f (rand %.3f) | "
              "MLP %.3f -> leace %.3f (rand %.3f)  %s"
              % (args.rung, target, entry["n_frames"],
                 got["linear|none"].get("balanced_accuracy", float("nan")),
                 got["linear|leace"].get("balanced_accuracy", float("nan")),
                 got["linear|random"].get("balanced_accuracy", float("nan")),
                 got["mlp|none"].get("balanced_accuracy", float("nan")),
                 got["mlp|leace"].get("balanced_accuracy", float("nan")),
                 got["mlp|random"].get("balanced_accuracy", float("nan")),
                 "UNDERPOWERED" if entry["underpowered"] else ""), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
