#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Matched difficulty, per encoder: binary scanner and sub-plane pairs at chance 0.5.

Run::

    PYTHONPATH=src:scripts python scripts/run_matched_difficulty.py \\
        --means-dir out/task2_final/results/radial_means --model DINOv2-B_final \\
        --components 150 --commit <hash> --out <folder>/<model>.json

**Why binary pairs at all.** The raw scanner-against-sub-plane gap cannot be used as evidence: the
scanner is easier than the sub-plane on 97.2% of frames, so a larger scanner gain may be headroom
rather than preference. Three classes also give the two targets different class structure. Binary
pairs put both targets at chance 0.5 with two classes each, which is the precondition for matching
them on difficulty at all.

**Equal size, by patient block.** Every pair is subsampled to the same frame budget, adding WHOLE
patients in a seeded order until the next patient would exceed it. Whole patients because the folds
are patient-grouped and splitting a patient between kept and dropped would leak; the achieved size
is therefore at or just under the budget rather than exactly it, and both the achieved size and the
patient count are recorded per pair. The full-size result is computed too and lives in
``full_size``, as the secondary table.

**Probe.** The main setting: 150 whitened components, scaler and PCA fitted inside each training
fold with ``svd_solver="full"``, C = 0.1, ``class_weight="balanced"``, patient-grouped 5-fold,
jackknife by rescoring stored out-of-fold predictions on retained rows without refitting. Full
width is reached with ``--components none`` and is the labelled ablation.

``class_weight="balanced"`` is not cosmetic here even though balanced accuracy already corrects the
metric: an unweighted probe on an uneven pair leans on the majority class, and the per-class recall
check on the three-class run showed that lean was large for the untrained arms. The weighting acts
on the fit, the metric correction acts after it, and only the first keeps the probe from solving a
different problem.

**Scopes.** The whole frame, the head (r < 1) and every ring. "Whole frame" is the count-weighted mean over every
radius category EXCEPT ``outside_cone`` -- which is exactly the mean over the frame's imaged sample
points, since the counts are the points per bin. ``outside_cone`` is excluded because a point
outside the imaging sector carries no tissue: it is a property of the display, and it is also the
one category where an untrained scanner probe sits near ceiling, so including it would let frame
geometry stand in for the frame. ``inside_head`` pools the four rings with r < 1 the same way, and
is a probe on pooled head features rather than an average of the four ring probes: those answer
different questions and only the first belongs on a panel labelled r < 1.

**No frame-level selection anywhere.** Pairs are defined by class, never by picking hard or easy
frames out of the same predictions that are then evaluated.

Per encoder, so it runs as one array task per arm. The matching across encoders, the ceiling guard
and the figure are downstream and read these files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SCANNER_PAIRS = (("Aloka", "Voluson E6"), ("Aloka", "Voluson S10"), ("Voluson E6", "Voluson S10"))
SUBPLANE_PAIRS = (("trans-thalamic", "trans-cerebellum"), ("trans-thalamic", "trans-ventricular"),
                  ("trans-cerebellum", "trans-ventricular"))
BINARY_CLASSES = 2
SIZE = 472
"""Frames per pair, Tiago's ruling of 28 October. The smallest pair's usable size sets it."""

MIN_FRAMES = 25
MIN_PER_CLASS = 10
"""Below this a binary probe is not reported. A pair that collapses to one class in the subsample
is `measured: False` with a reason rather than a number nobody can interpret."""

OUTSIDE_CONE = "outside_cone"
WHOLE_FRAME = "whole_frame"
INSIDE_HEAD = "inside_head"
"""The count-weighted mean over the rings with r < 1, which is item 6's second panel.

A genuine probe on pooled inside-head features, not the average of the four ring probes. Averaging
ring accuracies answers "how well does a probe fitted on one ring do, typically", which is a
different question from "how well does a probe fitted on the head do" and is not what a panel
labelled r < 1 should show."""


def patient_block_subset(patient: np.ndarray, labels: np.ndarray, size: int,
                         seed: int) -> np.ndarray:
    """Whole patients, in a seeded order, until the next would exceed ``size``.

    Returns a boolean mask over the rows handed in. Deterministic for a given seed and a given
    set of rows, which is what makes the kept set reportable.

    Whole patients rather than a frame-level sample because the folds are patient-grouped: a
    patient split between kept and dropped would put the same person on both sides of a fold
    boundary. The cost is that the achieved size is at or just under the budget, never exactly it,
    and that is recorded rather than padded.
    """
    order = np.random.default_rng(seed).permutation(np.unique(patient))
    keep = np.zeros(len(patient), dtype=bool)
    taken = 0
    for person in order:
        mine = patient == person
        if taken + int(mine.sum()) > size:
            continue
        keep |= mine
        taken += int(mine.sum())
        if taken == size:
            break
    if len(np.unique(labels[keep])) < BINARY_CLASSES:
        # A seeded order that happens to take only one class is a failure of the draw, not a
        # finding. Fall back to the full set rather than reporting a degenerate probe.
        return np.ones(len(patient), dtype=bool)
    return keep


def inside_head_features(means: np.ndarray, counts: np.ndarray, labels: list) -> np.ndarray:
    """Same pooling as the whole frame, restricted to the four rings inside the skull."""
    keep = [index for index, name in enumerate(labels)
            if name.startswith("[") and float(name[1:5]) < 1.0]
    return _pool(means, counts, keep)


def inside_head_counts(counts: np.ndarray, labels: list) -> np.ndarray:
    keep = [index for index, name in enumerate(labels)
            if name.startswith("[") and float(name[1:5]) < 1.0]
    return counts[:, keep].sum(axis=1)


def _pool(means: np.ndarray, counts: np.ndarray, keep: list) -> np.ndarray:
    """Count-weighted mean over the chosen categories, treating an empty one as absent.

    An empty category carries `nan`, not 0, and `nan * 0` is `nan`, so weighting the stored means
    directly poisons the sum for any frame with one empty outer ring -- which is most frames. The
    first smoke test lost 376 of 472 frames to exactly this and read chance.
    """
    weights = counts[:, keep].astype(np.float64)
    total = weights.sum(axis=1, keepdims=True)
    taken = np.where(weights[:, :, None] > 0,
                     np.nan_to_num(means[:, keep].astype(np.float64)), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (taken * weights[:, :, None]).sum(axis=1)
                        / np.maximum(total, 1.0), np.nan)


def scope_features(means: np.ndarray, counts: np.ndarray, labels: list, scope: str) -> np.ndarray:
    """Features for one scope: a single ring, or the count-weighted mean over the imaged frame."""
    if scope == INSIDE_HEAD:
        return inside_head_features(means, counts, labels)
    if scope != WHOLE_FRAME:
        return means[:, labels.index(scope)].astype(np.float64)
    return _pool(means, counts, [i for i, name in enumerate(labels) if name != OUTSIDE_CONE])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--means-dir", required=True,
                    help="radial_means written by run_radial_decoding.py; the per-frame per-bin "
                         "means are the features, so no dense map is reopened here")
    ap.add_argument("--model", required=True)
    ap.add_argument("--components", default="150",
                    help="'150' for the main setting, 'none' for the full-width ablation")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--class-weight", default="balanced", choices=("balanced", "none"))
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial_decoding
    from representation_analysis.probes import ProbeSuite
    from representation_analysis.resampling import Resampler

    config = Config()
    config.apply_threads()
    suite = ProbeSuite(config)
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    components = None if args.components == "none" else int(args.components)
    class_weight = None if args.class_weight == "none" else args.class_weight

    with np.load(Path(args.means_dir) / ("%s.npz" % args.model), allow_pickle=True) as stored:
        means = stored["means"]
        counts = stored["counts"]
        labels = [str(v) for v in stored["labels"].tolist()]
        scanner = np.array([str(v) for v in stored["scanner"].tolist()])
        subplane = np.array([str(v) for v in stored["subplane"].tolist()])
        patient = stored["patient"]
        rows = stored["row"]

    scopes = [WHOLE_FRAME, INSIDE_HEAD] + labels
    record = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "model": args.model, "components_requested": components,
        "class_weight": class_weight, "size_budget": int(args.size),
        "probe": ("150 whitened components unless stated, scaler and PCA fitted in-fold with "
                  "svd_solver='full', C = %s, patient-grouped %d-fold, jackknife without refit"
                  % (config.probes.logistic_c, config.probes.folds)),
        "chance": 0.5, "correction": "(2a - 1), so chance maps to 0",
        "scopes": scopes, "pairs": {}}

    for target, pairs, truth in (("scanner", SCANNER_PAIRS, scanner),
                                 ("subplane", SUBPLANE_PAIRS, subplane)):
        for first, second in pairs:
            name = "%s: %s vs %s" % (target, first, second)
            selected = (truth == first) | (truth == second)
            if selected.sum() < MIN_FRAMES:
                record["pairs"][name] = {"measured": False,
                                         "why": "fewer than %d frames carry either class"
                                                % MIN_FRAMES}
                continue
            binary = (truth[selected] == second).astype(np.int64)
            own_patient = patient[selected]
            keep = patient_block_subset(own_patient, binary, args.size, config.probes.seed)

            entry = {"target": target, "classes": [first, second],
                     "n_frames_full": int(selected.sum()),
                     "n_patients_full": int(np.unique(own_patient).size),
                     "n_frames_matched": int(keep.sum()),
                     "n_patients_matched": int(np.unique(own_patient[keep]).size),
                     "kept_rows": [int(v) for v in rows[selected][keep].tolist()],
                     "class_counts_matched": {
                         first: int((binary[keep] == 0).sum()),
                         second: int((binary[keep] == 1).sum())},
                     "per_scope": {}, "full_size": {}}

            for scope in scopes:
                features_all = scope_features(means[selected], counts[selected], labels, scope)
                if scope == WHOLE_FRAME:
                    measured_cells = (counts[selected].sum(axis=1)
                                      - counts[selected][:, labels.index(OUTSIDE_CONE)])
                elif scope == INSIDE_HEAD:
                    measured_cells = inside_head_counts(counts[selected], labels)
                else:
                    measured_cells = counts[selected][:, labels.index(scope)]
                for which, mask in (("per_scope", keep),
                                    ("full_size", np.ones(len(binary), dtype=bool))):
                    usable = mask & np.isfinite(features_all).all(axis=1) & (measured_cells > 0)
                    counted = {"n_frames": int(usable.sum()),
                               "n_patients": int(np.unique(own_patient[usable]).size),
                               "measured_cells": int(measured_cells[usable].sum()),
                               "frames_with_a_cell": int((measured_cells[usable] > 0).sum())}
                    smallest = min((binary[usable] == value).sum() for value in (0, 1)) \
                        if usable.any() else 0
                    if usable.sum() < MIN_FRAMES or smallest < MIN_PER_CLASS:
                        entry[which][scope] = dict(
                            counted, measured=False,
                            why="fewer than %d usable frames or %d in a class"
                                % (MIN_FRAMES, MIN_PER_CLASS))
                        continue
                    interval = radial_decoding.probe_with_interval(
                        features_all[usable], binary[usable], own_patient[usable],
                        BINARY_CLASSES, suite, resampler, components, class_weight)
                    frames = interval.pop("frames", {})
                    corrected = interval["point"]
                    entry[which][scope] = dict(
                        counted, measured=True,
                        corrected=corrected,
                        balanced_accuracy=(None if not np.isfinite(corrected)
                                           else float((corrected + 1.0) / 2.0)),
                        interval=interval,
                        predicted=(None if frames.get("predicted") is None
                                   else [int(v) for v in frames["predicted"].tolist()]),
                        truth=[int(v) for v in binary[usable].tolist()],
                        patient=[int(v) for v in own_patient[usable].tolist()])
            record["pairs"][name] = entry
            best = entry["per_scope"].get(WHOLE_FRAME, {})
            print("  %-46s n=%4d pat=%3d  whole-frame a=%s"
                  % (name, entry["n_frames_matched"], entry["n_patients_matched"],
                     "%.3f" % best["balanced_accuracy"]
                     if best.get("measured") and best.get("balanced_accuracy") else "-"),
                  flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    print("wrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
