#!/usr/bin/env python
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Task 1 probes: scanner and brain sub-plane decodability per encoder, per arm. CPU.

TWO PROBE SETTINGS, and which is which is Tiago's ruling of 28 October, taken so that the K80 and
the HPC quote one number:

    MAIN       ``--pca 150``: StandardScaler then PCA to 150 whitened components, BOTH fitted
               inside each training fold, then multinomial LogisticRegression at C = 0.1,
               max_iter = 2000. This is ``Config.probes.width = 150``, the whitened release space,
               and it is what the HPC used.
    ABLATION   no ``--pca``: the same thing on the FULL embedding width, which is
               ``GroupedProbe(width=None, penalty=0.1)`` in ``scripts/run_decodability.py`` and
               the configuration spelled out in ``Controls._scanner_from_mask``. Confirmed by
               Tiago from ``verify_paper_values.py`` as what the ISBI numbers were computed with.

Both are kept and both are reported. The earlier full-width run is not discarded: it is the
ablation, and it is the one comparable with the published ISBI scanner numbers, so a difference
between the two settings is a result about the probe rather than a correction to either.

``svd_solver="full"`` and float64, not the default ``"auto"``. At 2,050 training rows by up to
2,048 features with 150 components, ``auto`` selects the randomized solver, which is a different
decomposition; the release space (``space.py:112``) uses the full solver, and the work order fixes
it too. The fitted rank and the explained variance are recorded per fold, because the work order
allows fewer than 150 components where an encoder's rank is lower and asks for it to be recorded.

Folds: ``Config.probes.fold_assignment``, the deterministic interleave ``unique[i::5]`` over
sorted patient ids, so whole patients are held out. Not a shuffle, and not sklearn's GroupKFold;
both would give different numbers from the published ones.

Intervals: ``Resampler(groups=20).jackknife`` over delete-a-patient-group replicates, with the
groups packed to equal FRAME count. The replicate recomputes balanced accuracy on the retained
rows of the SAME out-of-fold prediction vector. It does not refit: refitting inside each deletion
is a different estimator (it would also measure the probe's sensitivity to its training set), and
120 encoder-arm-target cells times 20 deletions times 5 folds is not affordable on this box.
This is stated rather than hidden, because the two are easy to confuse.

Rows: ``none`` is stored over block_m_rows_mask_bearing.npy (2,677) and the two windows over
block_m_rows_both_windows.npy (2,563). Labels are taken from the cohort in the same coordinates
the extraction used -- ``cohort.machine``/``cohort.patient`` restricted by ``cohort.keep``, then
indexed by the arm's row file -- so a label can never be read against a different frame order.

Stamp: every report carries ``checks/stamp.py``'s ``stamp(require_clean=True)``, taken as the file
is written. See ``_write``. This is the field that was missing on 28 October, when the reports had
to be placed at a commit by assertion after the fact and the assertion turned out to be
unsupportable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checks"))
from stamp import stamp  # noqa: E402

ARMS = ("none", "head_window", "outside_window")
ROWFILE = {"none": "block_m_rows_mask_bearing.npy",
           "head_window": "block_m_rows_both_windows.npy",
           "outside_window": "block_m_rows_both_windows.npy"}
ENCODERS = ["ResNet50", "Sup-ViT-B", "ConvNeXt-B", "MAE-B", "DINOv2", "DINOv2-B", "CLIP-LAION-B",
            "BiomedCLIP", "RAD-DINO", "SAM", "MedSAM", "UltraSAM", "SD-DIFT", "FetalCLIP",
            "USFM", "MOFO"]


def balanced_accuracy(truth, prediction):
    classes = np.unique(truth)
    recalls = [float((prediction[truth == c] == c).mean()) for c in classes if (truth == c).any()]
    return float(np.mean(recalls)) if recalls else float("nan")


def out_of_fold(probes, features, labels, patient, width=None):
    """Out-of-fold predictions, whole patients held out, scaler and PCA fitted inside each fold.

    Returns ``(prediction, scored, reduction)``. ``reduction`` is per fold: the rank actually
    fitted and the share of variance those components keep, because the work order permits fewer
    than ``width`` components where an encoder's rank is lower and asks for it to be recorded.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    prediction = np.empty(len(labels), dtype=object)
    reduction = []
    for held in probes.fold_assignment(np.unique(patient)):
        test = np.isin(patient, held)
        if test.all() or not test.any():
            continue
        scaler = StandardScaler().fit(features[~test])
        train = scaler.transform(features[~test])
        check = scaler.transform(features[test])
        if width is not None and width < train.shape[1]:
            reducer = PCA(n_components=width, whiten=True, svd_solver="full",
                          random_state=probes.seed).fit(train)
            train, check = reducer.transform(train), reducer.transform(check)
            reduction.append({
                "n_components": int(reducer.n_components_),
                "explained_variance_ratio": float(reducer.explained_variance_ratio_.sum()),
                "input_width": int(features.shape[1]),
                "n_train": int((~test).sum()),
            })
        model = LogisticRegression(C=probes.logistic_c, max_iter=probes.max_iter,
                                   random_state=probes.seed).fit(train, labels[~test])
        prediction[test] = model.predict(check)
    scored = prediction != None  # noqa: E711
    return prediction, scored, reduction


def per_scanner(truth, guess, scanner, resampler, patient, rows, probes):
    """The SAME pooled out-of-fold predictions, scored within each scanner.

    Not a within-scanner refit. One probe is trained across all three scanners and its
    predictions are then split by scanner, which answers "how well does the single probe do on
    this scanner's frames". A within-scanner refit answers a different question -- whether the
    structure exists inside one scanner at all -- and would need 3x the fits at a third of the
    training data each; it is not what this reports, and saying which one this is matters because
    the two are routinely conflated.

    `recall` is included alongside balanced accuracy because for the SCANNER target the
    per-scanner balanced accuracy over a single-class subset degenerates to that class's recall,
    and the work order asks for the scanner probe's recall per scanner.
    """
    out = {}
    for name in sorted(set(np.asarray(scanner).tolist())):
        inside = np.asarray(scanner) == name
        if not inside.any():
            continue
        point = balanced_accuracy(truth[inside], guess[inside])
        hit = float((guess[inside] == truth[inside]).mean())
        sub = rows[inside]
        replicates = []
        for keep in resampler.leave_one_group_out(np.asarray(patient), rows=sub):
            mask = np.isin(sub, keep)
            if mask.sum() >= 2:
                replicates.append(balanced_accuracy(truth[inside][mask], guess[inside][mask]))
        interval = resampler.jackknife(point, replicates)
        classes = int(np.unique(truth[inside]).size)
        out[str(name)] = {
            "n": int(inside.sum()),
            "classes_present": classes,
            "balanced_accuracy": interval.as_dict(),
            "top_one": hit,
            "chance": probes.chance(classes),
            "chance_corrected": probes.corrected(point, classes) if classes > 1 else None,
        }
    return out


def cell(probes, resampler, features, labels, patient, classes, width=None, scanner=None):
    t0 = time.time()
    prediction, scored, reduction = out_of_fold(probes, features, labels, patient, width=width)
    truth = np.asarray(labels)[scored]
    guess = prediction[scored].astype(str)
    point = balanced_accuracy(truth, guess)
    rows = np.flatnonzero(scored)
    replicates = []
    for keep in resampler.leave_one_group_out(np.asarray(patient), rows=rows):
        inside = np.isin(rows, keep)
        replicates.append(balanced_accuracy(truth[inside], guess[inside]))
    interval = resampler.jackknife(point, replicates)
    corrected = probes.corrected(point, classes)
    chance = probes.chance(classes)
    ci = interval.ci95
    out = {"balanced_accuracy": interval.as_dict(),
           "chance": chance,
           "classes": int(classes),
           "chance_corrected": {
               "point": corrected,
               "ci95": None if ci is None else [(v - chance) / (1.0 - chance) for v in ci],
               "standard_error": (None if interval.standard_error is None
                                  else interval.standard_error / (1.0 - chance))},
           "n_scored": int(scored.sum()),
           "n_replicates": interval.n_replicates,
           "seconds": round(time.time() - t0, 1)}
    if scanner is not None:
        out["per_scanner"] = per_scanner(truth, guess, np.asarray(scanner)[scored],
                                         resampler, patient, rows, probes)
    if reduction:
        ranks = sorted({r["n_components"] for r in reduction})
        out["pca"] = {
            "requested": int(width),
            "fitted_rank_per_fold": [r["n_components"] for r in reduction],
            "rank_below_requested": bool(ranks and ranks[0] < int(width)),
            "explained_variance_ratio_per_fold": [
                round(r["explained_variance_ratio"], 6) for r in reduction],
            "input_width": reduction[0]["input_width"],
            "whiten": True,
            "svd_solver": "full",
            "fitted": "inside each training fold, after the scaler",
        }
    return out


def _write(report: dict, path: str) -> None:
    """Write the report, taking its stamp at the moment it is written.

    ``checks/stamp.py`` exists because a check report that cannot say which tree and which host
    produced it leaves "the checks passed at that commit" as a claim in a message rather than a
    field in the artefact. This script went out without one: the 17 Task 1 probe reports of 28
    October had to be stamped afterwards, by assertion, and the assertion was wrong -- the reports
    were written by working-tree versions of this file that were never committed anywhere, so no
    commit hash could have been correct for them.

    Two choices here, both deliberate:

    ``require_clean=True`` because these reports are handed over. A probe number sitting beside a
    commit whose tracked files were modified names code that did not run, and a refusal before the
    fits is cheaper than a retraction after the merge.

    The stamp is re-taken on **every** write rather than once at start-up. This function is called
    after each encoder so a long run leaves a readable partial file, and ``written_at`` should
    describe the file in front of the reader rather than the moment the run began.

    ``stamp`` is assigned last, so the report's original key order is unchanged and a stamped file
    can be diffed against an unstamped one without the ordering itself showing up as a difference.
    """
    report["stamp"] = stamp(require_clean=True)
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default="data")
    ap.add_argument("--encoders", default="")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--targets", default="scanner,subplane")
    ap.add_argument("--subset-rows", default=None,
                    help="restrict each cache to these row ids, matched BY ROW ID against the "
                         "arm's own row file. This is how the trained `none` arm is put on the "
                         "2,563 shared rows: its caches are stored over 2,677 rows, so --rows-file "
                         "alone only changes which labels are read and the shape check then "
                         "rejects the cache. Subsetting the stored cache is also the right "
                         "operation rather than re-extracting: `none` is per-row independent for "
                         "15 of the 16 encoders, and for SD-DIFT, whose rows depend on batch "
                         "position, the stored cache is the artefact of record.")
    ap.add_argument("--rows-file", default=None,
                    help="override the per-arm row file for EVERY arm. Needed for the untrained "
                         "counterpart caches: those were extracted with all three arms on the "
                         "2,563-row shared set, where the trained `none` arm is on the 2,677-row "
                         "mask-bearing set, so the default mapping would read them against the "
                         "wrong row file and skip them on the shape check")
    ap.add_argument("--per-scanner", action="store_true",
                    help="also split the pooled out-of-fold predictions by scanner, with their "
                         "own jackknife intervals. Adds no fits: it rescores the same "
                         "predictions, so it is not a within-scanner refit")
    ap.add_argument("--pca", type=int, default=None,
                    help="components for the whitened PCA fitted inside each fold. --pca 150 is "
                         "the MAIN setting (Tiago, 28 Oct, so the K80 and the HPC quote one "
                         "number); omitting it gives the full-width ABLATION, which is the "
                         "setting the published ISBI scanner numbers were computed with.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.cohorts.brain_subplanes import BrainSubplanes, SUBPLANES
    from representation_analysis.data import FrameSource
    from representation_analysis.resampling import Resampler

    config = Config()
    config.apply_threads()
    probes = config.probes
    resampler = Resampler(groups=probes.jackknife_groups, seed=probes.seed)

    source = FrameSource(config, condition="no-text")
    labels_path = config.paths.data / "fp_emb" / "fp_labels.npz"
    cohort = source.cohort("FETAL_PLANES", labels_path=labels_path)
    keep = np.asarray(cohort.keep)
    machine_all = np.array([cohort.machine_names[m] for m in cohort.machine])
    patient_all = np.asarray(cohort.patient).astype(str)

    brain = BrainSubplanes.from_labels(labels_path.parent, labels_path, labels_path.parent)
    if len(brain.patient) == len(keep):
        subplane_all = brain.subplane[keep]
        aligned = bool((brain.patient[keep] == patient_all).all())
    else:
        subplane_all = brain.subplane
        aligned = bool(len(subplane_all) == len(patient_all)
                       and (brain.patient == patient_all).all())
    if not aligned:
        raise SystemExit(
            "the sub-plane label order does not match the cohort's kept frames (%d sub-plane "
            "rows, %d cohort rows). Refusing to probe: a label read against a different frame "
            "order produces a number that looks fine and is wrong."
            % (len(subplane_all), len(patient_all)))

    masks = os.path.join(a.cache_root, "masks")
    encoders = [e for e in a.encoders.split(",") if e] or ENCODERS
    arms = [x for x in a.arms.split(",") if x]
    targets = [t for t in a.targets.split(",") if t]

    setting = ("MAIN: PCA %d whitened, in-fold" % a.pca if a.pca is not None
               else "ABLATION: no PCA, full width")
    print("probe    StandardScaler in-fold + multinomial LogisticRegression C=%s max_iter=%d, %s"
          % (probes.logistic_c, probes.max_iter, setting), flush=True)
    print("folds    %d, patient interleave unique[i::%d]" % (probes.folds, probes.folds))
    print("interval delete-a-group jackknife over %d equal-frame patient groups"
          % probes.jackknife_groups)
    print()

    report = {"probe": {"role": "main" if a.pca is not None else "ablation",
                        "scaler": "StandardScaler fitted inside each training fold",
                        "model": "LogisticRegression(C=%s, max_iter=%d, multinomial via lbfgs)"
                                 % (probes.logistic_c, probes.max_iter),
                        "pca": ("PCA(%d, whiten=True, svd_solver='full') fitted inside each "
                                "training fold after the scaler" % a.pca if a.pca is not None
                               else "none (full embedding width)"),
                        "pca_note": (
                            "Tiago's ruling of 28 October: 150 whitened components is the MAIN "
                            "setting, so that the K80 and the HPC quote one number. The "
                            "full-width run is kept as the labelled ABLATION; it is "
                            "GroupedProbe(width=None, penalty=0.1) from "
                            "scripts/run_decodability.py, confirmed from verify_paper_values.py "
                            "as the configuration the published ISBI scanner numbers were "
                            "computed with, so a difference between the two settings is a "
                            "result about the probe and not a correction to either."),
                        "folds": probes.folds,
                        "fold_rule": "Config.probes.fold_assignment, unique patients [i::folds]",
                        "interval": "Resampler(groups=%d).jackknife, replicates recompute "
                                    "balanced accuracy on the retained rows of the same "
                                    "out-of-fold predictions; no refit"
                                    % probes.jackknife_groups},
              "cache_root": a.cache_root, "cells": {}}

    report["rows_file_override"] = a.rows_file
    report["subset_rows"] = a.subset_rows
    for arm in arms:
        rows_path = a.rows_file or os.path.join(masks, ROWFILE[arm])
        rows_store = np.load(rows_path)
        if a.subset_rows:
            rows = np.load(a.subset_rows)
            absent = np.setdiff1d(rows, rows_store)
            if absent.size:
                raise SystemExit(
                    "%d of the %d subset row ids are absent from %s, so the subset is not a "
                    "subset of what this arm's caches hold. Refusing: a positional fallback here "
                    "would compare different frames and look clean."
                    % (absent.size, rows.shape[0], os.path.basename(rows_path)))
            order = np.argsort(rows_store)
            pos = order[np.searchsorted(rows_store, rows, sorter=order)]
            if not np.array_equal(rows_store[pos], rows):
                raise SystemExit("the row-id lookup did not round-trip; refusing")
        else:
            rows = rows_store
            pos = np.arange(rows_store.shape[0])
        report.setdefault("rows_used", {})[arm] = {
            "cache_row_file": rows_path, "n_cache": int(rows_store.shape[0]),
            "n_analysed": int(rows.shape[0]),
            "subset_by_row_id": bool(a.subset_rows)}
        scanner = machine_all[rows]
        patient = patient_all[rows]
        subplane = subplane_all[rows]
        in_sub = np.isin(subplane, SUBPLANES)
        label_for = {"scanner": (scanner, np.ones(len(rows), bool)),
                     "subplane": (subplane, in_sub)}
        print("== %-15s rows=%-5d %s" % (
            arm, len(rows),
            "  ".join("%s %d" % (s, int((scanner == s).sum())) for s in sorted(set(scanner)))),
            flush=True)
        print("   sub-plane in the three brain levels: %d of %d  (%s)" % (
            int(in_sub.sum()), len(rows),
            ", ".join("%s %d" % (s, int((subplane == s).sum())) for s in SUBPLANES)), flush=True)
        for name in encoders:
            path = os.path.join(a.cache_root, "fetal_planes_brain", arm, "E_%s.npy" % name)
            if not os.path.exists(path):
                print("   %-14s ABSENT %s" % (name, path), flush=True)
                continue
            features = np.load(path).astype(np.float64)
            if features.shape[0] != len(rows_store):
                print("   %-14s SHAPE %s against %d cache rows -- skipped"
                      % (name, features.shape, len(rows_store)), flush=True)
                del features
                continue
            if a.subset_rows:
                features = features[pos]
            line = "   %-14s" % name
            for target in targets:
                y, mask = label_for[target]
                got = cell(probes, resampler, features[mask], y[mask], patient[mask],
                           classes=int(np.unique(y[mask]).size), width=a.pca,
                           scanner=scanner[mask] if a.per_scanner else None)
                report["cells"].setdefault(arm, {}).setdefault(name, {})[target] = got
                se = got["balanced_accuracy"]["standard_error"]
                line += "  %s %.4f+-%.4f (cc %.4f)" % (
                    target[:4], got["balanced_accuracy"]["point"],
                    float("nan") if se is None else 1.96 * se, got["chance_corrected"]["point"])
            print(line, flush=True)
            del features
            _write(report, a.out)

    _write(report, a.out)
    print()
    print("json -> %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
