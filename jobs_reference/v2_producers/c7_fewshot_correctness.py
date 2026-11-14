#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""C7 (phase 2): agreement on correct vs wrong frames, correctness from the 5% FEW-SHOT probes.

This repeats C7 (c7_correctness_split.py) but changes ONLY how a frame's correctness is defined.

C7 (v1) read correctness from P3's full out-of-fold predictions: a frame is "correct" for an
encoder when that encoder's full-probe OOF label matches the frame list's plane truth, and the mix
is split into all_correct (every one of the 16 probes right) vs some_wrong (at least one wrong).
Because the full three-class probes are strong, almost every frame is all_correct and the some_wrong
set is tiny.

Here correctness is read from the 5% FEW-SHOT probe instead. For each encoder the 5% few-shot arm
is run on P3's folds (as in c5_fewshot.py): per fold, train on a seeded 5% subsample of the TRAINING
patients covering all three planes, predict the held fold, over `--fewshot-draws` independent draws.
A frame's per-encoder correctness is the MEAN over draws of (predicted == truth), and the frame is
called correct for that encoder when that mean is at least `--fewshot-threshold` (majority of draws,
default 0.5). Few-shot probes are much weaker, so many more frames are wrong and the all_correct vs
some_wrong split is far more balanced -- which is the point of this producer.

Everything else is C7's machinery, unchanged and mirrored from c7_correctness_split.py:
  * the same four measures (debiased CKA, Procrustes, mutual k-NN, CKNNA) over the 120 panel pairs;
  * the same matched-n comparison -- the smaller set measured directly, the larger set at
    `--draws` patient-disjoint subsamples of the smaller set's size, the mean taken over draws;
  * the encoder bootstrap for every interval and for the difference.

Two additions beyond v1:
  * the split is reported overall AND per plane (brain / abdomen / femur), each with its own
    matched-n comparison and estimability guard;
  * the correctness mode is selectable. `--correctness fewshot` (default) is the new definition;
    `--correctness full` reads the P3 full-probe OOF arrays exactly as v1 did.

ACCEPTANCE: with `--correctness full` this script reproduces C7's means -- the all_correct and
some_wrong per-measure means match c7_correctness_split.json (compare with c7_means_check.py). The
few-shot path shares every downstream step with the full path, so the only thing that moves between
the two is the correctness definition.

Space: the 150-component standardise space is READ from space_store (one fit per frame set, never
refit per cell); the correctness subsets and the per-plane cells RESTRICT the rows of that one
cohort-level space, per the frozen within-cell rule. The few-shot probe is fit on the same scores.

[exploratory]
"""
from __future__ import annotations

import argparse
import gc
import itertools
import time
from pathlib import Path

import numpy as np
import torch

import frozen
import frame_lists
import pair_sets
import space_store
import cka_fast
from reference_metrics import AlignmentMetrics
from probe_pass import fold_assignment
from representation_analysis.config import Config
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

PANEL = tuple(pair_sets.PANEL)
MEAS = ("debiased_cka", "procrustes", "mutual_knn", "cknna")
FEWSHOT_FRACTION = 0.05
PLANE_NAMES = {"0": "brain", "1": "abdomen", "2": "femur"}


# --------------------------------------------------------------------------------------------
# Measures and matched-n machinery -- mirrored verbatim from c7_correctness_split.py so the full
# path is byte-for-byte the same computation.
# --------------------------------------------------------------------------------------------
def _l2(x, normalise):
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)) if normalise == "l2" else x


def measures(fa, fb, k, normalise="l2"):
    na, nb = _l2(fa, normalise), _l2(fb, normalise)
    out = {"debiased_cka": float(cka_fast.debiased_cka_features(fa, fb)),
           "procrustes": float(__import__("procrustes_calibrated").procrustes_similarity(fa, fb)),
           "mutual_knn": float(AlignmentMetrics.mutual_knn(torch.from_numpy(na), torch.from_numpy(nb),
                                                           topk=k))}
    out["cknna"] = (float("nan") if k < int(frozen.K_MIN.get("cknna", 2))
                    else float(AlignmentMetrics.cknna(torch.from_numpy(na), torch.from_numpy(nb),
                                                      topk=k)))
    return out


def all_pairs_dict(feats, names, rows, k, normalise):
    """Per measure, a dict of per-pair values keyed 'x|y'."""
    sub = {nm: feats[nm][rows] for nm in names}
    out = {m: {} for m in MEAS}
    for x, y in itertools.combinations(names, 2):
        mv = measures(sub[x], sub[y], k, normalise)
        for m in MEAS:
            out[m]["%s|%s" % (x, y)] = mv[m]
    return out


def encoder_boot_mean(pairdict, names, seed, draws=2000):
    """Encoder-bootstrap CI95 of the 120-pair mean (resample the 16 encoder labels)."""
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        pick = set(names[j] for j in rng.choice(len(names), len(names), replace=True))
        vv = [v for key, v in pairdict.items()
              if key.split("|")[0] in pick and key.split("|")[1] in pick
              and key.split("|")[0] != key.split("|")[1] and np.isfinite(v)]
        if vv:
            means.append(float(np.mean(vv)))
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def patient_disjoint_draw(patient, pool_rows, target, rng):
    pats = list(dict.fromkeys(patient[pool_rows].tolist()))
    rng.shuffle(pats)
    chosen, count = [], 0
    by = {p: pool_rows[patient[pool_rows] == p] for p in set(pats)}
    for p in pats:
        if count >= target:
            break
        chosen.append(by[p]); count += len(by[p])
    return np.concatenate(chosen)[:target] if chosen else np.array([], dtype=int)


def matched_split(feats, patient, ac_rows, sw_rows, k, normalise, draws, seed):
    """C7's matched-n comparison between two row sets. Returns (per_measure, meta) or None.

    The smaller set is measured directly; the larger set is measured at `draws` patient-disjoint
    subsamples of the smaller set's size and averaged. Every interval, and the difference, is
    encoder-bootstrapped. Returns None when either side is too small for a k-neighbour measure.
    """
    sets = {"all_correct": np.asarray(ac_rows, dtype=int),
            "some_wrong": np.asarray(sw_rows, dtype=int)}
    smaller_name = min(sets, key=lambda s: len(sets[s]))
    larger_name = max(sets, key=lambda s: len(sets[s]))
    s_rows, l_rows = sets[smaller_name], sets[larger_name]
    target = int(len(s_rows))

    # Estimability guard: a k-neighbour measure needs more rows than k, and a draw cannot exceed the
    # larger pool. Report rather than crash.
    if target < 2 or target <= k or len(l_rows) < target:
        return None, {"estimable": False,
                      "reason": "matched n = %d with k = %d and larger pool = %d: the smaller set "
                                "is too small for a k-neighbour measure at matched n, so this cell "
                                "is not estimable and no number is computed"
                                % (target, k, len(l_rows)),
                      "n_all_correct": int(len(sets["all_correct"])),
                      "n_some_wrong": int(len(sets["some_wrong"])),
                      "smaller_set": smaller_name, "larger_set": larger_name,
                      "matched_n": target}

    smaller_pairs = all_pairs_dict(feats, PANEL, s_rows, k, normalise)
    rng = np.random.default_rng(seed)
    larger_draw_pairs = []
    for _ in range(draws):
        drow = patient_disjoint_draw(patient, l_rows, target, rng)
        larger_draw_pairs.append(all_pairs_dict(feats, PANEL, drow, k, normalise))
    larger_pairs = {m: {key: float(np.nanmean([d[m][key] for d in larger_draw_pairs]))
                        for key in smaller_pairs[m]} for m in MEAS}

    per_measure = {}
    for m in MEAS:
        sm = float(np.nanmean(list(smaller_pairs[m].values())))
        lm = float(np.nanmean(list(larger_pairs[m].values())))
        diff_pairs = {key: larger_pairs[m][key] - smaller_pairs[m][key] for key in smaller_pairs[m]}
        per_measure[m] = {
            "%s_mean" % smaller_name: sm,
            "%s_ci95_encoder_bootstrap" % smaller_name: encoder_boot_mean(smaller_pairs[m], PANEL, seed),
            "%s_mean" % larger_name: lm,
            "%s_ci95_encoder_bootstrap" % larger_name: encoder_boot_mean(larger_pairs[m], PANEL, seed),
            "difference_%s_minus_%s" % (larger_name, smaller_name): lm - sm,
            "difference_ci95_encoder_bootstrap": encoder_boot_mean(diff_pairs, PANEL, seed)}
    meta = {"estimable": True, "n_all_correct": int(len(sets["all_correct"])),
            "n_some_wrong": int(len(sets["some_wrong"])),
            "smaller_set": smaller_name, "larger_set": larger_name, "matched_n": target,
            "matched_n_draws": int(draws)}
    return per_measure, meta


# --------------------------------------------------------------------------------------------
# Correctness definitions. Each returns a dict name -> bool array of length n: is this encoder
# correct at this frame?
# --------------------------------------------------------------------------------------------
def correctness_full(arrays_dir, truth):
    """v1 correctness: the P3 full-probe OOF label equals the frame-list plane truth."""
    correct = {}
    for name in PANEL:
        pred = np.load(Path(arrays_dir) / ("oof_labels_%s.npy" % name)).astype(str)
        if len(pred) != len(truth):
            raise SystemExit("C7-fs REFUSING: %s OOF has %d labels, truth has %d"
                             % (name, len(pred), len(truth)))
        correct[name] = (pred == truth)
    return correct, {"correctness_method": "all_correct = every one of the 16 FULL P3 probes "
                     "predicts the plane truth; some_wrong = at least one wrong (C7 v1 definition)"}


def correctness_fewshot(feats, patient, plane, truth, folds, seed, fraction, draws, penalty,
                        max_iter):
    """Few-shot correctness: majority over draws of the 5% few-shot OOF label matching truth.

    Mirrors c5_fewshot.py's few-shot arm (P3 folds, 5% of the TRAINING patients per fold with
    three-class coverage, `draws` independent draws) but keeps the per-frame OOF prediction instead
    of collapsing it to balanced accuracy. A frame is correct for an encoder when the mean over
    draws of (predicted == truth) is at least `--fewshot-threshold`.
    """
    n_rows = len(truth)
    patient = np.asarray(patient)
    plane = np.asarray(plane).astype(str)
    classes = np.array(sorted(set(plane.tolist())))

    fold_info = fold_assignment(patient, folds, seed)
    fold_of_row = fold_info.pop("_fold_of_row")

    # Encoder-independent patient samples, so every encoder sees the same patients at a given
    # (draw, fold): the correctness definitions are comparable across encoders by construction.
    samples = {}
    coverage_failures = []
    for draw in range(draws):
        per_fold = {}
        ok = True
        for fold in range(fold_info["n_folds"]):
            held = fold_of_row == fold
            train_rows = np.flatnonzero(~held)
            train_patients = np.array(sorted(set(patient[train_rows].tolist())))
            rng = np.random.default_rng(
                (seed + 7) * 1_000_003 + draw * 1_000 + fold)
            n_sel = max(len(classes), int(round(fraction * len(train_patients))))
            n_sel = min(n_sel, len(train_patients))
            chosen = None
            for _ in range(300):
                cand = rng.choice(train_patients, size=n_sel, replace=False)
                sel_rows = train_rows[np.isin(patient[train_rows], cand)]
                if set(np.unique(plane[sel_rows]).tolist()) >= set(classes.tolist()):
                    chosen = cand
                    break
            if chosen is None:
                ok = False
                coverage_failures.append({"draw": draw, "fold": fold})
                break
            per_fold[fold] = np.array(chosen)
        samples[draw] = per_fold if ok else None

    probe = GroupedProbe(width=None, penalty=penalty, max_iter=max_iter, seed=seed,
                         svd_solver="full")
    correct = {}
    valid_draws = {}
    for name in PANEL:
        feat = feats[name]
        acc = np.zeros(n_rows, dtype=float)
        n_valid = 0
        for draw in range(draws):
            per_fold = samples[draw]
            if per_fold is None:
                continue
            oof = np.empty(n_rows, dtype=object)
            oof[:] = ""
            for fold in range(fold_info["n_folds"]):
                held = fold_of_row == fold
                sel = np.isin(patient, per_fold[fold]) & (~held)
                fitted = probe.fit(feat[sel], plane[sel])
                oof[held] = fitted.predict(feat[held])
            acc += (oof.astype(str) == truth).astype(float)
            n_valid += 1
        valid_draws[name] = n_valid
        if n_valid == 0:
            raise SystemExit("C7-fs REFUSING: every few-shot draw failed three-class coverage for "
                             "%s; the correctness split cannot be defined" % name)
        correct[name] = (acc / n_valid)  # mean over draws, thresholded by the caller
    note = {"correctness_method": "all_correct = every one of the 16 FEW-SHOT 5%% probes is correct "
            "at the frame (mean over %d draws of predicted==truth at least the threshold); "
            "some_wrong = at least one wrong" % draws,
            "fewshot_fraction": fraction, "fewshot_draws": int(draws),
            "fewshot_coverage_failures": coverage_failures,
            "fewshot_valid_draws_per_encoder": {k: int(v) for k, v in valid_draws.items()},
            "fold_assignment_sha256": fold_info["assignment_sha256"],
            "row_membership_sha256": fold_info["row_membership_sha256"]}
    return correct, note


def main():
    ap = argparse.ArgumentParser(description="C7 repeated with few-shot-defined correctness")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"))
    ap.add_argument("--space-label", default=None,
                    help="space_store label; defaults to the frame list's own label")
    ap.add_argument("--variant", default="standardise")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext_v1repro"),
                    help="embedding cache; only used to build features if no saved space is found")
    ap.add_argument("--arrays", default=str(S / "results_biometric_v1" / "p3_arrays_FP_BIOMETRIC"),
                    help="P3 full-probe OOF arrays, for --correctness full")
    ap.add_argument("--correctness", choices=("fewshot", "full"), default="fewshot")
    ap.add_argument("--fewshot-threshold", type=float, default=0.5,
                    help="a frame is correct for an encoder when its mean-over-draws few-shot "
                         "correctness is at least this (0.5 = majority of draws)")
    ap.add_argument("--fewshot-draws", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--penalty", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--k", type=int, default=19)
    ap.add_argument("--draws", type=int, default=20, help="matched-n patient-disjoint draws")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2")
    ap.add_argument("--per-plane", dest="per_plane", action="store_true", default=True)
    ap.add_argument("--no-per-plane", dest="per_plane", action="store_false")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=a.k, chance=1.0,
                       width_criterion="write_check_placeholder")

    spec, paths, rows, patient, plane = frame_lists.read(a.frame_list)
    rows = np.asarray(rows, dtype=int)
    patient = np.asarray(patient)
    plane = np.asarray(plane).astype(str)
    truth = np.array([str(c) for c in plane])
    n = int(len(rows))
    rows_sha = space_store.rows_digest(rows)
    label = a.space_label or str(spec.get("cohort")) if isinstance(spec, dict) else a.space_label

    # Features: read the one saved cohort-level space; fall back to building it the way space_store
    # and c7 v1 both build it (ReleaseSpace, standardise, exact SVD) if the space is absent.
    feats = {}
    space_source = None
    try:
        store = space_store.load(label, a.variant, expect_rows_sha256=rows_sha)
        feats = {nm: np.asarray(store["scores"][nm], dtype=np.float64) for nm in PANEL}
        space_source = store["meta"]["path"]
    except SystemExit:
        config = Config(); config.apply_threads()
        builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                               prescale=a.variant)
        for nm in PANEL:
            block = np.load(Path(a.cache) / ("E_%s.npy" % nm))[rows].astype(np.float64)
            feats[nm] = builder.build(nm, block).unwhitened
            del block; gc.collect()
        space_source = "built inline from %s (%s); no saved space for label %r" % (
            a.cache, a.variant, label)
    print("features ready for %d encoders at n=%d from %s" % (len(feats), n, space_source),
          flush=True)

    # Correctness, as a mean (few-shot) or a boolean (full) per encoder, then thresholded to bool.
    began = time.time()
    if a.correctness == "full":
        raw, correctness_note = correctness_full(a.arrays, truth)
        correct_bool = {nm: raw[nm].astype(bool) for nm in PANEL}
    else:
        raw, correctness_note = correctness_fewshot(
            feats, patient, plane, truth, a.folds, a.seed, FEWSHOT_FRACTION, a.fewshot_draws,
            a.penalty, a.max_iter)
        correct_bool = {nm: (raw[nm] >= a.fewshot_threshold) for nm in PANEL}
    print("correctness (%s) computed in %.0fs" % (a.correctness, time.time() - began), flush=True)

    all_correct_bool = np.ones(n, dtype=bool)
    for nm in PANEL:
        all_correct_bool &= correct_bool[nm]

    def split_pool(pool_rows):
        pool_rows = np.asarray(pool_rows, dtype=int)
        mask = all_correct_bool[pool_rows]
        return pool_rows[mask], pool_rows[~mask]

    # Overall split.
    ac_all, sw_all = split_pool(np.arange(n))
    print("overall: all-correct %d | some-wrong %d" % (len(ac_all), len(sw_all)), flush=True)
    overall_pm, overall_meta = matched_split(feats, patient, ac_all, sw_all, a.k, a.normalise,
                                             a.draws, a.seed)
    if overall_pm is not None:
        for m in MEAS:
            pm = overall_pm[m]
            sname, lname = overall_meta["smaller_set"], overall_meta["larger_set"]
            print("  %-13s %s %.4f  %s %.4f" % (m, sname, pm["%s_mean" % sname],
                                               lname, pm["%s_mean" % lname]), flush=True)

    # Per-plane splits: restrict the SAME cohort-level space to each plane, then split by correctness.
    per_plane = {}
    if a.per_plane:
        for p in sorted(set(plane.tolist())):
            pool = np.flatnonzero(plane == p)
            ac_p, sw_p = split_pool(pool)
            pm, meta = matched_split(feats, patient, ac_p, sw_p, a.k, a.normalise, a.draws, a.seed)
            pname = PLANE_NAMES.get(p, p)
            print("  plane %-8s (code %s) n=%d all-correct %d some-wrong %d%s"
                  % (pname, p, len(pool), len(ac_p), len(sw_p),
                     "" if pm is not None else "  [not estimable]"), flush=True)
            per_plane[pname] = {"plane_code": p, "n_rows": int(len(pool)),
                                "per_measure": pm, **meta}

    record = {
        "item": "C7 few-shot correctness split",
        "cohort": "FETAL_PLANES", "n_rows": n, "k": a.k,
        "correctness_mode": a.correctness,
        "fewshot_threshold": a.fewshot_threshold,
        "space_label": label, "space_variant": a.variant,
        "n_all_correct": int(len(ac_all)), "n_some_wrong": int(len(sw_all)),
        "smaller_set": (overall_meta["smaller_set"] if overall_pm is not None else None),
        "larger_set": (overall_meta["larger_set"] if overall_pm is not None else None),
        "matched_n": (overall_meta["matched_n"] if overall_pm is not None else None),
        "normalise_method": ("mutual_knn and cknna on L2-normalised features (decision A); CKA and "
                             "Procrustes unaffected" if a.normalise == "l2"
                             else "inner product, unnormalised (v1)"),
        "matched_n_method": "the smaller set measured directly; the larger set at %d patient-"
                            "disjoint draws of the smaller set's size; encoder bootstrap for every "
                            "interval and for the difference" % a.draws,
        "per_measure": overall_pm,
        "overall_estimability": overall_meta,
        "per_plane": per_plane,
        "acceptance_method": "with --correctness full this producer reproduces C7's all_correct and "
                             "some_wrong per-measure means (c7_correctness_split.json); the few-shot "
                             "path differs only in the correctness definition",
        "added": "9 Nov 2026"}
    record.update(correctness_note)

    hood = frozen.neighbourhood(n, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n, width=150, k=a.k, chance=float(hood["chance"]),
                 width_criterion="c7_fewshot_correctness", encoder_order=list(PANEL),
                 extra={"item": "C7 few-shot correctness"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=a.frame_list,
                                         cache=a.cache, n_rows=n,
                                         extra={"item": "C7 few-shot correctness"})
    frozen.write_json(a.out, record)
    print("C7_FEWSHOT_CORRECTNESS_DONE", flush=True)


if __name__ == "__main__":
    main()
