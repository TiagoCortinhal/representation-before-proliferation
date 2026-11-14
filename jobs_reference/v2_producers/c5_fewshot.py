#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""C5: label-budget (few-shot) and k-NN probes on P3's exact folds, biometric three-class set.

The representation is held fixed: for each encoder the 150 unwhitened components are built the same
way P3 builds them (ReleaseSpace, prescale=standardise, exact full SVD, fit on the kept rows). The
folds are P3's folds, reconstructed by probe_pass.fold_assignment and asserted byte-identical to
P3's recorded assignment_sha256 and row_membership_sha256. Only the probe's TRAINING LABEL BUDGET
varies.

Three arms:
  1. few-shot logistic: for each fold, train on a fraction of the TRAINING patients (not rows), eval
     on the held fold. Fractions 1, 5, 10, 25 %. Five independent patient draws per fraction. The
     drawn patient sets are built once, independent of the encoder, so every encoder sees the same
     patients at a given (fraction, draw, fold): the arms are comparable across encoders by
     construction. A draw is NaN if any fold's sample fails to cover all three planes after the
     retry budget.
  2. 100 % anchor: one logistic arm trained on every training patient. This is the quantity P3
     records, so it is the ACCEPTANCE TEST: the anchor's per-encoder balanced accuracy must equal
     P3's recorded value to 1e-6. If it does not, the producer STOPS (it does not adjust anything).
  3. k-NN on the same folds and features, k = 10 and 49, StandardScaler fit on the training fold.

Six-class: the biometric primary set carries three planes only, so C5 runs three-class here. A
six-class C5 needs the all-planes 12,058 set and is out of scope for the biometric-primary run; that
is recorded, not silently dropped.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

import frozen
import frame_lists
from probe_pass import fold_assignment
from representation_analysis.config import Config
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
FRACTIONS = (0.01, 0.05, 0.10, 0.25)
DRAWS = 5
KNN_K = (10, 49)


def draw_patients(train_patients, plane_of_patient, frac, rng, classes, retries=300):
    """A seeded subsample of training patients covering every class, or None if it cannot."""
    n_sel = max(len(classes), int(round(frac * len(train_patients))))
    n_sel = min(n_sel, len(train_patients))
    for _ in range(retries):
        chosen = rng.choice(train_patients, size=n_sel, replace=False)
        present = {plane_of_patient[p] for p in chosen}
        if all(str(c) in present for c in classes):
            return np.array(chosen)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="C5 few-shot + kNN on P3 folds")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"))
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--p3", default=str(S / "results_biometric_v1" / "p3_FP_BIOMETRIC_natural.json"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--penalty", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--anchor-tol", type=float, default=1e-6)
    ap.add_argument("--encoders", nargs="*", default=list(PANEL))
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=4632, width=150, k=1,
                       chance=1.0 / 3.0, width_criterion="write_check_placeholder")

    config = Config()
    config.apply_threads()
    components = int(frozen.axis("analysis_space", "components"))
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    spec, _paths, rows, patient, plane = frame_lists.read(args.frame_list)
    keep = np.asarray(rows, dtype=int)
    patient = np.asarray(patient)
    plane = np.asarray(plane).astype(str)
    n_rows = int(len(keep))
    classes = np.array(sorted(set(plane.tolist())))
    cohort_name = frozen.cohort_of(args.frame_list)

    # P3's folds, reconstructed and asserted identical.
    folds = fold_assignment(patient, args.folds, args.seed)
    fold_of_row = folds.pop("_fold_of_row")
    p3 = json.loads(Path(args.p3).read_text())
    p3_folds = p3["fold_assignment"]
    for key in ("assignment_sha256", "row_membership_sha256", "patient_order_sha256"):
        if folds[key] != p3_folds[key]:
            raise SystemExit("C5 REFUSING: reconstructed %s %s != P3 %s"
                             % (key, folds[key][:16], p3_folds[key][:16]))
    print("C5 folds match P3: assignment %s row_membership %s"
          % (folds["assignment_sha256"][:16], folds["row_membership_sha256"][:16]), flush=True)

    # plane per patient (patient->single plane? patients can span planes; here we only need class
    # coverage of a SAMPLE, so map each patient to the set is unnecessary: we check coverage on rows)
    # Precompute, per (fraction, draw), the training-patient sample for every fold -- encoder
    # independent, so all encoders share them.
    rng_root = np.random.default_rng(args.seed + 7)
    # a patient's planes (a patient may contribute rows of >1 plane): represent by the first for the
    # cheap pre-check, but validate class coverage on the actual sampled ROWS below.
    samples = {}
    coverage_failures = []
    draws = int(args.draws)
    for fi, frac in enumerate(FRACTIONS):
        for draw in range(draws):
            per_fold = {}
            ok = True
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                train_rows = np.flatnonzero(~held)
                train_patients = np.array(sorted(set(patient[train_rows].tolist())))
                rng = np.random.default_rng(
                    (args.seed + 7) * 1_000_003 + fi * 100_000 + draw * 1_000 + fold)
                n_sel = max(len(classes), int(round(frac * len(train_patients))))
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
                    coverage_failures.append({"fraction": frac, "draw": draw, "fold": fold})
                    break
                per_fold[fold] = np.array(chosen)
            samples[(fi, draw)] = per_fold if ok else None
    print("precomputed %d (fraction,draw) patient samples; %d coverage failures"
          % (len(samples), len(coverage_failures)), flush=True)

    probe = GroupedProbe(width=None, penalty=args.penalty, max_iter=args.max_iter,
                         seed=args.seed, svd_solver="full")

    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    per_encoder = {}
    anchor_fail = []
    for name in args.encoders:
        began = time.time()
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            raise SystemExit("C5 REFUSING: no cache for %s at %s" % (name, path))
        block = np.load(path)[keep].astype(np.float64)
        features = builder.build(name, block).unwhitened
        del block
        gc.collect()

        entry = {"few_shot": {}, "knn": {}, "anchor_100pct": None}

        # few-shot
        for fi, frac in enumerate(FRACTIONS):
            draw_bas = []
            for draw in range(draws):
                per_fold = samples[(fi, draw)]
                if per_fold is None:
                    draw_bas.append(float("nan"))
                    continue
                oof = np.empty(n_rows, dtype=object)
                oof[:] = ""
                for fold in range(folds["n_folds"]):
                    held = fold_of_row == fold
                    sel_patients = per_fold[fold]
                    sel = np.isin(patient, sel_patients) & (~held)
                    fitted = probe.fit(features[sel], plane[sel])
                    oof[held] = fitted.predict(features[held])
                draw_bas.append(float(balanced_accuracy(plane, oof.astype(str))))
            arr = np.array(draw_bas, dtype=float)
            entry["few_shot"]["%d_percent" % int(round(frac * 100))] = {
                "fraction_of_training_patients": frac,
                "draws": [None if not np.isfinite(x) else round(float(x), 6) for x in arr],
                "mean": (None if not np.isfinite(arr).any() else float(np.nanmean(arr))),
                "std": (None if np.isfinite(arr).sum() < 2 else float(np.nanstd(arr, ddof=1))),
                "n_valid_draws": int(np.isfinite(arr).sum())}

        # 100% anchor (acceptance against P3)
        oof = np.empty(n_rows, dtype=object)
        oof[:] = ""
        for fold in range(folds["n_folds"]):
            held = fold_of_row == fold
            fitted = probe.fit(features[~held], plane[~held])
            oof[held] = fitted.predict(features[held])
        anchor_ba = float(balanced_accuracy(plane, oof.astype(str)))
        recorded = float(p3["per_encoder"][name]["balanced_accuracy"])
        diff = abs(anchor_ba - recorded)
        entry["anchor_100pct"] = {"balanced_accuracy": round(anchor_ba, 8),
                                  "p3_recorded": round(recorded, 8),
                                  "abs_difference": diff,
                                  "within_tol": bool(diff <= args.anchor_tol)}
        if diff > args.anchor_tol:
            anchor_fail.append({"encoder": name, "c5": anchor_ba, "p3": recorded, "diff": diff})

        # kNN
        for k in KNN_K:
            oof = np.empty(n_rows, dtype=object)
            oof[:] = ""
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                scaler = StandardScaler().fit(features[~held])
                tr = scaler.transform(features[~held])
                te = scaler.transform(features[held])
                clf = KNeighborsClassifier(n_neighbors=k).fit(tr, plane[~held])
                oof[held] = clf.predict(te)
            entry["knn"]["k%d" % k] = round(float(balanced_accuracy(plane, oof.astype(str))), 6)

        per_encoder[name] = entry
        a = entry["anchor_100pct"]
        print("  %-13s anchor %.5f (P3 %.5f d=%.2e %s) | 1%%=%s 25%%=%s | kNN10=%.3f kNN49=%.3f | %.0fs"
              % (name, a["balanced_accuracy"], a["p3_recorded"], a["abs_difference"],
                 "OK" if a["within_tol"] else "FAIL",
                 entry["few_shot"]["1_percent"]["mean"],
                 entry["few_shot"]["25_percent"]["mean"],
                 entry["knn"]["k10"], entry["knn"]["k49"], time.time() - began), flush=True)
        del features
        gc.collect()

    if anchor_fail:
        # Acceptance test failed: stop and report, do not adjust anything.
        stop = {"item": "C5", "STOPPED": True,
                "reason_method": "the 100%-training anchor did not reproduce P3's recorded balanced "
                                 "accuracy within tolerance; per Tiago's rule the producer stops and "
                                 "reports rather than adjusting anything to pass",
                "anchor_tol": args.anchor_tol, "anchor_failures": anchor_fail,
                "per_encoder": per_encoder}
        Path(args.out).write_text(json.dumps(stop, indent=1))
        print("C5_STOPPED acceptance anchor failed for %d encoder(s): %s"
              % (len(anchor_fail), [f["encoder"] for f in anchor_fail]), flush=True)
        raise SystemExit(1)

    record = {
        "item": "C5 few-shot and kNN on P3 folds",
        "cohort": cohort_name, "n_rows": n_rows, "n_patients": folds["n_patients"],
        "n_classes": int(len(classes)), "class_order": [str(c) for c in classes],
        "chance_balanced_accuracy": 1.0 / len(classes),
        "components": components, "space_variant": "standardise",
        "fractions_of_training_patients": list(FRACTIONS), "draws_per_fraction": int(args.draws),
        "knn_k": list(KNN_K),
        "folds_match_p3": True,
        "fold_assignment_sha256": folds["assignment_sha256"],
        "row_membership_sha256": folds["row_membership_sha256"],
        "anchor_acceptance_method": "the 100%-training logistic arm reproduces P3's recorded "
                                    "balanced accuracy for every encoder within 1e-6; this is the "
                                    "producer's acceptance test",
        "feature_construction": "ReleaseSpace prescale=standardise, 150 unwhitened components, "
                                "exact full SVD, fit on the kept rows exactly as P3 builds them",
        "few_shot_definition": "per fold, train on a seeded subsample of the TRAINING patients "
                               "covering all three planes; out-of-fold balanced accuracy per draw",
        "six_class_scope_method": "the biometric primary set is three-class; a six-class C5 needs "
                          "the all-planes 12,058 set and is out of scope for this biometric-primary "
                          "run",
        "coverage_failures": coverage_failures,
        "per_encoder": per_encoder,
        "added": "8 Nov 2026"}
    hood = frozen.neighbourhood(n_rows, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n_rows, width=150, k=int(hood["k"]),
                 chance=float(hood["chance"]), width_criterion="c5_fewshot_knn_on_p3_folds",
                 encoder_order=list(PANEL), extra={"item": "C5"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=args.frame_list,
                                         n_rows=n_rows, extra={"item": "C5"})
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out, flush=True)
    print("C5_DONE", flush=True)


if __name__ == "__main__":
    main()
