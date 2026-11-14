#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Phase-2 [exploratory]: brain SUB-PLANE as a granularity level, and a three-class sub-plane probe.

Two products on the FETAL PLANES brain frames, both keyed on the brain SUB-PLANE label:

1. SUB-PLANE AS A GRANULARITY LEVEL (E6). The within-brain lattice is frame -> patient -> sub-plane:
   the plane is constant on brain frames, so sub-plane is the coarsest meaningful grouping and it
   sits BETWEEN plane and patient exactly as the task asks. At each level this mirrors granularity.py:
   the aggregated-group mutual k-NN with its frozen neighbourhood and chance, the RSA that carries
   the levels where mutual k-NN cannot (chance zero at every group count), the E6 between-model
   split-half ceiling, and -- the control that decides it -- the group assignment SHUFFLED into
   random groups of identical sizes, with the EXCESS of the real grouping over the shuffled mean
   reported. The neighbour machinery (top_k, overlap, rdm) is IMPORTED from granularity.py so the
   determinism cannot diverge; estimability is read from frozen.neighbourhood, so a level with too
   few groups reports mutual k-NN as not-estimable and lets RSA carry it, and the 3-group sub-plane
   level is flagged indicative_only rather than quoted as exact.

2. A THREE-CLASS SUB-PLANE CAPABILITY PROBE, a SECOND capability measure for E11 alongside C5's
   plane probe. It reproduces C5's statistics per encoder on patient-grouped folds (probe_pass
   folds): few-shot balanced accuracy at 1/5/10/25 % of the training patients over five draws
   (mean, std, per-draw), the 100 %-training anchor, and k-NN at k = 10 and k = 49 -- the same
   fields E11's few-shot arm reads from C5. There is no recorded P3 sub-plane pass, so the anchor
   is the capability number without C5's acceptance test; that absence is recorded, not hidden.

SUB-PLANE LABEL SOURCE. fp_labels['brain'], codes 0/1/2 for the three brain sub-planes and -1 for a
brain frame outside the three, read the same way subplane_prep.py reads it and the brain_subplanes
cohort resolves it. The code order is the release order the cohort pins:
trans-thalamic / trans-cerebellum / trans-ventricular. Frames with brain == -1 carry no sub-plane
and are dropped from both products.

SPACE. The analysis space is READ, never refit here: space_store.load gives the saved brain-set
representation (150 unwhitened components, standardise), and this producer restricts its rows to the
sub-plane subset. That is the within-cell rule -- restrict the cohort representation's rows, never
fit a new space -- and it is why the saved space's row digest is asserted against the frame list.

CPU only. Deterministic: stable sorts and seeded streams throughout.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import time
import zlib
from pathlib import Path

import numpy as np

import frozen
import frame_lists
import space_store
import granularity  # top_k, overlap, rdm -- the determinism-critical neighbour machinery
import pair_sets
from pair_sets import PANEL

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

# Brain codes 0/1/2 index these names, in the release order the brain_subplanes cohort pins.
SUBPLANES = ("trans-thalamic", "trans-cerebellum", "trans-ventricular")

FRACTIONS = (0.01, 0.05, 0.10, 0.25)
DRAWS = 5
KNN_K = (10, 49)


def build_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_brain.npz"),
                    help="FETAL PLANES brain frame set; its sub-plane label is read from the brain "
                         "column of --labels. Default is the biometric brain set; pass a pin brain "
                         "list for the 1,062 pin.")
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"),
                    help="fp_labels.npz, carrying the brain sub-plane column and the patient column")
    ap.add_argument("--space-label", default=None,
                    help="saved-space label for space_store.load; defaults to the frame list's own "
                         "cohort label, so the space fitted on this frame set is the one read")
    ap.add_argument("--variant", choices=("standardise", "covariance"), default="standardise",
                    help="saved-space prescale variant; standardise is the analysis convention")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext_v1repro"),
                    help="embedding cache recorded for provenance; features come from the saved "
                         "space, so this names the cache the space derives from")
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="L2-normalise before mutual k-NN at the level analysis (RSA unchanged); "
                         "the probe is unaffected")
    ap.add_argument("--encoders", nargs="*", default=list(PANEL),
                    help="smoke only: a subset of the panel. A subset run is marked and must not be "
                         "quoted")
    ap.add_argument("--levels", default=None,
                    help="comma-separated subset of frame,patient,sub-plane; default is every level")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--penalty", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--shuffles", type=int, default=200,
                    help="draws of the shuffled control per level; the mean is the control, with "
                         "its 2.5th and 97.5th percentiles")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="smoke only: cap the sub-plane rows. Marked in the record")
    ap.add_argument("--no-probe", action="store_true",
                    help="compute only the level analysis and skip the capability probe")
    ap.add_argument("--no-levels", action="store_true",
                    help="compute only the capability probe and skip the level analysis")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def counts_block(subplane_name, patient):
    """Counts per sub-plane and per patient on the sub-plane subset."""
    per_subplane, patients_per_subplane = {}, {}
    for name in SUBPLANES:
        mask = subplane_name == name
        per_subplane[name] = int(mask.sum())
        patients_per_subplane[name] = int(len(set(patient[mask].tolist())))
    _, frames_each = np.unique(patient, return_counts=True)
    return {
        "n_frames": int(len(subplane_name)),
        "n_patients": int(len(set(patient.tolist()))),
        "counts_per_subplane": per_subplane,
        "patients_per_subplane": patients_per_subplane,
        "frames_per_patient_min": int(frames_each.min()),
        "frames_per_patient_max": int(frames_each.max()),
        "frames_per_patient_mean": float(frames_each.mean()),
        "subplane_label_method": "fp_labels['brain']: codes 0/1/2 index trans-thalamic / "
                                 "trans-cerebellum / trans-ventricular, -1 is a brain frame outside "
                                 "the three and is dropped",
    }


def level_analysis(views, patient, subplane_name, pairs, args, spearmanr):
    """Granularity-style level analysis with sub-plane as a within-brain level. [exploratory]"""
    n = len(patient)
    levels = [("frame", np.arange(n)),
              ("patient", patient),
              ("sub-plane", subplane_name)]
    if args.levels:
        wanted = [name.strip() for name in args.levels.split(",") if name.strip()]
        known = [name for name, _ in levels]
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise SystemExit("REFUSING: unknown level(s) %s; this producer knows %s"
                             % (unknown, known))
        levels = [(name, assignment) for name, assignment in levels if name in wanted]

    def ceiling_for(assignment, groups):
        """E6 between-model split-half ceiling at one granularity (patient-disjoint halves)."""
        subjects = np.unique(patient)
        side = {s: (index % 2) for index, s in enumerate(subjects)}
        half = np.array([side[s] for s in patient])
        spanning = sum(1 for g in groups if len(np.unique(patient[assignment == g])) > 1)
        reliability, usable_counts = {}, {}
        for name in args.encoders:
            halves = []
            for which in (0, 1):
                take = half == which
                blocks = [views[name][take & (assignment == g)].mean(axis=0)
                          if (take & (assignment == g)).any()
                          else np.full(views[name].shape[1], np.nan) for g in groups]
                halves.append(np.stack(blocks))
            usable = np.isfinite(halves[0]).all(1) & np.isfinite(halves[1]).all(1)
            usable_counts[name] = int(usable.sum())
            if usable.sum() < 4:
                reliability[name] = float("nan")
                continue
            first, second = granularity.rdm(halves[0][usable]), granularity.rdm(halves[1][usable])
            reliability[name] = float(spearmanr(first, second)[0])
        ceiling = np.array([float(np.sqrt(max(reliability[a], 0.0) * max(reliability[b], 0.0)))
                            if np.isfinite(reliability[a]) and np.isfinite(reliability[b])
                            else np.nan for a, b in pairs])
        finite = ceiling[np.isfinite(ceiling)]
        counts = sorted(usable_counts.values())
        reason = None
        if not finite.size:
            reason = ("not estimable: a split-half reliability needs each group on both "
                      "patient-disjoint halves, and no model reaches four usable groups here")
        return {"ceiling_estimable": bool(finite.size),
                "ceiling_not_estimable_method": reason,
                "ceiling_mean_over_pairs": float(finite.mean()) if finite.size else float("nan"),
                "ceiling_min": float(finite.min()) if finite.size else float("nan"),
                "ceiling_max": float(finite.max()) if finite.size else float("nan"),
                "ceiling_per_model": reliability,
                "n_groups_spanning_more_than_one_patient": int(spanning),
                "n_pairs_with_ceiling": int(finite.size),
                "ceiling_usable_groups_max": counts[-1] if counts else 0,
                "ceiling_definition": "split-half reliability of each model's own RDM over "
                                      "patient-disjoint halves; a pair's ceiling is the geometric "
                                      "mean of its two reliabilities"}

    def curve_for(assignment):
        """Agreement at one granularity: mutual k-NN with its chance where estimable, and RSA."""
        groups = np.unique(assignment)
        size = len(groups)
        if size < 2:
            return None
        aggregated = {name: np.stack([views[name][assignment == g].mean(axis=0) for g in groups])
                      for name in args.encoders}
        distances = {name: granularity.rdm(aggregated[name]) for name in args.encoders}
        rsa = np.array([float(spearmanr(distances[a], distances[b])[0]) for a, b in pairs])
        hood = frozen.neighbourhood(size, "mutual_knn")
        out = {"n_items": int(size), "n_pairs": int(len(pairs)),
               "rsa_per_pair": rsa, "rsa": float(np.nanmean(rsa)),
               "knn_estimable": bool(hood["estimable"]),
               "knn_not_estimable_reason": (None if hood["estimable"] else hood["reason"])}
        if hood["estimable"]:
            k = hood["k"]
            neighbours = {}
            for name in args.encoders:
                src = (aggregated[name] / (np.linalg.norm(aggregated[name], axis=1, keepdims=True)
                                           + 1e-12) if args.normalise == "l2" else aggregated[name])
                centred = src - src.mean(0, keepdims=True)
                neighbours[name] = granularity.top_k(centred @ centred.T, k)
            knn = np.array([granularity.overlap(neighbours[a], neighbours[b], k) for a, b in pairs])
            out.update({"k": int(k), "chance": float(hood["chance"]),
                        "knn_per_pair": knn, "mutual_knn": float(np.mean(knn)),
                        "mutual_knn_excess_over_chance": float(np.mean(knn) - hood["chance"])})
        else:
            out.update({"k": None, "chance": None, "knn_per_pair": None, "mutual_knn": None})
        out.update(ceiling_for(assignment, groups))
        return out

    def shuffled_like(assignment, stream):
        groups, counts = np.unique(assignment, return_counts=True)
        order = stream.permutation(len(assignment))
        out = np.empty(len(assignment), dtype=object)
        at = 0
        for g, c in zip(groups, counts):
            out[order[at:at + c]] = "shuf_%s" % g
            at += c
        return out

    record = {}
    print("\n%-12s %6s %8s %10s %10s %10s" % ("level", "items", "pairs", "mutual kNN", "RSA",
                                              "RSA excess"), flush=True)
    for label, assignment in levels:
        real = curve_for(assignment)
        if real is None:
            continue
        singleton = int(real["n_items"]) == int(len(assignment))
        stream = np.random.default_rng([args.seed, zlib.crc32(label.encode("utf-8"))])
        shuffles = []
        if not singleton:
            for _ in range(args.shuffles):
                got = curve_for(shuffled_like(assignment, stream))
                if got is not None:
                    shuffles.append(got)

        def spread(key):
            if not shuffles:
                return None
            values = np.asarray([s[key] for s in shuffles], dtype=np.float64)
            values = values[np.isfinite(values)]
            if not values.size:
                return None
            return {"n_shuffles": int(values.size), "mean": float(values.mean()),
                    "p2p5": float(np.percentile(values, 2.5)),
                    "p97p5": float(np.percentile(values, 97.5)),
                    "sd": float(values.std(ddof=1)) if values.size > 1 else None}

        rsa_spread = spread("rsa")
        excess = (float("nan") if singleton or not rsa_spread
                  else real["rsa"] - rsa_spread["mean"])
        pair_boot = np.array([np.nanmean(real["rsa_per_pair"][stream.integers(0, len(pairs),
                                                                              len(pairs))])
                              for _ in range(args.boot)])
        rsa_interval = frozen.encoder_bootstrap(pairs, real["rsa_per_pair"], encoders=args.encoders)
        knn_interval = (frozen.encoder_bootstrap(pairs, real["knn_per_pair"],
                                                 encoders=args.encoders)
                        if real["knn_estimable"] else None)
        record[label] = {
            "n_items": real["n_items"], "n_pairs": real["n_pairs"],
            "k": real["k"], "chance": real["chance"],
            "mutual_knn": real["mutual_knn"],
            "mutual_knn_excess_over_chance": real.get("mutual_knn_excess_over_chance"),
            "knn_estimable": real["knn_estimable"],
            "knn_not_estimable_reason": real["knn_not_estimable_reason"],
            "rsa": real["rsa"],
            "rsa_ci95_pair_bootstrap": [float(np.percentile(pair_boot, 2.5)),
                                        float(np.percentile(pair_boot, 97.5))],
            "rsa_ci95_encoder_bootstrap": rsa_interval["interval"],
            "rsa_encoder_bootstrap": rsa_interval,
            "mutual_knn_ci95_encoder_bootstrap": (knn_interval["interval"] if knn_interval
                                                  else None),
            "rsa_shuffled": (None if singleton or not rsa_spread else rsa_spread["mean"]),
            "rsa_shuffled_spread": rsa_spread,
            "rsa_excess_over_shuffled": (None if singleton else float(excess)),
            "mutual_knn_shuffled": (None if singleton else (spread("mutual_knn") or {}).get("mean")),
            "shuffles_requested": int(args.shuffles),
            "shuffle_method": "the group assignment is permuted into random groups of identical "
                              "sizes; features and group sizes are untouched",
            "shuffled_control_method": ("no shuffled control possible at frame level" if singleton
                                        else "mean over the shuffled regroupings; the excess is "
                                             "taken against that mean, not one draw"),
            "indicative_only": bool(real["n_pairs"] < 100 or real["n_items"] < 10),
            "ceiling_estimable": real["ceiling_estimable"],
            "ceiling_not_estimable_method": real["ceiling_not_estimable_method"],
            "ceiling_mean_over_pairs": real["ceiling_mean_over_pairs"],
            "ceiling_min": real["ceiling_min"], "ceiling_max": real["ceiling_max"],
            "ceiling_per_model": real["ceiling_per_model"],
            "n_pairs_with_ceiling": real["n_pairs_with_ceiling"],
            "n_groups_spanning_more_than_one_patient":
                real["n_groups_spanning_more_than_one_patient"],
            "ceiling_definition": real["ceiling_definition"]}
        print("%-12s %6d %8d %10s %10.4f %10s"
              % (label, real["n_items"], real["n_pairs"],
                 "%.4f" % real["mutual_knn"] if real["knn_estimable"] else "n/e",
                 real["rsa"], "%+.4f" % excess if not singleton else "--"), flush=True)
    return record


def probe(scores, patient, subplane_name, args):
    """C5-style three-class sub-plane capability probe on patient-grouped folds."""
    from probe_pass import fold_assignment
    from representation_analysis.probing import GroupedProbe, balanced_accuracy
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    label = subplane_name.astype(str)
    patient = np.asarray(patient)
    classes = np.array(sorted(set(label.tolist())))
    n_rows = len(label)

    folds = fold_assignment(patient, args.folds, args.seed)
    fold_of_row = folds.pop("_fold_of_row")
    print("probe folds: %s, %d folds, assignment %s"
          % (folds["splitter"], folds["n_folds"], folds["assignment_sha256"][:16]), flush=True)

    # Precompute, per (fraction, draw, fold), the training-patient sample -- encoder independent.
    samples, coverage_failures = {}, []
    for fi, frac in enumerate(FRACTIONS):
        for draw in range(args.draws):
            per_fold, ok = {}, True
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                train_rows = np.flatnonzero(~held)
                train_patients = np.array(sorted(set(patient[train_rows].tolist())))
                rng = np.random.default_rng((args.seed + 7) * 1_000_003 + fi * 100_000
                                            + draw * 1_000 + fold)
                n_sel = min(max(len(classes), int(round(frac * len(train_patients)))),
                            len(train_patients))
                chosen = None
                for _ in range(300):
                    cand = rng.choice(train_patients, size=n_sel, replace=False)
                    sel_rows = train_rows[np.isin(patient[train_rows], cand)]
                    if set(np.unique(label[sel_rows]).tolist()) >= set(classes.tolist()):
                        chosen = cand
                        break
                if chosen is None:
                    ok = False
                    coverage_failures.append({"fraction": frac, "draw": draw, "fold": fold})
                    break
                per_fold[fold] = np.array(chosen)
            samples[(fi, draw)] = per_fold if ok else None

    probe_model = GroupedProbe(width=None, penalty=args.penalty, max_iter=args.max_iter,
                               seed=args.seed, svd_solver="full")
    per_encoder = {}
    for name in args.encoders:
        began = time.time()
        features = np.asarray(scores[name], dtype=np.float64)
        entry = {"few_shot": {}, "knn": {}, "anchor_100pct": None}

        for fi, frac in enumerate(FRACTIONS):
            draw_bas = []
            for draw in range(args.draws):
                per_fold = samples[(fi, draw)]
                if per_fold is None:
                    draw_bas.append(float("nan"))
                    continue
                oof = np.empty(n_rows, dtype=object)
                oof[:] = ""
                for fold in range(folds["n_folds"]):
                    held = fold_of_row == fold
                    sel = np.isin(patient, per_fold[fold]) & (~held)
                    fitted = probe_model.fit(features[sel], label[sel])
                    oof[held] = fitted.predict(features[held])
                draw_bas.append(float(balanced_accuracy(label, oof.astype(str))))
            arr = np.array(draw_bas, dtype=float)
            entry["few_shot"]["%d_percent" % int(round(frac * 100))] = {
                "fraction_of_training_patients": frac,
                "draws": [None if not np.isfinite(x) else round(float(x), 6) for x in arr],
                "mean": (None if not np.isfinite(arr).any() else float(np.nanmean(arr))),
                "std": (None if np.isfinite(arr).sum() < 2 else float(np.nanstd(arr, ddof=1))),
                "n_valid_draws": int(np.isfinite(arr).sum())}

        oof = np.empty(n_rows, dtype=object)
        oof[:] = ""
        for fold in range(folds["n_folds"]):
            held = fold_of_row == fold
            fitted = probe_model.fit(features[~held], label[~held])
            oof[held] = fitted.predict(features[held])
        entry["anchor_100pct"] = {"balanced_accuracy": round(float(balanced_accuracy(
            label, oof.astype(str))), 8)}

        for k in KNN_K:
            oof = np.empty(n_rows, dtype=object)
            oof[:] = ""
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                k_eff = int(min(k, int((~held).sum()) - 1))
                scaler = StandardScaler().fit(features[~held])
                clf = KNeighborsClassifier(n_neighbors=max(1, k_eff)).fit(
                    scaler.transform(features[~held]), label[~held])
                oof[held] = clf.predict(scaler.transform(features[held]))
            entry["knn"]["k%d" % k] = round(float(balanced_accuracy(label, oof.astype(str))), 6)

        per_encoder[name] = entry
        print("  %-13s anchor %.5f | 1%%=%s 25%%=%s | kNN10=%.3f kNN49=%.3f | %.0fs"
              % (name, entry["anchor_100pct"]["balanced_accuracy"],
                 entry["few_shot"]["1_percent"]["mean"], entry["few_shot"]["25_percent"]["mean"],
                 entry["knn"]["k10"], entry["knn"]["k49"], time.time() - began), flush=True)
        del features
        gc.collect()

    return {
        "item": "E11 sub-plane capability arm",
        "n_rows": int(n_rows), "n_patients": int(folds["n_patients"]),
        "n_classes": int(len(classes)), "class_order": [str(c) for c in classes],
        "chance_balanced_accuracy": 1.0 / len(classes),
        "fractions_of_training_patients": list(FRACTIONS), "draws_per_fraction": int(args.draws),
        "knn_k": list(KNN_K),
        "fold_assignment_sha256": folds["assignment_sha256"],
        "row_membership_sha256": folds["row_membership_sha256"],
        "coverage_failures": coverage_failures,
        "capability_method": "three-class sub-plane balanced accuracy per encoder on patient-grouped "
                             "folds, the same statistics C5 reports for the plane probe; a SECOND "
                             "capability measure for E11 beside C5",
        "anchor_acceptance_method": "there is no recorded P3 sub-plane pass, so the 100 %-training "
                                    "anchor is reported as the capability without C5's acceptance "
                                    "test against a recorded value",
        "few_shot_definition": "per fold, train on a seeded subsample of the TRAINING patients "
                               "covering all three sub-planes; out-of-fold balanced accuracy per draw",
        "per_encoder": per_encoder}


def main():
    args = build_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    from scipy.stats import spearmanr

    spec, _paths, rows, patient_all, _plane = frame_lists.read(args.frame_list)
    rows = np.asarray(rows, dtype=int)
    patient_all = np.asarray([str(p) for p in patient_all])
    space_label = args.space_label or spec.get("cohort")
    if not space_label:
        raise SystemExit("REFUSING: the frame list carries no cohort label and --space-label was "
                         "not given, so the saved space cannot be resolved")

    # Sub-plane label from fp_labels['brain'], the same source subplane_prep.py and the
    # brain_subplanes cohort use. Drop frames outside the three named sub-planes (code -1).
    stored = np.load(args.labels, allow_pickle=True)
    brain = np.asarray(stored["brain"])[rows].astype(int)
    if brain.max() >= len(SUBPLANES) or brain.min() < -1:
        raise SystemExit("REFUSING: unexpected brain codes %s" % sorted(set(brain.tolist())))
    sub = brain >= 0
    if not sub.any():
        raise SystemExit("REFUSING: no frames in %s carry a brain sub-plane code 0/1/2"
                         % args.frame_list)
    sub_positions = np.flatnonzero(sub)
    if args.max_rows:
        sub_positions = sub_positions[:args.max_rows]
        print("SMOKE: sub-plane rows capped at %d; this record is marked capped and must not be "
              "quoted." % args.max_rows, flush=True)
    subplane_name = np.array([SUBPLANES[c] for c in brain[sub_positions]])
    patient = patient_all[sub_positions]

    # Read the saved space; assert its rows are this frame set's rows, then restrict to the subset.
    loaded = space_store.load(space_label, args.variant,
                              expect_rows_sha256=space_store.rows_digest(rows))
    missing = [name for name in args.encoders if name not in loaded["scores"]]
    if missing:
        raise SystemExit("REFUSING: the saved space %s has no scores for %s"
                         % (space_label, missing))
    scores = {name: np.asarray(loaded["scores"][name], dtype=np.float64)[sub_positions]
              for name in args.encoders}

    counts = counts_block(subplane_name, patient)
    print("SUB-PLANE SUBSET: %d frames, %d patients | %s"
          % (counts["n_frames"], counts["n_patients"],
             ", ".join("%s=%d" % (n, counts["counts_per_subplane"][n]) for n in SUBPLANES)),
          flush=True)

    pairs = pair_sets.all_120()
    pairs = [(a, b) for a, b in pairs if a in args.encoders and b in args.encoders]

    n_sub = int(len(subplane_name))
    record = {
        "item": "sub-plane level and capability probe",
        "scope": "exploratory",
        "frame_list": str(args.frame_list),
        "space_label": str(space_label), "space_variant": args.variant,
        "encoders_subset_for_smoke": sorted(set(PANEL) - set(args.encoders)) or None,
        "rows_capped_for_smoke": bool(args.max_rows),
        "counts": counts,
        "space_fit_rows": frozen.space_fit(
            loaded["rows"],
            fitted_on="the %s frame set; this analysis restricts those rows to the sub-plane subset"
                      % space_label),
        "levels": None, "capability_probe": None}

    if not args.no_levels:
        record["levels"] = level_analysis(scores, patient, subplane_name, pairs, args, spearmanr)
    if not args.no_probe:
        record["capability_probe"] = probe(scores, patient, subplane_name, args)

    hood = frozen.neighbourhood(n_sub, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n_sub, width=150, k=int(hood["k"]),
                 chance=float(hood["chance"]), width_criterion="analysis_space_components",
                 encoder_order=list(args.encoders),
                 extra={"item": "sub-plane level and capability probe", "scope": "exploratory",
                        "space_label": str(space_label),
                        "levels_written": (sorted(record["levels"]) if record["levels"] else None),
                        "measures": ["mutual_knn", "rsa", "ceiling", "subplane_probe"]})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=args.frame_list,
                                         cache=args.cache, n_rows=n_sub,
                                         extra={"item": "sub-plane level and capability probe",
                                                "space_label": str(space_label)})
    frozen.write_json(args.out, record)
    print("\nwrote %s" % args.out, flush=True)
    print("SUBPLANE_LEVEL_DONE", flush=True)


if __name__ == "__main__":
    main()
