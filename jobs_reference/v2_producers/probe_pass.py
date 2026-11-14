#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""P3: the probe pass. Out-of-fold plane predictions for all sixteen encoders, saved.

Fresh producer, written from the frozen specification and the producer table of 7 November 2026.
The tested pieces are IMPORTED, not reimplemented:

  representation_analysis.probing.GroupedProbe     the multinomial logistic plane probe
  representation_analysis.probing.FittedProbe      predict and class-aligned predict_proba
  representation_analysis.probing.balanced_accuracy
  representation_analysis.space.ReleaseSpace       the only route to the analysis space
  frozen.stamp / frozen.realised / frozen.write_json

**Why this producer exists.** E11 and E17 currently fit their own probes inline and throw the
predictions away -- `capability_trend.py` calls `model.predict(...)` for scoring and discards it,
and `e17_functional.py` refits because "the predictions did not exist". Two producers fitting two
probes cannot be compared cell by cell, and the frozen plan forbids it: every downstream item reads
THESE predictions and none of them refits.

**The fold assignment is the product, as much as the predictions.** One `GroupKFold` assignment of
patients to five folds per cohort, drawn once, with the patient order it ran over recorded and
pinned by digest, and shared by every encoder. The library's own `GroupedProbe.out_of_fold` strides
patients (`unique[fold::splits]`) and returns labels only, so it is not used here: it would give
each encoder its own implicit assignment and no probabilities.

**What it writes.** Per cohort, a JSON with the fold assignment and its digest, the class order, and
per encoder the balanced accuracy, the plain accuracy, the error count and the digests of two
sidecar arrays; and per encoder those arrays, `oof_labels_<Enc>.npy` (one label per frame) and
`oof_proba_<Enc>.npy` (frames x classes, columns in the recorded class order). The arrays are
sidecars rather than JSON fields because 12,058 frames x 6 classes x 16 encoders is a megabyte of
numbers that no one reads by eye, and a digest in the record is what makes them verifiable.

HC18 is absent by construction: one plane label, so there is nothing to classify.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import time
from pathlib import Path

import numpy as np

import frozen
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")


def build_args():
    ap = argparse.ArgumentParser(description="P3: the probe pass")
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"))
    ap.add_argument("--frame-list", default=None,
                    help="required for any cohort other than FETAL PLANES; carries patient and "
                         "plane for the external cohorts")
    ap.add_argument("--group-from", default=None,
                    help="npz written by duplicate_groups.py holding a row-aligned `group` label. "
                         "Patients that share an identical image are merged into one group, so a "
                         "duplicate pair cannot be split across folds. Required for AFRICAN.")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--penalty", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoders", nargs="*", default=list(PANEL),
                    help="smoke only: a subset. A subset run is marked and must not be quoted")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="smoke only: cap the rows. Marked in the record")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arrays-dir", default=None,
                    help="where the sidecar arrays go; defaults to <out>'s directory")
    return ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")


def digest_of(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def grouping_from(path: str, patient: np.ndarray) -> tuple:
    """The row-aligned merged group label, checked against this cohort's rows."""
    import numpy as _np

    store = _np.load(path, allow_pickle=True)
    if "group" not in store:
        raise SystemExit("P3: %s holds no `group` array" % path)
    group = _np.asarray(store["group"]).astype(str)
    if len(group) != len(patient):
        raise SystemExit("P3: %s holds %d rows, the cohort has %d; no row-wise join is possible"
                         % (path, len(group), len(patient)))
    stored_patient = (_np.asarray(store["patient"]).astype(str) if "patient" in store else None)
    if stored_patient is not None and not _np.array_equal(stored_patient, patient):
        raise SystemExit("P3: the patient column in %s differs from the cohort's, so the group "
                         "labels are not aligned to these rows" % path)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return group, {"group_file": str(path), "group_file_sha256": digest,
                   "n_groups": int(len(set(group.tolist()))),
                   "n_patient_labels": int(len(set(patient.tolist()))),
                   "patients_merged_away": int(len(set(patient.tolist()))
                                               - len(set(group.tolist()))),
                   "grouping_method": "patients sharing an identical image are merged into one "
                                      "group, so a duplicate pair cannot be split across folds"}


def fold_assignment(patient: np.ndarray, folds: int, seed: int) -> dict:
    """One GroupKFold assignment of PATIENTS to folds, with the order it ran over recorded.

    GroupKFold is deterministic given the group order, so the order is the thing that has to be
    pinned: the same patients in a different order give a different assignment. It is recorded and
    digested, and the digest covers the per-patient fold index, not just the patient list.
    """
    from sklearn.model_selection import GroupKFold

    order = np.array(sorted(set(patient.tolist())))
    rows = np.arange(len(patient))
    splitter = GroupKFold(n_splits=min(folds, len(order)))
    fold_of_row = np.full(len(patient), -1, dtype=int)
    for index, (_train, test) in enumerate(splitter.split(rows, groups=patient)):
        fold_of_row[test] = index
    if (fold_of_row < 0).any():
        raise SystemExit("P3: %d rows were assigned to no fold" % int((fold_of_row < 0).sum()))

    fold_of_patient = {}
    for name in order:
        values = np.unique(fold_of_row[patient == name])
        if len(values) != 1:
            raise SystemExit("P3: patient %r spans folds %s; the split is not patient-grouped"
                             % (name, values.tolist()))
        fold_of_patient[str(name)] = int(values[0])

    payload = ",".join("%s:%d" % (name, fold_of_patient[str(name)]) for name in order)
    return {
        "n_folds": int(splitter.get_n_splits()),
        "n_patients": int(len(order)),
        "patient_order_sha256": hashlib.sha256(",".join(map(str, order)).encode()).hexdigest(),
        "assignment_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "fold_sizes_rows": [int((fold_of_row == i).sum()) for i in range(splitter.get_n_splits())],
        "fold_sizes_patients": [sum(1 for v in fold_of_patient.values() if v == i)
                                for i in range(splitter.get_n_splits())],
        "splitter": "GroupKFold",
        "seed": int(seed),
        # The digest that covers ROW MEMBERSHIP. The patient-to-fold digest above cannot tell two
        # runs apart whose rows differ while their group map agrees, which is what changes whenever
        # a cohort is re-pinned or filtered.
        "row_membership_sha256": hashlib.sha256(
            ",".join("%d:%d" % (row, fold) for row, fold in enumerate(fold_of_row))
            .encode()).hexdigest(),
        "digest_scope_method": "row_membership_sha256 covers every row's fold index; "
                        "assignment_sha256 covers the group-to-fold map only",
        "n_rows": int(len(fold_of_row)),
        "_fold_of_row": fold_of_row,
    }


def main() -> None:
    args = build_args()
    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    components = int(frozen.axis("analysis_space", "components"))
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    if args.frame_list:
        import frame_lists
        spec, _paths, rows, patient, plane = frame_lists.read(args.frame_list)
        keep = np.asarray(rows, dtype=int)
        patient = np.asarray(patient)
        plane = np.asarray(plane)
        cohort_name = frozen.cohort_of(args.frame_list)
    else:
        if args.cohort != "FETAL_PLANES":
            raise SystemExit("REFUSING: --frame-list is required for cohort %s" % args.cohort)
        cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
        keep = np.asarray(cohort.keep)
        stored = np.load(args.labels, allow_pickle=True)
        patient = np.asarray(stored["patient"])[keep]
        plane = np.asarray(stored["plane"])[keep]
        cohort_name = "FETAL_PLANES"

    if args.max_rows:
        if keep.dtype == bool:
            chosen = np.flatnonzero(keep)[: args.max_rows]
            keep = np.zeros_like(keep)
            keep[chosen] = True
            stored = np.load(args.labels, allow_pickle=True)
            patient = np.asarray(stored["patient"])[keep]
            plane = np.asarray(stored["plane"])[keep]
        else:
            keep, patient, plane = (keep[: args.max_rows], patient[: args.max_rows],
                                    plane[: args.max_rows])
        print("SMOKE: rows capped at %d; this record is marked capped and must not be quoted."
              % args.max_rows, flush=True)

    n_rows = int(keep.sum()) if keep.dtype == bool else int(len(keep))
    classes = np.array(sorted(set(plane.tolist())))
    if len(classes) < 2:
        raise SystemExit("P3: %s carries %d plane label(s); there is nothing to classify"
                         % (cohort_name, len(classes)))
    hood = frozen.neighbourhood(n_rows, "mutual_knn")
    group_label, grouping_record = ((patient, {"grouping_method": "patient column only; no duplicate grouping was supplied"})
                                   if not args.group_from
                                   else grouping_from(args.group_from, patient))
    folds = fold_assignment(group_label, args.folds, args.seed)
    folds["grouping"] = grouping_record
    fold_of_row = folds.pop("_fold_of_row")

    arrays = Path(args.arrays_dir) if args.arrays_dir else Path(args.out).parent
    arrays.mkdir(parents=True, exist_ok=True)

    print("P3 CONFIGURATION", flush=True)
    print("  cohort      %s | rows %d | patients %d | classes %d %s"
          % (cohort_name, n_rows, folds["n_patients"], len(classes), list(classes)), flush=True)
    print("  space       standardise -> %d components -> unwhitened" % components, flush=True)
    print("  probe       GroupedProbe(width=None, C=%.3f, max_iter=%d), multinomial logistic"
          % (args.penalty, args.max_iter), flush=True)
    print("  folds       %s, %d folds, rows %s, patients %s"
          % (folds["splitter"], folds["n_folds"], folds["fold_sizes_rows"],
             folds["fold_sizes_patients"]), flush=True)
    print("  assignment  sha256 %s (patient order %s)"
          % (folds["assignment_sha256"][:16], folds["patient_order_sha256"][:16]), flush=True)

    chance_balanced = 1.0 / len(classes)
    record = {
        "cohort": cohort_name,
        "n_rows": n_rows,
        "n_patients": folds["n_patients"],
        "n_classes": int(len(classes)),
        "class_order": [str(c) for c in classes],
        "chance_balanced_accuracy": chance_balanced,
        "components": components,
        "k": int(hood["k"]),
        "chance_level": float(hood["chance"]),
        "k_category": hood.get("category"),
        "fold_assignment": folds,
        "probe_method": "multinomial logistic on the 150 unwhitened components, "
                        "StandardScaler inside each fold, C=%.3f, max_iter=%d" % (args.penalty,
                                                                                 args.max_iter),
        "arrays_dir": str(arrays),
        "rows_capped_for_smoke": bool(args.max_rows),
        "encoders_subset_for_smoke": sorted(set(PANEL) - set(args.encoders)) or None,
        "per_encoder": {},
    }

    probe = GroupedProbe(width=None, penalty=args.penalty, max_iter=args.max_iter,
                         seed=args.seed, svd_solver="full")

    for name in args.encoders:
        began = time.time()
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            raise SystemExit("REFUSING: no cache for %s at %s" % (name, path))
        block = np.load(path)
        block = block[keep]
        features = builder.build(name, block.astype(np.float64)).unwhitened
        del block
        gc.collect()

        predicted = np.full(n_rows, "", dtype=object)
        probabilities = np.full((n_rows, len(classes)), np.nan)
        for fold in range(folds["n_folds"]):
            held = fold_of_row == fold
            fitted = probe.fit(features[~held], plane[~held])
            predicted[held] = fitted.predict(features[held])
            probabilities[held] = fitted.predict_proba(features[held], classes=classes)
        if (predicted == "").any():
            raise SystemExit("P3: %d frames received no prediction" % int((predicted == "").sum()))
        if not np.isfinite(probabilities).all():
            raise SystemExit("P3: %d non-finite probability cells"
                             % int((~np.isfinite(probabilities)).sum()))

        labels_path = arrays / ("oof_labels_%s.npy" % name)
        proba_path = arrays / ("oof_proba_%s.npy" % name)
        np.save(labels_path, predicted.astype(str))
        np.save(proba_path, probabilities.astype(np.float32))

        correct = predicted.astype(str) == plane.astype(str)
        entry = {
            "balanced_accuracy": float(balanced_accuracy(plane.astype(str),
                                                         predicted.astype(str))),
            "accuracy": float(correct.mean()),
            "n_wrong": int((~correct).sum()),
            "n": n_rows,
            "k": int(hood["k"]),
            "chance_level": float(hood["chance"]),
            "chance_balanced_accuracy": chance_balanced,
            "labels_path": str(labels_path),
            "proba_path": str(proba_path),
            "labels_sha256": digest_of(predicted.astype(str)),
            "proba_sha256": digest_of(probabilities.astype(np.float32)),
            "seconds": time.time() - began,
        }
        record["per_encoder"][name] = entry
        print("  %-14s balanced %.4f  accuracy %.4f  wrong %5d/%d  [%.1f s]"
              % (name, entry["balanced_accuracy"], entry["accuracy"], entry["n_wrong"], n_rows,
                 entry["seconds"]), flush=True)
        del features, probabilities, predicted
        gc.collect()
        frozen.stamp(record, cohort_name, n_rows, width=components, k=int(hood["k"]),
                     chance=float(hood["chance"]),
                     width_criterion="analysis_space_components",
                     encoder_order=list(args.encoders),
                     extra={"stage": "partial", "encoders_done": sorted(record["per_encoder"])})
        frozen.write_json(str(Path(args.out).with_suffix(".partial.json")), record)

    scores = {name: entry["balanced_accuracy"] for name, entry in record["per_encoder"].items()}
    ranked = sorted(scores, key=scores.get, reverse=True)
    record["balanced_accuracy_range"] = [float(min(scores.values())), float(max(scores.values()))]
    record["rank_order"] = ranked
    print("\n  balanced accuracy range [%.4f, %.4f] | best %s | worst %s"
          % (record["balanced_accuracy_range"][0], record["balanced_accuracy_range"][1],
             ranked[0], ranked[-1]), flush=True)

    frozen.stamp(record, cohort_name, n_rows, width=components, k=int(hood["k"]),
                 chance=float(hood["chance"]),
                 width_criterion="analysis_space_components",
                 encoder_order=list(args.encoders),
                 extra={"stage": "complete", "n_folds": folds["n_folds"],
                        "assignment_sha256": folds["assignment_sha256"]})
    record["realised"] = frozen.realised(cohort=cohort_name, frame_list=args.frame_list,
                                         cache=args.cache, n_rows=n_rows,
                                         extra={"n_folds": folds["n_folds"],
                                                "assignment_sha256": folds["assignment_sha256"],
                                                "n_classes": int(len(classes))})
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record)
    print("\nwrote %s" % args.out, flush=True)
    print("PROBE_PASS_DONE", flush=True)


if __name__ == "__main__":
    main()
