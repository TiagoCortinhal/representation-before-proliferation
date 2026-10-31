#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Difficulty 4c: the frames every clean encoder gets wrong, and what they have in common.

Run::

    PYTHONPATH=src:scripts python scripts/run_difficulty_allfail.py \\
        --oof out/task2_balanced/reports/radial_decoding \\
        --commit <hash> --out <folder>/difficulty_allfail.json

An all-fail frame is one where **no** clean encoder predicts the true class, in the rings inside
the head where the signal lives. Two readings compete and the table is built to separate them: the
frame is degraded, in which case the untrained twins fail there too and it says nothing about
training; or the frame is informative, in which case it is a genuine blind spot shared by every
encoder.

**Three columns, not four.** `fp_labels.npz` carries plane, brain, machine, operator, patient,
train and nothing else, so gestational age is not available in this cohort and the composition is
reported over machine, sub-plane and patient only. That is a limit of the data, not an omission.

**The comparison is against prevalence, not against zero.** Half the all-fail frames being
trans-ventricular means nothing until set beside TV's share of the cohort; the table reports both
and their ratio, so a column that merely reflects how common a class is cannot read as a finding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TRAINED = ("DINOv2-B_final", "DINOv2_final", "MAE-B_final", "Sup-ViT-B_final",
           "RAD-DINO_final", "ConvNeXt-B_third",
           "ResNet50_third")
TWINS = ("random_DINOv2-B_s0_final", "random_DINOv2_s0_final", "random_MAE-B_s0_final",
         "random_RAD-DINO_s0_final", "random_ConvNeXt-B_s0_third",
             "random_ResNet50_s0_third")
INSIDE_HEAD = 4
TARGETS = ("subplane", "scanner")


def share_right(store: dict, stems, target: str) -> tuple:
    """Per frame, inside the head: share of arms correct, and whether any was measured."""
    present = [s for s in stems if s in store]
    if not present:
        return None, None
    first = store[present[0]]
    right = np.zeros(len(first[target]), dtype=np.float64)
    counted = np.zeros_like(right)
    for stem in present:
        block = store[stem]
        correct = block["%s_predicted" % target][:INSIDE_HEAD] == block[target][None, :]
        covered = block["%s_covered" % target][:INSIDE_HEAD].astype(bool)
        right += np.where(covered, correct, 0.0).sum(axis=0)
        counted += covered.sum(axis=0)
    with np.errstate(invalid="ignore"):
        return np.where(counted > 0, right / np.maximum(counted, 1), np.nan), counted


def composition(values: np.ndarray, selected: np.ndarray) -> dict:
    """Share of each level among the selected frames, beside its share of the whole cohort."""
    out = {}
    for level in sorted(set(values.tolist())):
        everywhere = float((values == level).mean())
        here = float((values[selected] == level).mean()) if selected.any() else 0.0
        out[str(level)] = {"share_among_all_fail": round(here, 4),
                           "share_of_cohort": round(everywhere, 4),
                           "ratio": round(here / everywhere, 3) if everywhere else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config

    Config().apply_threads()
    store = {}
    for path in sorted(Path(args.oof).glob("*_oof.npz")):
        with np.load(path, allow_pickle=True) as got:
            store[path.stem[: -len("_oof")]] = {key: got[key] for key in got.files}
    if not store:
        raise SystemExit("no *_oof.npz in %s" % args.oof)

    reference = store[next(iter(store))]
    scanner = np.array([str(v) for v in reference["scanner"]])
    subplane = np.array([str(v) for v in reference["subplane"]])
    patient = np.asarray(reference["patient"])
    rows = np.asarray(reference["row"])

    record = {"commit": args.commit, "trained": [s for s in TRAINED if s in store],
              "twins": [s for s in TWINS if s in store],
              "definition": ("an all-fail frame is one where NO clean encoder predicts the true "
                             "class in any ring inside the head (r < 1)"),
              "gestational_age": ("not available in this cohort: fp_labels.npz carries plane, "
                                  "brain, machine, operator, patient, train and nothing else"),
              "targets": {}}

    for target in TARGETS:
        trained_share, counted = share_right(store, TRAINED, target)
        twin_share, _ = share_right(store, TWINS, target)
        if trained_share is None:
            continue
        usable = np.isfinite(trained_share)
        all_fail = usable & (trained_share == 0.0)
        twin_also = all_fail & np.isfinite(twin_share) & (twin_share == 0.0)

        entry = {
            "n_usable_frames": int(usable.sum()),
            "n_all_fail": int(all_fail.sum()),
            "share_all_fail": round(float(all_fail.sum() / max(usable.sum(), 1)), 4),
            "n_all_fail_twins_also_fail": int(twin_also.sum()),
            "share_of_all_fail_where_twins_also_fail": (
                round(float(twin_also.sum() / all_fail.sum()), 4) if all_fail.any() else None),
            "reading": ("where the twins also fail the frame is hard for everyone and says little "
                        "about training; where they do not, the trained encoders are failing on a "
                        "frame an untrained network handles, which is the interesting case"),
            "by_machine": composition(scanner, all_fail),
            "by_subplane": composition(subplane, all_fail),
            "by_patient": {
                "n_patients_with_an_all_fail_frame": int(np.unique(patient[all_fail]).size),
                "n_patients_total": int(np.unique(patient).size),
                "max_all_fail_frames_in_one_patient": (
                    int(np.bincount(patient[all_fail]).max()) if all_fail.any() else 0),
                "share_of_all_fail_in_the_worst_patient": (
                    round(float(np.bincount(patient[all_fail]).max() / all_fail.sum()), 4)
                    if all_fail.any() else None),
                "note": ("concentration in few patients is the confound to check: a blind spot "
                         "shared by every encoder on one patient is one acquisition, not a "
                         "property of the target")},
            "rows": [int(v) for v in rows[all_fail].tolist()]}
        record["targets"][target] = entry

        print("\n=== %s ===" % target, flush=True)
        print("  all-fail %d of %d frames (%.1f%%); twins also fail on %s"
              % (entry["n_all_fail"], entry["n_usable_frames"],
                 100 * entry["share_all_fail"],
                 "%.1f%%" % (100 * entry["share_of_all_fail_where_twins_also_fail"])
                 if entry["share_of_all_fail_where_twins_also_fail"] is not None else "-"),
              flush=True)
        for column, table in (("machine", entry["by_machine"]),
                              ("sub-plane", entry["by_subplane"])):
            print("  %-10s %s" % (column, "  ".join(
                "%s %.2f/%.2f x%.1f" % (name, v["share_among_all_fail"], v["share_of_cohort"],
                                        v["ratio"] or 0.0) for name, v in table.items())),
                  flush=True)
        print("  patients   %d of %d carry one; worst holds %.1f%% of them"
              % (entry["by_patient"]["n_patients_with_an_all_fail_frame"],
                 entry["by_patient"]["n_patients_total"],
                 100 * (entry["by_patient"]["share_of_all_fail_in_the_worst_patient"] or 0.0)),
              flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    print("\nwrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
