#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Per-location plane-classification maps, same construction as the head-mask grid.

A 1x1 probe on frozen dense features predicts the FRAME's plane label at every location; the map
shows the probability of the TRUE class at each location. Identical probe, identical fitting,
patient-grouped folds, and the same frames the mask grid uses.

**TWO THINGS STATED HERE RATHER THAN LEFT IMPLICIT.**

1. **The label is frame-level, applied to every location.** This is naive multiple-instance
   learning: the training signal asserts that every location of a four-chamber view is a
   four-chamber view, which is false for most of them. The probe is therefore being asked to find
   locations that happen to be predictive, and a confident map is not evidence that the plane is
   visible at that location -- only that the location correlates with the frame's label.

2. **There is NO GEOMETRIC CEILING for a classification target, so the span normalisation does not
   apply.** The mask grid could divide by (ceiling - floor) because a mask has a best achievable
   value on a given grid; a class label has none. Reporting a 0-to-1 span here would invite a
   reader to compare it with the mask figure's numbers, which would be meaningless. Instead the
   floor is an INTERCEPT-ONLY probe predicting the class prior, and everything is reported as
   accuracy and log-likelihood ABOVE that floor.

**THE QUESTION THE MAP ANSWERS: where does the evidence sit?** On the anatomy, or on the probe fan,
the border and the shadow regions? Quantified per encoder as the share of the map's mass falling
INSIDE the head mask against outside, on the mask-bearing frames.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
GRID = 7
TARGET = 224
FOLDS = 5
C_GRID = (0.001, 0.01, 0.1, 1.0)
MAX_LOCATIONS = 49


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--export-maps", required=True)
    ap.add_argument("--export-count", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.space import ReleaseSpace
    from representation_analysis.experiments.head_masks import HeadMasks
    from dense_mask_probe import pool_feature_grid, nearest_mask, upsample

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    plane = stored["plane"][keep].astype(int)
    patient = stored["patient"][keep]
    n = int(keep.sum())
    dense = Path(args.dense)

    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as frames_store:
        paths = np.array([str(p) for p in frames_store["path"]])[keep]
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    mask_rows = np.asarray(heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows)
    grid_masks = heads.masks_on_grid(found, mask_rows)

    # Cell-level masks for the inside/outside mass statistic, per mask-bearing frame.
    edges = np.linspace(0, TARGET, GRID + 1).astype(int)
    cell_inside = np.zeros((len(mask_rows), GRID, GRID), dtype=bool)
    targets_224 = np.zeros((len(mask_rows), TARGET, TARGET), dtype=bool)
    for index, row in enumerate(mask_rows):
        at_target = nearest_mask(np.asarray(grid_masks[int(row)]).astype(bool), TARGET)
        targets_224[index] = at_target
        for r in range(GRID):
            for c in range(GRID):
                cell_inside[index, r, c] = bool(
                    at_target[edges[r]:edges[r + 1], edges[c]:edges[c + 1]].mean() >= 0.5)
    print("%d mask-bearing frames; mean inside-cell share %.4f"
          % (len(mask_rows), float(cell_inside.mean())), flush=True)

    dense_rows = np.load(args.rows)
    position_in_dense = {int(row): index for index, row in enumerate(dense_rows.tolist())}
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    folds = list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))
    classes = np.unique(plane)

    # ---- the FLOOR: an intercept-only probe predicting the class prior ----
    #
    # No geometric ceiling exists for a class label, so there is no span to normalise by. The floor
    # is the best a model with no features can do: predict the training prior at every location.
    floor_accuracy, floor_likelihood = [], []
    for train_idx, test_idx in folds:
        counts = np.bincount(plane[train_idx], minlength=len(classes)).astype(float)
        prior = counts / counts.sum()
        floor_accuracy.append(float((plane[test_idx] == int(np.argmax(prior))).mean()))
        floor_likelihood.append(float(np.mean(np.log(np.clip(prior[plane[test_idx]], 1e-12, 1)))))
    record = {"design": __doc__, "grid": GRID, "n_rows": n, "classes": len(classes),
              "floor": {"accuracy": float(np.mean(floor_accuracy)),
                        "log_likelihood": float(np.mean(floor_likelihood)),
                        "definition": "intercept-only probe predicting the training class prior; "
                                      "there is NO geometric ceiling for a class label, so the "
                                      "span normalisation used for the mask grid does NOT apply "
                                      "and no 0-to-1 score is reported"},
              "multiple_instance_caveat":
                  "the label is FRAME-LEVEL and applied to every location, which is naive multiple-"
                  "instance learning. A confident location is not evidence that the plane is "
                  "visible there, only that the location correlates with the frame's label.",
              "encoders": {}}
    print("floor: accuracy %.4f, log-likelihood %.4f"
          % (record["floor"]["accuracy"], record["floor"]["log_likelihood"]), flush=True)

    # Same frame-selection rule as the mask grid: closest to the MEDIAN mask area, distinct
    # subjects, so the two figures show the same frames.
    areas = targets_224.reshape(len(targets_224), -1).sum(axis=1).astype(float)
    median_area = float(np.median(areas))
    order = np.argsort(np.abs(areas - median_area))
    seen, export_mask_positions = set(), []
    for candidate in order:
        subject = str(patient[int(mask_rows[candidate])])
        if subject in seen:
            continue
        seen.add(subject)
        export_mask_positions.append(int(candidate))
        if len(export_mask_positions) >= args.export_count:
            break
    export_rows = [int(mask_rows[p]) for p in export_mask_positions]
    record["exported_frames"] = {"rows": export_rows, "median_area_px": median_area,
                                 "areas_px": [float(areas[p]) for p in export_mask_positions],
                                 "selection_rule": "identical to the mask grid: closest to the "
                                                   "MEDIAN mask area, distinct subjects"}
    print("export frames %s (areas %s)" % (export_rows,
                                           [round(areas[p]) for p in export_mask_positions]),
          flush=True)

    destination = Path(args.export_maps)
    destination.mkdir(parents=True, exist_ok=True)
    mask_position = {int(row): index for index, row in enumerate(mask_rows)}

    for name in ENCODERS:
        block = np.load(dense / ("%s_final.npy" % name), mmap_mode="r")
        chunk = np.asarray(block[np.array([position_in_dense[int(r)] for r in range(n)])],
                           dtype=np.float32)
        del block
        chunk = pool_feature_grid(chunk, GRID, GRID)
        flat = chunk.reshape(-1, chunk.shape[3]).astype(np.float64)
        reduced = builder.build(name, flat).unwhitened
        component = reduced.reshape(n, GRID, GRID, reduced.shape[1])
        del chunk, flat, reduced
        gc.collect()

        width = component.shape[3]
        accuracy, likelihood = [], []
        exported: dict = {}
        mass_inside, mass_outside = [], []
        for fold_index, (train_idx, test_idx) in enumerate(folds):
            train_x = component[train_idx].reshape(-1, width)
            train_y = np.repeat(plane[train_idx], GRID * GRID)
            model = LogisticRegression(C=0.1, max_iter=400, random_state=0,
                                       multi_class="multinomial")
            model.fit(train_x, train_y)
            probabilities = model.predict_proba(
                component[test_idx].reshape(-1, width)).reshape(
                len(test_idx), GRID, GRID, -1)
            true_class = probabilities[np.arange(len(test_idx))[:, None, None],
                                       np.arange(GRID)[None, :, None],
                                       np.arange(GRID)[None, None, :],
                                       plane[test_idx][:, None, None]]
            # Frame-level reading: average the per-location posterior and take the argmax.
            pooled_posterior = probabilities.mean(axis=(1, 2))
            accuracy.append(float((pooled_posterior.argmax(axis=1) == plane[test_idx]).mean()))
            likelihood.append(float(np.mean(np.log(np.clip(
                pooled_posterior[np.arange(len(test_idx)), plane[test_idx]], 1e-12, 1)))))
            # ---- where the mass sits, on the mask-bearing frames in THIS test fold ----
            for position, row in enumerate(test_idx):
                if int(row) not in mask_position:
                    continue
                here = true_class[position]
                inside = cell_inside[mask_position[int(row)]]
                if inside.any() and (~inside).any():
                    mass_inside.append(float(here[inside].mean()))
                    mass_outside.append(float(here[~inside].mean()))
                if int(row) in export_rows:
                    exported[int(row)] = {
                        "map224": upsample(here.astype(np.float64), TARGET).astype(np.float32),
                        "grid": here.astype(np.float32), "fold": fold_index + 1}
            del probabilities, true_class, train_x, train_y
            gc.collect()

        missing = [row for row in export_rows if row not in exported]
        if missing:
            raise SystemExit("REFUSING: %s has no held-out map for rows %s" % (name, missing))
        np.savez_compressed(
            destination / ("%s__plane.npz" % name),
            **{("frame%d_map224" % row): exported[row]["map224"] for row in exported},
            **{("frame%d_grid" % row): exported[row]["grid"] for row in exported},
            rows=np.array(sorted(exported)),
            folds=np.array([exported[row]["fold"] for row in sorted(exported)]))

        inside_mean = float(np.mean(mass_inside)) if mass_inside else float("nan")
        outside_mean = float(np.mean(mass_outside)) if mass_outside else float("nan")
        record["encoders"][name] = {
            "accuracy": float(np.mean(accuracy)),
            "accuracy_per_fold": accuracy,
            "above_floor_accuracy": float(np.mean(accuracy)) - record["floor"]["accuracy"],
            "log_likelihood": float(np.mean(likelihood)),
            "above_floor_log_likelihood": (float(np.mean(likelihood))
                                           - record["floor"]["log_likelihood"]),
            "mass_inside_head": inside_mean, "mass_outside_head": outside_mean,
            "inside_over_outside": (inside_mean / outside_mean
                                    if outside_mean else float("nan")),
            "n_mask_frames_scored": len(mass_inside)}
        entry = record["encoders"][name]
        print("  %-14s acc %.4f (+%.4f over floor)  logL %+.4f (+%.4f)  mass in/out %.4f/%.4f "
              "= %.3fx" % (name, entry["accuracy"], entry["above_floor_accuracy"],
                           entry["log_likelihood"], entry["above_floor_log_likelihood"],
                           inside_mean, outside_mean, entry["inside_over_outside"]), flush=True)
        del component
        gc.collect()

    ratios = [b["inside_over_outside"] for b in record["encoders"].values()
              if np.isfinite(b["inside_over_outside"])]
    record["mass_summary"] = {
        "mean_inside_over_outside": float(np.mean(ratios)),
        "range": [float(np.min(ratios)), float(np.max(ratios))],
        "n_encoders_above_one": int(sum(1 for r in ratios if r > 1.0)),
        "reading": "above 1 means the plane evidence concentrates on the anatomy; below 1 means it "
                   "sits on the probe fan, the border and the shadow regions. The frame-level "
                   "label makes this a statement about where predictive locations are, not about "
                   "where the plane is visible."}
    print("\n  mass inside/outside: mean %.3fx, range [%.3f, %.3f]; %d of %d encoders above 1"
          % (record["mass_summary"]["mean_inside_over_outside"],
             record["mass_summary"]["range"][0], record["mass_summary"]["range"][1],
             record["mass_summary"]["n_encoders_above_one"], len(ratios)))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("CLASSIFICATION_MAPS_DONE")


if __name__ == "__main__":
    main()
