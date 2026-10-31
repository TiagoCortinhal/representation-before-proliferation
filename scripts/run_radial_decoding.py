#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R4: scanner and brain sub-plane decodability at each distance from the fetal head.

Run, one model per array task::

    PYTHONPATH=src:scripts python scripts/run_radial_decoding.py \\
        --samples out/<commit>/results/samples.npz \\
        --dense-dir .../data_repr_before_prolif/task2_dense \\
        --model SAM_neck \\
        --rows .../block_m_rows_both_windows.npy \\
        --commit <hash> \\
        --out out/<commit>/reports/radial_decoding/SAM_neck.json

One model per task because the models are independent here -- each one's bin means depend on its
own token grid and on nothing else -- and because the dense caches are between 0.5 and 5.6 GB, so
eleven of them in one process is a memory bill for no gain. The combine step reads the eleven
JSONs and is a different script.

The two expensive loops are separated on purpose. Building the bin means is one sequential pass
over the dense cache, bounded by disk; fitting the probes is bounded by CPU and is where the
twenty jackknife deletions land. The means are written out beside the report so that a reprobe --
a different penalty, a different reduction, an extra target -- never has to touch the 5.6 GB again.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True, help="npz written by run_radial_sample.py")
    ap.add_argument("--dense-dir", required=True, help="directory of the R1 dense maps")
    ap.add_argument("--model", required=True, help="dense map stem, e.g. SAM_neck")
    ap.add_argument("--rows", required=True, help="the shared row set the samples were built on")
    ap.add_argument("--components", default="default",
                    help="probe width: 'default' is the released full-width probe with "
                         "no PCA; an integer runs the reduced ablation (150 = the CKA/RSA "
                         "space)")
    ap.add_argument("--class-weight", default="none", choices=("none", "balanced"),
                    help="class_weight for the multinomial probe. 'none' is the released "
                         "setting and what every number in the pack so far used; 'balanced' "
                         "reweights each class by its inverse frequency, which is the check on "
                         "whether a weak arm is reading the class prior rather than the "
                         "representation. Recorded in the report either way.")
    ap.add_argument("--commit", default="")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test only: keep an even stride of this many frames. The stride "
                         "spreads the kept frames over all three scanners, which a head of the "
                         "array would not, so a smoke run still exercises every probe branch.")
    ap.add_argument("--means-out", default="", help="npz of the per-frame per-bin means")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.experiments.maps import radial, radial_decoding
    from representation_analysis.experiments.frames.head_masks import png_size
    from representation_analysis.resampling import Resampler

    started = time.time()
    config = Config()
    config.apply_threads()
    width_setting = ("default" if args.components == "default"
                     else (None if str(args.components).lower() == "none"
                           else int(args.components)))

    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        cohort_paths = np.array([str(p) for p in stored["path"]])[cohort.keep]

    # The sub-plane sits in the label file's ``brain`` codes, which index
    # cohorts.brain_subplanes.SUBPLANES with -1 for a frame outside the three. Every one of the
    # shared rows carries one of the three, which is asserted rather than assumed: a row set that
    # quietly acquired an "other" frame would give the probe a fourth class and a chance of 1/3.
    from representation_analysis.cohorts.brain_subplanes import SUBPLANES
    with np.load(config.paths.data / "fp_emb" / "fp_labels.npz", allow_pickle=True) as stored:
        brain_codes = np.asarray(stored["brain"])[cohort.keep]

    rows = np.load(args.rows)
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    sample_rows = samples["row"].reshape(-1, per_frame)
    if not (sample_rows == sample_rows[:, :1]).all():
        raise ValueError("the sample file does not hold %d consecutive points per frame; it was "
                         "written by a different sampler and the reshape would mix frames"
                         % per_frame)
    frame_rows = sample_rows[:, 0]
    xs_all = samples["x"].reshape(-1, per_frame)
    ys_all = samples["y"].reshape(-1, per_frame)
    bins_all = samples["bin"].reshape(-1, per_frame)
    text_all = samples["inside_text"].reshape(-1, per_frame)

    missing = np.setdiff1d(frame_rows, rows)
    if missing.size:
        raise ValueError("%d sampled frames are not in the row set %s"
                         % (missing.size, args.rows))

    if args.limit and args.limit < len(frame_rows):
        step = len(frame_rows) / float(args.limit)
        pick = np.floor(np.arange(args.limit) * step).astype(np.int64)
        frame_rows, xs_all, ys_all = frame_rows[pick], xs_all[pick], ys_all[pick]
        bins_all, text_all = bins_all[pick], text_all[pick]
        print("SMOKE: %d of %d frames, even stride" % (len(frame_rows), len(sample_rows)),
              flush=True)

    stem = args.model
    dense_dir = Path(args.dense_dir)
    provenance = json.loads((dense_dir / ("%s.provenance.json" % stem)).read_text())
    geometry = radial_decoding.token_geometry(provenance)
    with np.load(dense_dir / ("%s.geometry.npz" % stem), allow_pickle=True) as stored:
        dense_rows = stored["rows"]
        dense_paths = np.array([str(p) for p in stored["paths"]])
        dense_visible = stored["visible"]
    features = np.load(dense_dir / ("%s.npy" % stem), mmap_mode="r")

    # Keyed by path, not by position: the dense maps were built on the 2,677 masked rows and this
    # runs on the 2,563 shared ones, and the R1 provenance says in as many words that a later
    # restriction is done by path. A positional join would silently be off by the 114 rows the two
    # sets differ by.
    index_of_path = {path: position for position, path in enumerate(dense_paths.tolist())}
    dense_index = np.array([index_of_path.get(cohort_paths[row], -1) for row in frame_rows])
    if (dense_index < 0).any():
        raise ValueError("%d sampled frames have no dense map in %s"
                         % (int((dense_index < 0).sum()), stem))
    if not (dense_rows[dense_index] == frame_rows).all():
        raise ValueError("the dense cache's own row record disagrees with the path join for %s; "
                         "one of the two is stale and neither may be guessed at" % stem)

    labels = radial.bin_labels()
    n_categories = len(labels)
    width_features = int(features.shape[-1])
    grid_cells = geometry["grid"][0] * geometry["grid"][1]

    means = np.full((len(frame_rows), n_categories, width_features), np.nan, dtype=np.float32)
    counts = np.zeros((len(frame_rows), n_categories), dtype=np.int64)
    excluded_points = np.zeros(len(frame_rows), dtype=np.int64)
    total_points = 0

    for position, row in enumerate(frame_rows.tolist()):
        frame_width, frame_height = png_size(config.paths.local_frame(cohort_paths[row]))
        flat_cell, outside = radial_decoding.token_index(
            geometry, dense_visible[dense_index[position]],
            xs_all[position], ys_all[position], frame_width, frame_height)
        usable = ~text_all[position] & ~outside
        excluded_points[position] = int(outside.sum())
        total_points += int(outside.size)
        tokens = np.asarray(features[dense_index[position]]).reshape(grid_cells, width_features)
        frame_means, frame_counts = radial_decoding.category_means(
            tokens, flat_cell, bins_all[position], usable, n_categories)
        means[position] = frame_means.astype(np.float32)
        counts[position] = frame_counts
        if position % 250 == 0:
            print("  means %d/%d  %.1fs" % (position, len(frame_rows), time.time() - started),
                  flush=True)

    scanner = scanner_all[frame_rows]
    patient = cohort.patient[frame_rows]
    subplane_names = np.array(list(SUBPLANES) + ["other"])
    codes = brain_codes[frame_rows]
    subplane = subplane_names[np.where(codes >= 0, codes, len(SUBPLANES))]
    if (subplane == "other").any():
        raise ValueError("%d shared rows carry no brain sub-plane; the probe's chance of 1/3 "
                         "would be wrong for them" % int((subplane == "other").sum()))

    frames_per_bin = {label: {} for label in labels}
    for machine in sorted(set(scanner.tolist())):
        seen = scanner == machine
        for position, label in enumerate(labels):
            frames_per_bin[label][machine] = int(((counts[:, position] > 0) & seen).sum())

    if args.means_out:
        out_means = Path(args.means_out)
        out_means.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_means, means=means, counts=counts, row=frame_rows,
                            labels=np.array(labels), scanner=scanner, subplane=subplane,
                            patient=patient)
        print("wrote %s" % out_means, flush=True)

    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    per_bin = {}
    # Out-of-fold outputs of the point estimate, one row per bin and one column per frame, in the
    # frame order of `frame_rows`. Written to an npz beside the report so a figure can compute a
    # per-scanner value from the predictions the folds ALREADY made, with no new fits.
    n_frames_total = len(frame_rows)
    predicted_store = {target: np.full((n_categories, n_frames_total), "", dtype=object)
                       for target in ("scanner", "subplane")}
    probability_store = {target: np.full((n_categories, n_frames_total), np.nan)
                         for target in ("scanner", "subplane")}
    covered_store = {target: np.zeros((n_categories, n_frames_total), dtype=bool)
                     for target in ("scanner", "subplane")}

    for position, label in enumerate(labels):
        present = counts[:, position] > 0
        print("probing %-14s  %d frames  %.1fs"
              % (label, int(present.sum()), time.time() - started), flush=True)
        if not present.any():
            per_bin[label] = {"n_frames": 0, "measured": False,
                              "why": "no frame has a usable point in this category"}
            continue
        block = radial_decoding.probe_bin(
            means[present, position].astype(np.float64), scanner[present], subplane[present],
            patient[present], config, resampler, components=width_setting,
            class_weight=(None if args.class_weight == "none" else args.class_weight))
        for target, got in radial_decoding.take_per_frame(block).items():
            if target not in predicted_store or got.get("predicted") is None:
                continue
            where = np.flatnonzero(present)
            predicted_store[target][position, where] = got["predicted"].astype(object)
            probability_store[target][position, where] = got["probability_of_true"]
            covered_store[target][position, where] = got["covered"]
        per_bin[label] = block

    report = {
        "design": __doc__,
        "commit": args.commit,
        "provenance": config.provenance(),
        "class_weight": (None if args.class_weight == "none" else args.class_weight),
        "model": stem,
        "model_record": {key: provenance.get(key) for key in
                         ("model", "label", "untrained", "seed", "stage",
                          "architecture_fingerprint", "commit")},
        "token_geometry": geometry,
        "n_frames": int(len(frame_rows)),
        "n_patients": int(np.unique(patient).size),
        "classes": {"scanner": radial_decoding.SCANNER_CLASSES,
                    "subplane": radial_decoding.SUBPLANE_CLASSES,
                    "subplane_names": list(SUBPLANES)},
        "outside_frame_content": {
            "share_of_points": float(excluded_points.sum() / total_points) if total_points else 0.0,
            "per_scanner": {
                machine: float(excluded_points[scanner == machine].sum()
                               / max(1, int((scanner == machine).sum()) * per_frame))
                for machine in sorted(set(scanner.tolist()))},
            "why": ("points this model's input holds no real image pixel for, excluded for this "
                    "model only. SAM pads a non-square frame, and the padded share depends on the "
                    "aspect ratio, which differs by scanner, so the exclusion is "
                    "scanner-correlated and has to be quoted per scanner wherever SAM is drawn.")},
        "support": radial_decoding.support_flags(labels, frames_per_bin),
        "frames_per_bin": frames_per_bin,
        "per_bin": per_bin,
        "reduction_caveat": (
            "The 50-component reduction is fitted on every row of a bin, held-out rows included. "
            "It is unsupervised, so no label crosses the fold boundary, but the probe is fitted in "
            "axes the held-out rows helped choose. The effect is identical across encoders, "
            "untrained counterparts and pixels, so the comparison is unaffected and only the "
            "absolute level is very slightly optimistic."),
        "limitation": (
            "The normalised radius removes head SIZE from the coordinate, not sampling density, "
            "and the profile shows where a signal is EXPRESSED in the token map, not where it "
            "comes from: patch tokens have already seen the whole image. The causal test is the "
            "head-only control of Task 1."),
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))

    folds_out = out.with_name(out.stem + "_oof.npz")
    np.savez_compressed(
        folds_out, labels=np.array(labels), row=frame_rows, scanner=scanner,
        subplane=subplane, patient=patient,
        scanner_predicted=predicted_store["scanner"].astype(str),
        scanner_probability=probability_store["scanner"],
        scanner_covered=covered_store["scanner"],
        subplane_predicted=predicted_store["subplane"].astype(str),
        subplane_probability=probability_store["subplane"],
        subplane_covered=covered_store["subplane"])
    print("wrote %s" % folds_out, flush=True)

    print("\n%-16s %8s %10s %10s %10s" % ("bin", "frames", "scanner", "balanced", "subplane"),
          flush=True)
    for label in labels:
        cell = per_bin[label]
        if not cell.get("measured"):
            print("%-16s %8d  not measured" % (label, cell.get("n_frames", 0)), flush=True)
            continue
        balanced = cell.get("scanner_balanced")
        mark = ""
        if report["support"][label]["greyed"]:
            mark = "  GREYED"
        elif report["support"][label]["reduced_support"]:
            mark = "  reduced support"
        print("%-16s %8d %10.3f %10s %10.3f%s"
              % (label, cell["n_frames"], cell["scanner"]["point"],
                 ("%.3f" % balanced["point"]) if balanced else "n/a",
                 cell["subplane"]["point"], mark), flush=True)
    print("\nwrote %s in %.1fs" % (out, time.time() - started), flush=True)


if __name__ == "__main__":
    main()
