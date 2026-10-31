#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R4-2D: decodability per HEAD-COORDINATE cell rather than per radius ring. One model per task.

Run::

    PYTHONPATH=src:scripts python scripts/run_radial_decoding_2d.py \\
        --samples out/<commit>/results/samples.npz \\
        --sample-report out/<commit>/reports/sample.json \\
        --dense-dir .../task2_dense --model SAM_neck \\
        --rows .../block_m_rows_both_windows.npy \\
        --commit <hash> --out out/<commit>/reports/radial_2d/SAM_neck.json

R4 answers "how far from the head centre"; this answers "where relative to the head", which is
the question the on-frame figure is actually asking. A ring map is concentric by construction and
can only ever show the shape of the head; a 2D map can show that the skull matters on one side
and not the other, or that a signal sits towards the transducer, and if it comes out concentric
anyway then that is a result rather than a property of the axes.

**Coordinates are the symmetric square root of the mask covariance**, so the fitted ellipse
becomes the unit circle, ``|u|`` is exactly the ring radius, and image-up stays up with no
transducer direction to look up. See :func:`radial_decoding.head_coordinates`.

**Folded left-right**, per the spec: a cell holds a location and its mirror. Left and right have
no anatomical anchor in a 2D sub-plane, so without the fold a one-sided structure averages itself
away.

**Point estimates only, no jackknife.** Deliberate and it is what makes this affordable: the grid
is roughly 160 populated cells against twelve rings, and with the reduction now refitted inside
every fold, twenty delete-a-group replicates per cell would be about a day per arm. The rings in
R4 carry the intervals; this carries the spatial pattern. Nothing here should be quoted as a
measurement with an uncertainty, and the report says so in its own `interval` field.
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
    ap.add_argument("--samples", required=True)
    ap.add_argument("--sample-report", required=True,
                    help="R2 sample.json, for ellipse_per_row")
    ap.add_argument("--dense-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cell", type=float, default=None)
    ap.add_argument("--min-frames-per-scanner", type=int, default=None,
                    help="default is radial.MIN_FRAMES_PER_BIN")
    ap.add_argument("--limit", type=int, default=0, help="smoke test only")
    ap.add_argument("--components", default="default",
                    help="probe width: 'default' is the released full-width probe with "
                         "no PCA; an integer runs the reduced ablation (150 = the CKA/RSA "
                         "space)")
    ap.add_argument("--commit", default="")
    ap.add_argument("--means-out", default="")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse()

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.maps import radial, radial_decoding
    from representation_analysis.experiments.frames.head_masks import png_size
    from representation_analysis.measures import ProbeSuite
    from representation_analysis.cohorts.brain_subplanes import SUBPLANES

    started = time.time()
    config = Config()
    config.apply_threads()
    suite = ProbeSuite(config)
    width_setting = (radial_decoding.PROBE_WIDTH if args.components == "default"
                     else (None if str(args.components).lower() == "none"
                           else int(args.components)))
    cell_side = float(args.cell or radial_decoding.CELL)
    floor_frames = int(args.min_frames_per_scanner or radial.MIN_FRAMES_PER_BIN)

    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        cohort_paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    with np.load(config.paths.data / "fp_emb" / "fp_labels.npz", allow_pickle=True) as stored:
        brain_codes = np.asarray(stored["brain"])[cohort.keep]
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    ellipses = json.loads(Path(args.sample_report).read_text())["ellipse_per_row"]

    samples = np.load(args.samples)
    side = int(samples["side"])
    per_frame = side * side
    frame_rows = samples["row"].reshape(-1, per_frame)[:, 0]
    xs_all = samples["x"].reshape(-1, per_frame)
    ys_all = samples["y"].reshape(-1, per_frame)
    cone_all = samples["inside_cone"].reshape(-1, per_frame)
    text_all = samples["inside_text"].reshape(-1, per_frame)

    if args.limit and args.limit < len(frame_rows):
        step = len(frame_rows) / float(args.limit)
        pick = np.floor(np.arange(args.limit) * step).astype(np.int64)
        frame_rows, xs_all, ys_all = frame_rows[pick], xs_all[pick], ys_all[pick]
        cone_all, text_all = cone_all[pick], text_all[pick]
        print("SMOKE: %d frames" % len(frame_rows), flush=True)

    stem = args.model
    dense_dir = Path(args.dense_dir)
    provenance = json.loads((dense_dir / ("%s.provenance.json" % stem)).read_text())
    geometry = radial_decoding.token_geometry(provenance)
    with np.load(dense_dir / ("%s.geometry.npz" % stem), allow_pickle=True) as stored:
        dense_rows = stored["rows"]
        dense_paths = np.array([str(p) for p in stored["paths"]])
        dense_visible = stored["visible"]
    features = np.load(dense_dir / ("%s.npy" % stem), mmap_mode="r")

    index_of_path = {path: position for position, path in enumerate(dense_paths.tolist())}
    dense_index = np.array([index_of_path.get(cohort_paths[row], -1) for row in frame_rows])
    if (dense_index < 0).any():
        raise ValueError("%d sampled frames have no dense map in %s"
                         % (int((dense_index < 0).sum()), stem))
    if not (dense_rows[dense_index] == frame_rows).all():
        raise ValueError("the dense cache's row record disagrees with the path join for %s" % stem)

    probe_cells, n_cells, shape, _ = radial_decoding.cell_index(
        np.zeros(1), np.zeros(1), cell_side)
    width_features = int(features.shape[-1])
    grid_cells = geometry["grid"][0] * geometry["grid"][1]

    means = np.full((len(frame_rows), n_cells, width_features), np.nan, dtype=np.float32)
    counts = np.zeros((len(frame_rows), n_cells), dtype=np.int64)

    for position, row in enumerate(frame_rows.tolist()):
        ellipse = ellipses[str(row)] if str(row) in ellipses else ellipses[row]
        frame_width, frame_height = png_size(config.paths.local_frame(cohort_paths[row]))
        u_x, u_y = radial_decoding.head_coordinates(ellipse, xs_all[position], ys_all[position])
        assigned, _, _, beyond = radial_decoding.cell_index(u_x, u_y, cell_side)
        flat_cell, outside = radial_decoding.token_index(
            geometry, dense_visible[dense_index[position]],
            xs_all[position], ys_all[position], frame_width, frame_height)
        usable = cone_all[position] & ~text_all[position] & ~outside & ~beyond
        tokens = np.asarray(features[dense_index[position]]).reshape(grid_cells, width_features)
        for cell in np.unique(assigned[usable]):
            picked = usable & (assigned == cell)
            counts[position, cell] = int(picked.sum())
            means[position, cell] = tokens[flat_cell[picked]].astype(np.float64).mean(axis=0)
        if position % 250 == 0:
            print("  means %d/%d  %.1fs" % (position, len(frame_rows), time.time() - started),
                  flush=True)

    scanner = scanner_all[frame_rows]
    patient = cohort.patient[frame_rows]
    names = np.array(list(SUBPLANES) + ["other"])
    codes = brain_codes[frame_rows]
    subplane = names[np.where(codes >= 0, codes, len(SUBPLANES))]

    if args.means_out:
        target = Path(args.means_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, means=means, counts=counts, row=frame_rows,
                            scanner=scanner, subplane=subplane, patient=patient,
                            shape=np.array(shape), cell=np.float64(cell_side))

    machines = sorted(set(scanner.tolist()))
    per_cell = {}
    measured = 0
    # Out-of-fold outputs of each cell's probe, so a per-scanner value can be computed from
    # predictions the folds already made rather than from new fits.
    n_total = len(frame_rows)
    predicted_store = {t: np.full((n_cells, n_total), "", dtype=object)
                       for t in ("scanner", "subplane")}
    probability_store = {t: np.full((n_cells, n_total), np.nan) for t in ("scanner", "subplane")}
    covered_store = {t: np.zeros((n_cells, n_total), dtype=bool)
                     for t in ("scanner", "subplane")}
    for cell in range(n_cells):
        present = counts[:, cell] > 0
        frames_per_scanner = {m: int((present & (scanner == m)).sum()) for m in machines}
        smallest = min(frames_per_scanner.values()) if frames_per_scanner else 0
        entry = {"n_frames": int(present.sum()), "frames_per_scanner": frames_per_scanner,
                 "min_frames_any_scanner": smallest,
                 "row": cell // shape[1], "column": cell % shape[1]}
        if smallest < floor_frames or present.sum() < radial_decoding.MIN_FRAMES_FOR_PROBE:
            entry["measured"] = False
            entry["why"] = ("below %d frames for at least one scanner" % floor_frames
                            if smallest < floor_frames else "too few frames for folds")
            per_cell[str(cell)] = entry
            continue
        rows = means[present, cell].astype(np.float64)
        scanner_value, widths, scanner_frames = radial_decoding.probe_once(
            rows, scanner[present], patient[present], radial_decoding.SCANNER_CLASSES,
            suite, width_setting)
        subplane_value, _, subplane_frames = radial_decoding.probe_once(
            rows, subplane[present], patient[present], radial_decoding.SUBPLANE_CLASSES,
            suite, width_setting)
        where = np.flatnonzero(present)
        for target, got in (("scanner", scanner_frames), ("subplane", subplane_frames)):
            if got.get("predicted") is None:
                continue
            predicted_store[target][cell, where] = got["predicted"].astype(object)
            probability_store[target][cell, where] = got["probability_of_true"]
            covered_store[target][cell, where] = got["covered"]
        entry.update({"measured": True, "scanner": scanner_value, "subplane": subplane_value,
                      "components_per_fold": widths})
        per_cell[str(cell)] = entry
        measured += 1
        if measured % 20 == 0:
            print("  probed %d cells  %.1fs" % (measured, time.time() - started), flush=True)

    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "model": stem,
        "model_record": {key: provenance.get(key) for key in
                         ("model", "label", "untrained", "seed", "stage", "commit")},
        "token_geometry": geometry,
        "grid": {"cell": cell_side, "extent": radial_decoding.EXTENT, "shape": list(shape),
                 "n_cells": int(n_cells), "folded": "left-right, |u_x|",
                 "mapping": "symmetric square root of the mask covariance; image-up stays up"},
        "n_frames": int(len(frame_rows)), "n_patients": int(np.unique(patient).size),
        "n_cells_measured": measured,
        "greyed_rule": ("a cell with fewer than %d FRAMES for any scanner is not measured"
                        % floor_frames),
        "interval": ("NONE. Point estimates only: with the reduction refitted inside every fold, "
                     "twenty jackknife replicates per cell over this grid is about a day per "
                     "arm. The R4 ring report carries the intervals; nothing here should be "
                     "quoted as a measurement with an uncertainty."),
        "per_cell": per_cell,
        "seconds": round(time.time() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    folds_out = out.with_name(out.stem + "_oof.npz")
    np.savez_compressed(
        folds_out, row=frame_rows, scanner=scanner, subplane=subplane, patient=patient,
        shape=np.array(shape), cell=np.float64(cell_side),
        scanner_predicted=predicted_store["scanner"].astype(str),
        scanner_probability=probability_store["scanner"],
        scanner_covered=covered_store["scanner"],
        subplane_predicted=predicted_store["subplane"].astype(str),
        subplane_probability=probability_store["subplane"],
        subplane_covered=covered_store["subplane"])
    print("wrote %s" % folds_out, flush=True)
    print("\n%s: %d of %d cells measured, %d frames, %.1fs"
          % (stem, measured, n_cells, len(frame_rows), time.time() - started), flush=True)
    print("wrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
