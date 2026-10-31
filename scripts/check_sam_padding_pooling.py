#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does the SAM family's global embedding carry an aspect-ratio cue? CPU, no model is loaded.

**What the extraction code does.** All three SAM-family encoders mean-pool over the WHOLE neck
grid, padding included, with no mask:

* ``SAM`` and ``MedSAM`` go through ``_load_sam``: ``last_hidden_state.mean(dim=(2, 3))`` over
  the 64 x 64 neck map;
* ``UltraSAM`` goes through ``_load_ultrasam``: ``output.mean(dim=(2, 3))``, the same thing.

``SamProcessor`` resizes the longest edge to 1024 and zero-pads the rest of the square, so the
share of cells carrying no image depends on the frame's aspect ratio. Measured on the 2,677 brain
rows: **Aloka 0.375, Voluson E6 0.297, Voluson S10 0.297**. A mean over all cells therefore mixes
in a scanner-dependent fraction of whatever the network produces from zero input, and that is an
acquisition cue with no tissue in it.

**Why this is worth measuring rather than arguing about.** It could be negligible: the padded
cells are not zero in the neck output, and if what they contribute is close to what the content
cells contribute, re-pooling changes little. Or it could be most of the SAM family's scanner
decodability. The two possibilities are distinguished by a number, not by a view about
convolutions, so this computes the global embedding both ways from the SAME dense map and probes
each.

Pooling over content cells only is the comparison, not a proposed fix. If the gap is large the
consequence is a limitation and a decision for Tiago, because the published SAM-family numbers
were computed the first way.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.maps.spatial import DenseMap, PAD_KIND
from representation_analysis.measures import ProbeSuite
from representation_analysis.measures import Resampler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True, help="SAM_neck.npy from R1")
    ap.add_argument("--annotations", default=None,
                    help="the Large-Scale_Fetal_Head_Biometry directory, for the Brain_plane "
                         "column. Without it the sub-plane arms are SKIPPED loudly")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    dense_path = Path(args.dense)
    features = np.load(dense_path, mmap_mode="r")
    geometry = np.load(dense_path.with_suffix(".geometry.npz"), allow_pickle=True)
    rows = geometry["rows"]
    visible = geometry["visible"]
    scanner = scanner_all[rows]
    patient = np.asarray(cohort.patient)[rows]

    grid = (int(features.shape[1]), int(features.shape[2]))
    canvas = 1024
    dense = DenseMap(model="SAM", layer="neck", grid=grid,
                     stride=(canvas / grid[0], canvas / grid[1]), input_side=canvas,
                     transform=PAD_KIND, features=features, visible=visible, canvas=canvas)

    # Both poolings, from the same dense map, so nothing but the cell set differs.
    n_frames = int(features.shape[0])
    all_cells = np.zeros((n_frames, features.shape[3]), dtype=np.float64)
    content_cells = np.zeros_like(all_cells)
    content_share = np.zeros(n_frames)
    for row in range(n_frames):
        block = np.asarray(features[row], dtype=np.float64)
        all_cells[row] = block.reshape(-1, block.shape[-1]).mean(axis=0)
        xs, ys = dense.edges(row)
        lines = int(np.sum(ys[:-1] < 1.0))
        columns = int(np.sum(xs[:-1] < 1.0))
        content_cells[row] = block[:lines, :columns].reshape(-1, block.shape[-1]).mean(axis=0)
        content_share[row] = (lines * columns) / float(grid[0] * grid[1])

    probes = ProbeSuite(config)
    resampler = Resampler(config.probes.jackknife_groups, config.probes.seed)
    classes = config.probes.scanner_classes

    def scanner_accuracy(block, keep):
        """Chance-corrected balanced accuracy for the scanner, through ProbeSuite's own path.

        Out-of-fold predictions then ProbeSuite.balanced_accuracy, rather than a second
        implementation of the fold logic: the patient grouping and the deterministic interleave
        are the things most easily got subtly wrong, and they already exist.
        """
        keep = np.asarray(keep)
        if len(set(scanner[keep].tolist())) < classes:
            return float("nan")
        predicted = probes.out_of_fold(block[keep], scanner[keep], patient[keep],
                                       estimator="linear")
        return config.probes.corrected(
            probes.balanced_accuracy(scanner[keep], predicted), classes)

    out = {}
    for label, block in (("all_cells", all_cells), ("content_cells_only", content_cells)):
        point = scanner_accuracy(block, np.arange(n_frames))
        interval = resampler.over_patients(
            lambda keep, b=block: scanner_accuracy(b, keep), patient)
        out[label] = {"scanner_chance_corrected": point,
                      "interval": interval.as_dict()}
        print("%-20s scanner chance-corrected %+.4f  %s"
              % (label, point, interval.as_dict().get("ci95")), flush=True)

    # The difference, resampled on the SAME patient groups so the two arms are paired rather
    # than compared as two independent estimates.
    def gap(keep):
        return (scanner_accuracy(all_cells, keep)
                - scanner_accuracy(content_cells, keep))

    difference = resampler.over_patients(gap, patient)
    print("difference (all - content) %+.4f  %s"
          % (difference.point, difference.as_dict().get("ci95")), flush=True)

    # Is the padded share on its own a scanner cue? One feature, the same probe. If this alone
    # decodes the scanner then the mechanism is established and not merely plausible.
    share_point = scanner_accuracy(content_share.reshape(-1, 1), np.arange(n_frames))

    # ---- the measures that are NOT at ceiling -----------------------------------------------
    # The scanner probe sits at 0.997 chance-corrected, so it cannot show an effect either way:
    # removing one cue from a representation that already has many cannot lower a number already
    # at 1.0. The sub-plane is the honest test, and leave-one-scanner-out is the honest version
    # of it, because a cue that travels with the scanner should hurt most when the scanner is
    # unseen.
    sub_plane_arms = {}
    if args.annotations:
        from representation_analysis.experiments.frames.head_masks import HeadMasks

        heads = HeadMasks(config, args.annotations)
        metadata = heads.fetal_planes_csv()
        with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                     allow_pickle=True) as stored:
            all_paths = np.array([str(x) for x in stored["path"]])[cohort.keep]
        names = [Path(all_paths[r]).stem for r in rows]
        sub = np.array([metadata.get(n, {}).get("brain_plane", "missing") for n in names])
        keep_sub = np.isin(sub, ["Trans-thalamic", "Trans-cerebellum", "Trans-ventricular"])
        sub_classes = 3

        print("\nsub-plane rows: %d of %d; %s"
              % (int(keep_sub.sum()), len(sub),
                 {k: int((sub[keep_sub] == k).sum()) for k in sorted(set(sub[keep_sub]))}),
              flush=True)

        def sub_accuracy(block, keep):
            keep = np.asarray(keep)
            keep = keep[keep_sub[keep]] if keep.dtype != bool else keep
            if len(set(sub[keep].tolist())) < sub_classes:
                return float("nan")
            predicted = probes.out_of_fold(block[keep], sub[keep], patient[keep],
                                           estimator="linear")
            return config.probes.corrected(
                probes.balanced_accuracy(sub[keep], predicted), sub_classes)

        eligible = np.flatnonzero(keep_sub)
        for label, block in (("all_cells", all_cells), ("content_cells_only", content_cells)):
            point = sub_accuracy(block, eligible)
            band = resampler.over_patients(
                lambda keep, b=block: sub_accuracy(b, keep), patient, rows=eligible)
            sub_plane_arms[label] = {"sub_plane_chance_corrected": point,
                                     "interval": band.as_dict()}
            print("%-20s sub-plane chance-corrected %+.4f  %s"
                  % (label, point, band.as_dict().get("ci95")), flush=True)

        def sub_gap(keep):
            return sub_accuracy(all_cells, keep) - sub_accuracy(content_cells, keep)

        sub_difference = resampler.over_patients(sub_gap, patient, rows=eligible)
        sub_plane_arms["difference_all_minus_content"] = sub_difference.as_dict()
        print("sub-plane difference (all - content) %+.4f  %s"
              % (sub_difference.point, sub_difference.as_dict().get("ci95")), flush=True)

        # Leave-one-scanner-out, through ProbeSuite.scanner_shift, which already returns the
        # per-scanner held-out accuracy, the MATCHED patient-split partner scored on the same
        # rows, and the difference between them. Reimplementing it would be a second version of
        # the one thing here most easily got subtly wrong.
        for label, block in (("all_cells", all_cells), ("content_cells_only", content_cells)):
            shift = probes.scanner_shift(block[eligible], sub[eligible],
                                         scanner[eligible], patient[eligible])
            sub_plane_arms["%s_leave_one_scanner_out" % label] = shift
            print("%-20s leave-one-scanner-out sub-plane: %s"
                  % (label, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in shift.items()
                                        if isinstance(v, (int, float))})[:160]), flush=True)
    else:
        sub_plane_arms = {"skipped": "no --annotations, so the Brain_plane column was not read"}
        print("\nsub-plane arms SKIPPED: no --annotations given", flush=True)

    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "sub_plane": sub_plane_arms,
        "extraction_code": {
            "SAM": "_load_sam: last_hidden_state.mean(dim=(2, 3)) over the whole 64x64 neck",
            "MedSAM": "_load_sam, identically",
            "UltraSAM": "_load_ultrasam: output.mean(dim=(2, 3)), identically",
            "padding_masked": False,
            "verdict": "all three pool over every cell, padding included, with no mask"},
        "n_frames": n_frames,
        "dense_cache": str(dense_path),
        "content_share": {
            "overall": float(content_share.mean()),
            "per_scanner": {s: {"n_frames": int((scanner == s).sum()),
                                "mean_content_share": float(content_share[scanner == s].mean()),
                                "mean_padded_share": float(
                                    1.0 - content_share[scanner == s].mean())}
                            for s in sorted(set(scanner.tolist()))}},
        "scanner_decodability": out,
        "difference_all_minus_content": difference.as_dict(),
        "padded_share_alone_as_a_probe": {
            "scanner_chance_corrected": share_point,
            "n_features": 1,
            "reading": "the padded share is a single number per frame. If it decodes the scanner "
                       "above chance on its own, then including padding in the mean puts a "
                       "measurable acquisition cue into the global embedding, and the mechanism "
                       "is established rather than hypothesised."},
        "scope": (
            "Measured on the 2,677 brain rows, not the full 12,058-frame cohort, because that is "
            "the dense map R1 produced. The padded share is a property of the frame's aspect "
            "ratio and not of its plane, so the mechanism carries over, but the magnitude on the "
            "whole cohort is not measured here."),
        "what_this_is_not": (
            "Content-only pooling is the COMPARISON, not a proposed fix. The published "
            "SAM-family numbers were computed with padding included, so a large gap is a "
            "limitation to state and a decision for Tiago, not something to quietly re-pool."),
    }
    outfile = Path(args.out)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    outfile.write_text(json.dumps(report, indent=1, default=str))

    print("\npadded share per scanner: %s"
          % {k: round(v["mean_padded_share"], 4)
             for k, v in report["content_share"]["per_scanner"].items()})
    print("padded share alone decodes the scanner at %+.4f chance-corrected" % share_point)
    print("wrote %s" % outfile)


if __name__ == "__main__":
    main()
