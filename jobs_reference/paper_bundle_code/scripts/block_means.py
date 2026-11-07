#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The heatmap's calibration: how much the panel agrees with itself, against a process we KNOW is
shared.

**Why this is the caption's lead and not the clustering.** We assert that the panel's agreement is
real without giving a reader any scale for it. The autoencoder rungs supply that scale: eight
models trained with ONE objective on ONE corpus, differing only in bottleneck width. Whatever
shared-process convergence looks like, it looks like that. If the sixteen foundation models sit
well below the rungs' block mean, the number says what the paper says -- proliferation without
convergence -- and it says it on a scale the reader can see rather than on an assertion.

**Three blocks, in SIMILARITY, because that is what the heatmap draws.** Panel-with-panel (120
pairs), rung-with-rung (28 pairs), and the cross block (128 pairs) which is neither and is reported
so the reader can see the gap is not an artefact of comparing two within-blocks only.

**The interval is a PATIENT bootstrap, not an interval over pairs.** A block mean over 120 pairs
looks like it has 120 observations behind it; it does not. The pairs share encoders -- every pair
involving DINOv2 moves together -- and they are all computed from the same frames. Resampling
patients and recomputing the whole 24 x 24 matrix is the only interval that answers "would another
cohort show this gap". An interval over pairs would be far too narrow and would be quoted as
though it were not.

**Homogeneity is reported beside the mean**, because the caption claims the blocks carry it: a
block mean of 0.85 made of values from 0.5 to 0.99 is a different statement from one made of
values from 0.82 to 0.88. The within-block spread is given as the sd over pairs and as the range.

The reduction is fitted once and held fixed across replicates, exactly as in the ellipse bootstrap,
so these intervals are "given the 150-component reduction" and the caption must say so.
"""

from __future__ import annotations

import gc
import argparse
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--replicates", type=int, default=200)
    ap.add_argument("--max-rows", type=int, default=4878)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.space import ReleaseSpace
    from dense_mask_probe import pool_feature_grid

    config = Config()
    config.apply_threads()
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = np.array([str(p) for p in stored["patient"][keep]])
    rows = np.arange(int(keep.sum()))[:args.max_rows]
    patient = patient[rows]

    meta = json.loads(Path(args.mds).read_text())["meta"]
    labels = [l for l in json.loads(Path(args.mds).read_text())["labels"]
              if meta[l]["population"] in ("panel", "autoencoder")]
    rungs = [l for l in labels if meta[l]["population"] == "autoencoder"]
    order = list(labels)

    views = {}
    for name in PANEL:
        block = np.load(Path(args.dense) / ("%s_final.npy" % name), mmap_mode="r")
        chunk = np.asarray(block[rows], dtype=np.float32)
        del block
        pooled = pool_feature_grid(chunk, 1, 1).reshape(len(rows), -1).astype(np.float64)
        del chunk
        views[name] = builder.build(name, pooled).unwhitened
        del pooled
        gc.collect()
    for name in rungs:
        block = np.load(Path(args.ladder) / ("E_%s.npy" % name))[rows].astype(np.float64)
        views[name] = builder.build(name, block).unwhitened
        del block
        gc.collect()
    print("%d models reduced, %d rows, %d patients"
          % (len(order), len(rows), len(set(patient))), flush=True)

    def similarity_matrix(selected: np.ndarray) -> np.ndarray:
        """Full Procrustes SIMILARITY matrix via one stacked Gram."""
        blocks, norms, offsets, cursor = [], [], [], 0
        for name in order:
            centred = views[name][selected]
            centred = centred - centred.mean(0, keepdims=True)
            blocks.append(centred)
            norms.append(float(np.linalg.norm(centred)))
            offsets.append((cursor, cursor + centred.shape[1]))
            cursor += centred.shape[1]
        stacked = np.concatenate(blocks, axis=1)
        gram = stacked.T @ stacked
        del blocks, stacked
        matrix = np.eye(len(order))
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                a0, a1 = offsets[i]
                b0, b1 = offsets[j]
                nuclear = float(np.linalg.svd(gram[a0:a1, b0:b1], compute_uv=False).sum())
                scale = norms[i] * norms[j]
                matrix[i, j] = matrix[j, i] = (nuclear / scale) if scale > 0 else np.nan
        del gram
        return matrix

    panel_rows = np.array([order.index(n) for n in PANEL])
    rung_rows = np.array([order.index(n) for n in rungs])

    def blocks_of(matrix: np.ndarray) -> dict:
        def within(index):
            sub = matrix[np.ix_(index, index)]
            return sub[np.triu_indices(len(index), 1)]
        cross = matrix[np.ix_(panel_rows, rung_rows)].ravel()
        return {"panel": within(panel_rows), "rungs": within(rung_rows), "cross": cross}

    observed = blocks_of(similarity_matrix(np.arange(len(rows))))
    subjects = np.array(sorted(set(patient)))
    index_of = {s: np.flatnonzero(patient == s) for s in subjects}
    rng = np.random.default_rng(args.seed)
    draws = {name: [] for name in observed}
    for replicate in range(args.replicates):
        picked = rng.choice(subjects, len(subjects), replace=True)
        selected = np.concatenate([index_of[s] for s in picked])
        parts = blocks_of(similarity_matrix(selected))
        for name, values in parts.items():
            draws[name].append(float(np.nanmean(values)))
        if (replicate + 1) % 25 == 0:
            print("  %d/%d replicates" % (replicate + 1, args.replicates), flush=True)
        gc.collect()

    record = {"design": __doc__, "n_replicates": args.replicates, "n_rows": int(len(rows)),
              "n_patients": int(len(subjects)),
              "interval": "patient bootstrap over the whole 24 x 24 matrix, NOT an interval over "
                          "pairs -- pairs share encoders and frames and are not independent",
              "given": "the 150-component reduction, fitted once and held fixed",
              "blocks": {}}
    print("\n%-8s %6s %8s %22s %10s %18s"
          % ("block", "pairs", "mean", "95% CI (patient boot)", "sd(pairs)", "range"))
    for name, values in observed.items():
        sample = np.array(draws[name])
        record["blocks"][name] = {
            "n_pairs": int(values.size), "mean": float(np.nanmean(values)),
            "ci95": [float(np.percentile(sample, 2.5)), float(np.percentile(sample, 97.5))],
            "sd_over_pairs": float(np.nanstd(values, ddof=1)),
            "min": float(np.nanmin(values)), "max": float(np.nanmax(values))}
        entry = record["blocks"][name]
        print("%-8s %6d %8.4f   [%.4f, %.4f] %10.4f  [%.3f, %.3f]"
              % (name, entry["n_pairs"], entry["mean"], entry["ci95"][0], entry["ci95"][1],
                 entry["sd_over_pairs"], entry["min"], entry["max"]))

    gap = np.array(draws["rungs"]) - np.array(draws["panel"])
    record["rungs_minus_panel"] = {
        "observed": float(record["blocks"]["rungs"]["mean"]
                          - record["blocks"]["panel"]["mean"]),
        "ci95": [float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))],
        "excludes_zero": bool(np.percentile(gap, 2.5) > 0)}
    print("\n  rungs minus panel: %+.4f  [%+.4f, %+.4f]%s"
          % (record["rungs_minus_panel"]["observed"],
             record["rungs_minus_panel"]["ci95"][0], record["rungs_minus_panel"]["ci95"][1],
             "  excludes zero" if record["rungs_minus_panel"]["excludes_zero"] else ""))

    record["verdict"] = (
        "a shared process -- one objective, one corpus, eight bottleneck widths -- produces "
        "within-block agreement of %.3f [%.3f, %.3f]. The sixteen foundation models reach %.3f "
        "[%.3f, %.3f], a gap of %+.3f [%+.3f, %+.3f]. %s"
        % (record["blocks"]["rungs"]["mean"], record["blocks"]["rungs"]["ci95"][0],
           record["blocks"]["rungs"]["ci95"][1],
           record["blocks"]["panel"]["mean"], record["blocks"]["panel"]["ci95"][0],
           record["blocks"]["panel"]["ci95"][1],
           record["rungs_minus_panel"]["observed"],
           record["rungs_minus_panel"]["ci95"][0], record["rungs_minus_panel"]["ci95"][1],
           "The panel sits well below the shared-process scale, which is the calibration the "
           "caption needs."
           if record["rungs_minus_panel"]["excludes_zero"] else
           "The gap does not exclude zero, so the calibration does NOT support the claim and the "
           "caption must not lead with it."))
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("BLOCK_MEANS_DONE")


if __name__ == "__main__":
    main()
