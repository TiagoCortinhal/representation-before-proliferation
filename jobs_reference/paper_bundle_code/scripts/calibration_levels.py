#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The heatmap's calibration as THREE LEVELS of relatedness, on two measures.

The two-block version was wrong and the reason is measured: the autoencoder rungs put **0.996 of
their variance on one direction**, so eight models differing in a single scalar cannot stand for
"shared process". They are near-identity. Using them as the reference would have calibrated the
panel against architectural sameness and called the result convergence.

**Three levels, all already cells in this matrix.**

``near_identity``   the eight autoencoder rungs. ONE architecture, ONE objective, ONE corpus, one
                    differing scalar. A CEILING, labelled as such.
``shared_lineage``  the SAM family (SAM, MedSAM, UltraSAM -- shared base weights, different
                    fine-tuning) and the DINOv2 pair (same method, two sizes). The same process with
                    genuinely different training, which is the honest reference.
``unrelated``       the cross-architecture panel, which is what we observe.
``cross``           panel against rungs: neither within-block, reported so the gap cannot be an
                    artefact of comparing two within-blocks only.

**A caution on `shared_lineage` that the number cannot carry by itself.** It is FOUR PAIRS: three
inside the SAM family and one DINOv2 pair. Four pairs over sixteen encoders is a thin reference, the
patient bootstrap will be wide, and the within-level spread is close to meaningless at that count.
Worse, the two sub-levels are different KINDS of relatedness -- a fine-tune of shared weights is not
the same relation as two sizes of one method -- so they are reported separately as well as pooled,
and the caption must not present four pairs as though it were a population.

**Both measures, so the internal scale can be read against the published one.** The same-recipe band
in the literature is 0.245 to 0.603 on mutual k-NN and our cross-architecture value is 0.124. That
comparison is only possible on mutual k-NN, so every level is reported on mutual k-NN as well as on
Procrustes similarity.

**The interval is a PATIENT bootstrap over the whole matrix.** A level mean over 120 pairs looks
like 120 observations and is not: the pairs share encoders -- every pair involving DINOv2 moves
together -- and all come from one frame set. A pair-level interval would be the 49-correlated-cells
error again.

**PRE-REGISTERED FAILURE CONDITION, stated before the numbers: if `shared_lineage` does not separate
from `unrelated`, the calibration does not support the caption and the caption changes.**

**The ladder's collinearity is recomputed in the RAW geometry.** My 0.996 came from the 2-D MDS
coordinates, so it was projection-dependent -- the very dependence it was being used to remove.
Here it is the eigenvalue spectrum of the double-centred squared-dissimilarity matrix over the eight
rungs, at full dimensionality, which answers the question without any projection. The consecutive
rung-to-rung RAW dissimilarities are reported for the step decay, replacing the embedded step
lengths.
"""

from __future__ import annotations

import gc
import time as _time
import argparse
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
SAM_FAMILY = ("SAM", "MedSAM", "UltraSAM")
DINO_PAIR = ("DINOv2", "DINOv2-B")
VIEW_WIDTH = 150
K = 49
PUBLISHED_SAME_RECIPE = (0.245, 0.603)
PUBLISHED_CROSS_ARCHITECTURE = 0.124


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="0 means ALL 12,058. This arm is PANEL-ONLY since the rung block was "
                         "dropped from the calibration, and panel-only analyses take 12,058 "
                         "by the standing rule. The previous default of 4878 answered on the "
                         "holdout without saying so -- the same defect that made width_sweep "
                         "report a crossing of 42 against gcca_spectrum's 38.")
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
    rows = (np.arange(int(keep.sum())) if not args.max_rows
            else np.arange(int(keep.sum()))[:args.max_rows])
    print("COHORT: %d frames (--max-rows %s)" % (len(rows), args.max_rows or "all"),
          flush=True)
    patient = patient[rows]

    meta = json.loads(Path(args.mds).read_text())["meta"]
    every = json.loads(Path(args.mds).read_text())["labels"]
    order = list(PANEL)
    rungs = [l for l in order if meta[l]["population"] == "autoencoder"]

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
    # The rungs are not loaded: no surviving level involves them.
    print("%d models, %d rows, %d patients" % (len(order), len(rows), len(set(patient))),
          flush=True)

    position = {name: index for index, name in enumerate(order)}

    def matrices(selected: np.ndarray) -> tuple:
        """Procrustes similarity and mutual k-NN overlap, both as full matrices."""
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
        procrustes = np.eye(len(order))
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                a0, a1 = offsets[i]
                b0, b1 = offsets[j]
                nuclear = float(np.linalg.svd(gram[a0:a1, b0:b1], compute_uv=False).sum())
                scale = norms[i] * norms[j]
                procrustes[i, j] = procrustes[j, i] = (nuclear / scale) if scale > 0 else np.nan
        del gram, stacked

        # Mutual k-NN as BOOLEAN MASKS and a bitwise AND, not a Python loop over rows. The loop
        # form is 4,878 intersect1d calls per pair, which at 276 pairs x 200 replicates does not
        # finish; the masks are 23 MB each and the AND is one vectorised pass.
        n = len(selected)
        masks = []
        for name in order:
            block = blocks[order.index(name)]
            self_gram = block @ block.T
            np.fill_diagonal(self_gram, -np.inf)
            nearest = np.argpartition(-self_gram, kth=K, axis=1)[:, :K]
            del self_gram
            mask = np.zeros((n, n), dtype=bool)
            mask[np.repeat(np.arange(n), K), nearest.ravel()] = True
            masks.append(mask)
            gc.collect()
        knn = np.eye(len(order))
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                overlap = float(np.count_nonzero(masks[i] & masks[j])) / (n * K)
                knn[i, j] = knn[j, i] = overlap
        del masks, blocks
        gc.collect()
        return procrustes, knn

    def levels_of(matrix: np.ndarray) -> dict:
        def pairs(names):
            index = [position[n] for n in names]
            sub = matrix[np.ix_(index, index)]
            return sub[np.triu_indices(len(index), 1)]
        panel_index = [position[n] for n in PANEL]
        sam = pairs(SAM_FAMILY)
        dino = pairs(DINO_PAIR)
        related = {(position[a], position[b])
                   for group in (SAM_FAMILY, DINO_PAIR)
                   for a in group for b in group if a != b}
        unrelated = np.array([matrix[i, j] for i in panel_index for j in panel_index
                              if i < j and (i, j) not in related])
        # PANEL-ONLY. `near_identity` (the rung block) and `cross` (panel against rungs) are
        # removed by ruling: eight models differing in one scalar are near-identity rather than
        # shared process, so they are not a reference. Their removal also removes the only
        # mixed-convention part of this arm -- the rungs were bottleneck embeddings while the
        # panel is pooled features.
        return {"shared_lineage": np.concatenate([sam, dino]),
                "shared_lineage_sam_only": sam,
                "shared_lineage_dino_only": dino,
                "unrelated": unrelated,
                "all_panel": pairs(PANEL)}

    def levels_of_resampled(matrix, picked):
        """Level values after resampling ENCODERS with replacement.

        `picked` holds one original encoder index per draw slot. Pairs are taken over draw slots,
        mapped back to original indices, and any pair resolving to the same original encoder is
        DROPPED -- that cell is the diagonal at 1.0, which no measurement produced.
        """
        sam_set, dino_set = set(SAM_FAMILY), set(DINO_PAIR)
        out = {"shared_lineage": [], "shared_lineage_sam_only": [],
               "shared_lineage_dino_only": [], "unrelated": [], "all_panel": []}
        n_draw = len(picked)
        for a in range(n_draw):
            for b in range(a + 1, n_draw):
                i, j = int(picked[a]), int(picked[b])
                if i == j:
                    continue                      # same encoder drawn twice: diagonal, not data
                value = float(matrix[i, j])
                name_i, name_j = order[i], order[j]
                out["all_panel"].append(value)
                in_sam = name_i in sam_set and name_j in sam_set
                in_dino = name_i in dino_set and name_j in dino_set
                if in_sam:
                    out["shared_lineage_sam_only"].append(value)
                if in_dino:
                    out["shared_lineage_dino_only"].append(value)
                if in_sam or in_dino:
                    out["shared_lineage"].append(value)
                else:
                    out["unrelated"].append(value)
        return out

    observed_procrustes, observed_knn = matrices(np.arange(len(rows)))
    observed = {"procrustes": levels_of(observed_procrustes),
                "mutual_knn": levels_of(observed_knn)}

    subjects = np.array(sorted(set(patient)))
    # ENCODER bootstrap, not patient. The claim is about encoders agreeing with each other, so the
    # encoder is the resampling unit; and because it reads the already-computed 16 x 16 matrices it
    # costs nothing and does not degrade on a cohort with 51 patients.
    rng = np.random.default_rng(args.seed)
    draws = {m: {name: [] for name in observed[m]} for m in observed}
    n_models = len(order)
    _t0 = _time.time()
    dropped_duplicate_pairs = 0
    retained_per_replicate = []
    distinct_per_replicate = []
    total_pairs = n_models * (n_models - 1) // 2
    for replicate in range(args.replicates):
        picked = rng.integers(0, n_models, n_models)
        dropped = int(sum(1 for a in range(n_models) for b in range(a + 1, n_models)
                          if picked[a] == picked[b]))
        dropped_duplicate_pairs += dropped
        # The RETAINED count is the effective denominator of this replicate's level means. It
        # varies with how many duplicates the draw happened to produce, so it is recorded per
        # replicate and reported as a range: an interval alone cannot show a moving denominator.
        retained_per_replicate.append(total_pairs - dropped)
        distinct_per_replicate.append(int(len(set(picked.tolist()))))
        for measure, matrix in (("procrustes", observed_procrustes),
                                ("mutual_knn", observed_knn)):
            for name, values in levels_of_resampled(matrix, picked).items():
                if name in draws[measure]:
                    draws[measure][name].append(
                        float(np.nanmean(values)) if len(values) else float("nan"))
    spent = _time.time() - _t0
    retained = np.asarray(retained_per_replicate, dtype=float)
    distinct = np.asarray(distinct_per_replicate, dtype=float)
    bootstrap_pairs = {
        "pairs_in_observed_matrix": int(total_pairs),
        "retained_pairs_min": int(retained.min()), "retained_pairs_max": int(retained.max()),
        "retained_pairs_mean": float(retained.mean()),
        "retained_pairs_median": float(np.median(retained)),
        "distinct_encoders_min": int(distinct.min()),
        "distinct_encoders_max": int(distinct.max()),
        "distinct_encoders_mean": float(distinct.mean()),
        "dropped_duplicate_pairs_total": int(dropped_duplicate_pairs),
        "caption_note": "Each replicate resamples the 16 encoders with replacement; pairs whose "
                        "two draws are the same encoder are dropped as diagonal (similarity 1.0, "
                        "which no measurement produced). The effective denominator therefore "
                        "varies across replicates and is reported as a range."}
    print("  %d encoder-bootstrap replicates in %.1f s (%.2f ms each)"
          % (args.replicates, spent, 1000.0 * spent / max(1, args.replicates)), flush=True)
    print("  retained pairs per replicate: %d to %d (mean %.1f, median %.1f) of %d in the "
          "observed matrix; distinct encoders %d to %d (mean %.2f); %d duplicate-draw pairs "
          "dropped in total"
          % (retained.min(), retained.max(), retained.mean(), np.median(retained), total_pairs,
             distinct.min(), distinct.max(), distinct.mean(), dropped_duplicate_pairs), flush=True)
    gc.collect()

    record = {"design": __doc__, "n_replicates": args.replicates,
              "encoder_bootstrap_pairs": bootstrap_pairs,
              "interval_unit": "encoder (16 models resampled with replacement off the observed 16x16 matrices; pairs resolving to the same original encoder dropped as diagonal). NOT a frame- or patient-level uncertainty: 16 units give a coarse sampling distribution and percentile intervals from 16 units under-cover.",
              "n_rows": int(len(rows)), "n_patients": int(len(subjects)),
              "published_same_recipe_band": list(PUBLISHED_SAME_RECIPE),
              "published_cross_architecture": PUBLISHED_CROSS_ARCHITECTURE,
              "levels": {}}
    for measure in observed:
        record["levels"][measure] = {}
        print("\n================ %s" % measure)
        print("%-28s %6s %8s %24s %10s %16s"
              % ("level", "pairs", "mean", "95% CI (encoder boot)", "sd(pairs)", "range"))
        for name, values in observed[measure].items():
            sample = np.array(draws[measure][name])
            entry = {"n_pairs": int(values.size), "mean": float(np.nanmean(values)),
                     "ci95": [float(np.percentile(sample, 2.5)),
                              float(np.percentile(sample, 97.5))],
                     "sd_over_pairs": float(np.nanstd(values, ddof=1))
                     if values.size > 1 else None,
                     "min": float(np.nanmin(values)), "max": float(np.nanmax(values))}
            record["levels"][measure][name] = entry
            print("%-28s %6d %8.4f   [%.4f, %.4f] %10s  [%.3f, %.3f]"
                  % (name, entry["n_pairs"], entry["mean"], entry["ci95"][0], entry["ci95"][1],
                     ("%.4f" % entry["sd_over_pairs"]) if entry["sd_over_pairs"] else "n/a",
                     entry["min"], entry["max"]))

        gap = (np.array(draws[measure]["shared_lineage"])
               - np.array(draws[measure]["unrelated"]))
        record["levels"][measure]["lineage_minus_unrelated"] = {
            "observed": float(record["levels"][measure]["shared_lineage"]["mean"]
                              - record["levels"][measure]["unrelated"]["mean"]),
            "ci95": [float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))],
            "separates": bool(np.percentile(gap, 2.5) > 0)}
        block = record["levels"][measure]["lineage_minus_unrelated"]
        print("  shared_lineage minus unrelated: %+.4f [%+.4f, %+.4f]%s"
              % (block["observed"], block["ci95"][0], block["ci95"][1],
                 "  SEPARATES" if block["separates"] else "  DOES NOT SEPARATE"))

    knn_unrelated = record["levels"]["mutual_knn"]["unrelated"]["mean"]
    record["against_published"] = {
        "our_cross_architecture_mutual_knn": knn_unrelated,
        "published_same_recipe_band": list(PUBLISHED_SAME_RECIPE),
        "our_shared_lineage_mutual_knn":
            record["levels"]["mutual_knn"]["shared_lineage"]["mean"],
        "cross_architecture_inside_published_band":
            bool(PUBLISHED_SAME_RECIPE[0] <= knn_unrelated <= PUBLISHED_SAME_RECIPE[1])}

    # The ladder raw-geometry block has MOVED OUT of this script. Its collinearity and
    # consecutive-rung dissimilarities are autoencoder-against-autoencoder quantities, so
    # they belong on the 4,878 holdout the rungs did not train on, while this calibration is
    # panel-only and belongs on all 12,058. One script cannot answer both without putting one
    # of them on the wrong cohort.
    record["ladder_geometry"] = "moved: see ladder_geometry.py, which runs at 4,878"

    separates = record["levels"]["procrustes"]["lineage_minus_unrelated"]["separates"]
    record["verdict"] = (
        "shared lineage %s from cross-architecture on Procrustes. %s"
        % ("SEPARATES" if separates else "DOES NOT separate",
           "The three-level scale supports the caption: the panel's position can be stated against "
           "a reference that is genuinely the same process with different training."
           if separates else
           "The calibration does NOT support the caption and the caption changes -- with four "
           "pairs in the lineage level this is the outcome the pre-registration anticipated."))
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("CALIBRATION_LEVELS_DONE")


if __name__ == "__main__":
    main()
