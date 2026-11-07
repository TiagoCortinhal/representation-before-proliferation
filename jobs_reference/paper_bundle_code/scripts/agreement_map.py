#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Where on the frame do sixteen encoders agree? A per-location agreement map, plus its companion.

At each location of the 7x7 common grid, agreement is computed between encoders using ONLY that
location's features across the analysis rows, then averaged over the cross-architecture pairs. The
result is a 7x7 map per measure.

**THE PREDICTION, RECORDED BEFORE THE RUN.** Agreement will be HIGHER OUTSIDE the head than inside,
because the shared structure is acquisition-coupled. Three outcomes and all three are reportable:

* higher outside  -> consistent with claim 2, the shared structure is acquisition, not anatomy;
* uniform         -> the shared structure is NOT spatially organised; a null, reported as a null;
* higher inside   -> **claim 2 is in trouble and we say so.** No explanation is to be reached for;
                     the number is the report.

**WHY NO SPATIAL NORMALISATION IS NEEDED, and this is what makes the map readable.** Every location
is scored on the SAME number of rows, so the chance floor of every measure is identical at every
location. A mutual k-NN value of 0.1 means the same thing in the corner as in the centre. Nothing
is divided through by anything, and a reader can compare cells directly.

**STATED ASSUMPTION.** The per-encoder standardisation and the 150-component PCA basis are the ones
used everywhere else in the project, fitted on POOLED features and applied PER LOCATION. A location
is treated as an independent sample of the encoder's feature distribution -- the same assumption the
dense mask probe records, and it is an assumption rather than a fact.

**TWO MEASURES, SEPARATELY.** Linear CKA and mutual k-NN. If the two maps disagree that is the
measure-disagreement result again, and it is worth showing rather than resolving.

**THE COMPANION, and it is a cross-check rather than an extra result.** Per-location inside-share
in the 37 shared directions, averaged over encoders, from machinery that already exists. It should
agree with the CKA map. **If it does not, one of the two is wrong and that must be settled before
either is used.**

**POPULATIONS, kept distinct on purpose.** The MAP is computed on the analysis rows, so it is
comparable with every other agreement number in the project. The INSIDE-AGAINST-OUTSIDE statistic is
recomputed on the mask-bearing frames, so the agreement and the mask that splits it come from one
population. Both counts are reported.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
SHARED_RANK = None  # DERIVED at runtime; see derive_shared_rank below
GRID = 7
K = 49
TARGET = 224


def derive_shared_rank(views, names) -> int:
    """The majority crossing, DERIVED from the spectrum at runtime. Never a constant.

    The crossing moved 37 -> 38 on the SD-DIFT swap, and sharedness falls only about 0.006 per
    direction where it meets the 0.5 threshold, so the width is a function of the cache and
    hard-coding it reproduces the fault at the next change. Sharedness is the eigenvalues of
    sum_i U_i U_i^T over orthonormal bases of each view's column space, divided by the number of
    views; the crossing is the first index below 0.5, i.e. the last direction spanned by at least
    half the encoders. Raises rather than falling back to a default, because a silent default is
    the defect class this replaces.
    """
    import numpy as _np

    bases = []
    for name in names:
        view = views[name]
        centred = view - view.mean(0, keepdims=True)
        left, singular, _ = _np.linalg.svd(centred, full_matrices=False)
        bases.append(left[:, singular > singular[0] * 1e-8])
    stacked = _np.concatenate(bases, axis=1)
    eigen = _np.clip(_np.linalg.eigvalsh(stacked.T @ stacked)[::-1], 0.0, None)
    sharedness = eigen / float(len(names))
    if not (sharedness < 0.5).any():
        raise SystemExit('REFUSING: sharedness never falls below 0.5, so the majority crossing '
                         'is undefined on this cache and no width can be derived')
    crossing = int(_np.argmax(sharedness < 0.5))
    print('  DERIVED majority crossing = %d (sharedness %.4f -> %.4f across it)'
          % (crossing, float(sharedness[crossing - 1]), float(sharedness[crossing])), flush=True)
    return crossing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # DERIVED once, from the pooled views -- never per cell, never a constant. Declared here
    # because the record dict below reads it before per_location() runs; the first patch put
    # this after its own first use and the stage died on UnboundLocalError.
    shared_rank = None

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.similarity import Similarity
    from representation_analysis.space import ReleaseSpace
    from representation_analysis.experiments.matched_floor import MatchedFloor
    from representation_analysis.experiments.head_masks import HeadMasks
    from knn_measures import mutual_knn_sparse, top_k_indices
    from dense_mask_probe import pool_feature_grid, nearest_mask

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = stored["patient"][keep]
    n = int(keep.sum())
    dense = Path(args.dense)

    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as frames_store:
        paths = np.array([str(p) for p in frames_store["path"]])[keep]
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    ladder = json.loads(Path(args.ladder).read_text())
    rng_split = np.random.default_rng(0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))
    if len(analysis) != ladder["n_analysis_frames"]:
        raise SystemExit("REFUSING: rebuilt %d analysis rows, the ladder recorded %d"
                         % (len(analysis), ladder["n_analysis_frames"]))

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    mask_rows = np.asarray(heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows)
    grid_masks = heads.masks_on_grid(found, mask_rows)
    print("%d analysis rows; %d mask-bearing rows" % (len(analysis), len(mask_rows)), flush=True)

    # ---- per-cell head OCCUPANCY, which is what splits the map into inside and outside ----
    #
    # Agreement at a location is ONE number over many frames, so "inside the head" has to be a
    # property of the LOCATION rather than of a frame. Occupancy is the share of mask-bearing
    # frames in which that cell is inside the head; the split is taken at 0.5 and the continuous
    # version is reported too, so the result does not hinge on the threshold.
    occupancy = np.zeros((GRID, GRID))
    for row in mask_rows:
        native = np.asarray(grid_masks[int(row)]).astype(bool)
        at_target = nearest_mask(native, TARGET)
        edges = np.linspace(0, TARGET, GRID + 1).astype(int)
        for r in range(GRID):
            for c in range(GRID):
                cell = at_target[edges[r]:edges[r + 1], edges[c]:edges[c + 1]]
                occupancy[r, c] += float(cell.mean() >= 0.5)
    occupancy /= len(mask_rows)
    inside_cells = occupancy >= 0.5
    print("  cell occupancy: %d of %d cells inside (occupancy >= 0.5)"
          % (int(inside_cells.sum()), GRID * GRID), flush=True)

    dense_rows = np.load(args.rows)
    position_in_dense = {int(row): index for index, row in enumerate(dense_rows.tolist())}
    similarity = Similarity(config)
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    floor = MatchedFloor(config)
    pairs = [p for p in itertools.combinations(ENCODERS, 2)
             if floor.table[p[0]] != floor.table[p[1]]]
    all_pairs = list(itertools.combinations(ENCODERS, 2))
    print("  %d cross-architecture pairs of %d total" % (len(pairs), len(all_pairs)), flush=True)

    record = {"design": __doc__, "grid": GRID, "k": K, "shared_rank": shared_rank,
              "n_analysis_rows": int(len(analysis)), "n_mask_rows": int(len(mask_rows)),
              "n_cross_architecture_pairs": len(pairs), "n_all_pairs": len(all_pairs),
              "occupancy": occupancy.tolist(),
              "prediction": "agreement will be HIGHER OUTSIDE the head than inside, because the "
                            "shared structure is acquisition-coupled. Uniform means the shared "
                            "structure is not spatially organised and we report a null. Higher "
                            "INSIDE means claim 2 is in trouble and we say so without reaching "
                            "for an explanation.",
              "no_spatial_normalisation": "every location is scored on the SAME number of rows, so "
                                          "the chance floor of every measure is identical at every "
                                          "location and cells are directly comparable. Nothing is "
                                          "divided through by anything.",
              "stated_assumption": "the per-encoder standardisation and 150-component PCA basis "
                                   "are those used everywhere else, fitted on POOLED features and "
                                   "applied PER LOCATION; a location is treated as an independent "
                                   "sample of the encoder's feature distribution"}

    def per_location(rows: np.ndarray, label: str) -> dict:
        """Agreement maps over `rows`, one value per cell per pair per measure."""
        print("\n  building %s on %d rows" % (label, len(rows)), flush=True)
        selected = np.array([position_in_dense[int(r)] for r in rows])
        pooled: dict = {}
        for name in ENCODERS:
            block = np.load(dense / ("%s_final.npy" % name), mmap_mode="r")
            chunk = np.asarray(block[selected], dtype=np.float32)
            del block
            chunk = pool_feature_grid(chunk, GRID, GRID)
            flat = chunk.reshape(-1, chunk.shape[3]).astype(np.float64)
            reduced = builder.build(name, flat).unwhitened
            pooled[name] = reduced.reshape(len(rows), GRID, GRID, reduced.shape[1])
            del chunk, flat, reduced
            gc.collect()
        nonlocal shared_rank
        if shared_rank is None:
            shared_rank = derive_shared_rank(
                {n: pooled[n].reshape(-1, pooled[n].shape[3]) for n in ENCODERS}, ENCODERS)
        print("    reduced %d encoders to %d components" % (len(pooled),
                                                            pooled[ENCODERS[0]].shape[3]),
              flush=True)

        cka = {pair: np.zeros((GRID, GRID)) for pair in all_pairs}
        knn = {pair: np.zeros((GRID, GRID)) for pair in all_pairs}
        inside_share = np.zeros((GRID, GRID))
        for r in range(GRID):
            for c in range(GRID):
                grams = {}
                views = {}
                for name in ENCODERS:
                    view = pooled[name][:, r, c, :]
                    views[name] = view
                    gram = similarity.linear_gram(view)
                    grams[name] = (gram, top_k_indices(gram, K),
                                   similarity.debiased_hsic(gram, gram))
                for first, second in all_pairs:
                    a, b = grams[first], grams[second]
                    scale = np.sqrt(a[2] * b[2])
                    cka[(first, second)][r, c] = (
                        float(similarity.debiased_hsic(a[0], b[0]) / scale)
                        if scale > 0 else float("nan"))
                    knn[(first, second)][r, c] = mutual_knn_sparse(a[1], b[1], K)
                # ---- the companion: inside-share of the 37 shared directions, same location ----
                block = np.concatenate([views[name] for name in ENCODERS], axis=1)
                centred_block = block - block.mean(0, keepdims=True)
                left, _, _ = np.linalg.svd(centred_block, full_matrices=False)
                basis = left[:, :shared_rank]
                shares = []
                for name in ENCODERS:
                    centred = views[name] - views[name].mean(0, keepdims=True)
                    total = float(np.sum(centred ** 2))
                    shares.append(float(np.sum((basis.T @ centred) ** 2) / total)
                                  if total > 0 else float("nan"))
                inside_share[r, c] = float(np.nanmean(shares))
                del grams, views, block, centred_block, left, basis
                gc.collect()
            print("    row %d/%d done" % (r + 1, GRID), flush=True)
        del pooled
        gc.collect()

        def stack(store):
            return np.stack([store[pair] for pair in pairs])

        return {"cka_per_pair": stack(cka), "knn_per_pair": stack(knn),
                "cka_all_pairs": np.stack([cka[p] for p in all_pairs]),
                "knn_all_pairs": np.stack([knn[p] for p in all_pairs]),
                "inside_share": inside_share}

    def inside_outside(per_pair: np.ndarray, name: str) -> dict:
        """Mean agreement inside the head against outside, with a PAIRED interval over pairs."""
        inside = per_pair[:, inside_cells].mean(axis=1)
        outside = per_pair[:, ~inside_cells].mean(axis=1)
        difference = inside - outside
        rng = np.random.default_rng(args.seed + 5)
        picks = rng.integers(0, difference.size, size=(args.draws, difference.size))
        means = difference[picks].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        flat_occupancy = occupancy.ravel()
        flat_mean = per_pair.mean(axis=0).ravel()
        from scipy.stats import spearmanr
        rho, pvalue = spearmanr(flat_occupancy, flat_mean)
        return {"inside_mean": float(inside.mean()), "outside_mean": float(outside.mean()),
                "ratio_inside_over_outside": float(inside.mean() / outside.mean())
                if outside.mean() else float("nan"),
                "difference_mean": float(difference.mean()),
                "difference_ci95": [float(low), float(high)],
                "excludes_zero": bool(low > 0.0 or high < 0.0),
                "n_pairs": int(difference.size),
                "n_inside_cells": int(inside_cells.sum()),
                "n_outside_cells": int((~inside_cells).sum()),
                "occupancy_vs_agreement_spearman": [float(rho), float(pvalue)],
                "interval_basis": "paired bootstrap over the %d cross-architecture pairs; each "
                                  "pair contributes its own inside and outside mean, so the "
                                  "between-pair spread drops out of the difference" % len(pairs)}

    maps = {"analysis": per_location(analysis, "MAP on analysis rows"),
            "mask_bearing": per_location(mask_rows, "STATISTIC on mask-bearing rows")}

    record["maps"] = {}
    for population, block in maps.items():
        record["maps"][population] = {
            "cka_mean_map": block["cka_per_pair"].mean(axis=0).tolist(),
            "knn_mean_map": block["knn_per_pair"].mean(axis=0).tolist(),
            "cka_mean_map_all_pairs": block["cka_all_pairs"].mean(axis=0).tolist(),
            "knn_mean_map_all_pairs": block["knn_all_pairs"].mean(axis=0).tolist(),
            "inside_share_map": block["inside_share"].tolist()}

    statistic = maps["mask_bearing"]
    record["inside_vs_outside"] = {
        "cka": inside_outside(statistic["cka_per_pair"], "cka"),
        "mutual_knn": inside_outside(statistic["knn_per_pair"], "mutual_knn"),
        "population": "mask-bearing frames, so the agreement and the mask that splits it come "
                      "from ONE population"}

    print("\n================ INSIDE AGAINST OUTSIDE (mask-bearing frames)")
    for measure, block in record["inside_vs_outside"].items():
        if not isinstance(block, dict):
            continue
        print("  %-12s inside %.6f  outside %.6f  ratio %.4f  difference %+.6f [%+.6f, %+.6f]%s"
              % (measure, block["inside_mean"], block["outside_mean"],
                 block["ratio_inside_over_outside"], block["difference_mean"],
                 block["difference_ci95"][0], block["difference_ci95"][1],
                 "  excludes 0" if block["excludes_zero"] else ""))
        print("  %-12s occupancy vs agreement across cells: Spearman %+.4f (p %.4g)"
              % ("", block["occupancy_vs_agreement_spearman"][0],
                 block["occupancy_vs_agreement_spearman"][1]))

    # ---- the prediction, scored ----
    outcomes = {}
    for measure in ("cka", "mutual_knn"):
        block = record["inside_vs_outside"][measure]
        if not block["excludes_zero"]:
            outcomes[measure] = ("UNIFORM: the inside-outside difference does not exclude zero, so "
                                 "the shared structure is not spatially organised on this measure. "
                                 "Reported as a null.")
        elif block["difference_mean"] < 0:
            outcomes[measure] = ("HIGHER OUTSIDE, as predicted: %+.6f [%+.6f, %+.6f]. Consistent "
                                 "with the shared structure being acquisition-coupled."
                                 % (block["difference_mean"], block["difference_ci95"][0],
                                    block["difference_ci95"][1]))
        else:
            outcomes[measure] = ("HIGHER INSIDE: %+.6f [%+.6f, %+.6f]. The prediction FAILS and "
                                 "claim 2 is in trouble. Reporting the number without reaching "
                                 "for an explanation."
                                 % (block["difference_mean"], block["difference_ci95"][0],
                                    block["difference_ci95"][1]))
    record["prediction_outcome"] = outcomes
    for measure, text in outcomes.items():
        print("\n  %s: %s" % (measure, text))

    # ---- the cross-check: does the companion agree with the CKA map? ----
    from scipy.stats import spearmanr
    cka_map = np.asarray(record["maps"]["analysis"]["cka_mean_map"]).ravel()
    share_map = np.asarray(record["maps"]["analysis"]["inside_share_map"]).ravel()
    rho, pvalue = spearmanr(cka_map, share_map)
    record["companion_cross_check"] = {
        "spearman": [float(rho), float(pvalue)],
        "agrees": bool(rho > 0.5 and pvalue < 0.05),
        "reading": "the per-location inside-share should track the per-location CKA: both ask how "
                   "much of a location's structure is shared. If they do not agree, one of the two "
                   "is wrong and that must be settled before either is used."}
    print("\n  companion cross-check: Spearman %+.4f (p %.4g) -> %s"
          % (rho, pvalue, "agree" if record["companion_cross_check"]["agrees"] else
             "DISAGREE, and one of the two is wrong"))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("AGREEMENT_MAP_DONE")


if __name__ == "__main__":
    main()
