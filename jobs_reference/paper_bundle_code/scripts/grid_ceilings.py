#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Native grid and quantisation-ceiling Dice per encoder, before any probing.

**The confound this measures.** Native-grid probing gives each encoder a different ACHIEVABLE Dice
ceiling. A 16x16 grid quantises the 224 target into 14x14-pixel blocks; a 64x64 grid into 3.5-pixel
blocks -- sixteen times the spatial resolution. If the segmentation-pretrained encoders happen to
run at 1024-pixel input and so carry the finest grids, a "segmentation encoders win" ordering could
be a grid-resolution ordering with objective merely correlated with input size.

**The ceiling is a model-free oracle.** Take the 224x224 mask, reduce it to the encoder's native
grid, send it back to 224, and score it. No features, no fit: this is the best ANY per-location
binary predictor on that grid could achieve. Raw Dice is not comparable across grids; ceiling-
normalised Dice is.

**Two ceilings, because the reduction rule matters and the model's own path has to be matched.**

``majority``  average-pool the mask to the grid, threshold at 0.5, replicate each cell back.
              The strict oracle for a one-label-per-cell predictor.
``bilinear``  the same pooled occupancy, bilinearly upsampled to 224 and thresholded at 0.5 --
              the SAME operation the probe applies to its logit map, so this is the ceiling the
              probe can actually reach. It is the one to normalise by.

Reporting both prevents the normalisation from flattering the probe: if the probe ever exceeded its
own bilinear ceiling, something would be wrong with the pipeline rather than good about the encoder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

TARGET = 224


def pool_to_grid(mask: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Mean occupancy of the mask within each grid cell. Aggregation, not interpolation."""
    row_edges = np.linspace(0, mask.shape[0], rows + 1).astype(int)
    col_edges = np.linspace(0, mask.shape[1], cols + 1).astype(int)
    out = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            block = mask[row_edges[r]:row_edges[r + 1], col_edges[c]:col_edges[c + 1]]
            out[r, c] = float(block.mean()) if block.size else 0.0
    return out


def replicate(grid: np.ndarray, target: int) -> np.ndarray:
    rows = np.minimum((np.arange(target) * grid.shape[0]) // target, grid.shape[0] - 1)
    cols = np.minimum((np.arange(target) * grid.shape[1]) // target, grid.shape[1] - 1)
    return grid[np.ix_(rows, cols)]


def bilinear(grid: np.ndarray, target: int) -> np.ndarray:
    rows, cols = grid.shape
    row_at = np.linspace(0, rows - 1, target)
    col_at = np.linspace(0, cols - 1, target)
    row_low = np.clip(np.floor(row_at).astype(int), 0, rows - 1)
    row_high = np.clip(row_low + 1, 0, rows - 1)
    col_low = np.clip(np.floor(col_at).astype(int), 0, cols - 1)
    col_high = np.clip(col_low + 1, 0, cols - 1)
    row_frac = (row_at - row_low)[:, None]
    col_frac = (col_at - col_low)[None, :]
    top = (grid[np.ix_(row_low, col_low)] * (1 - col_frac)
           + grid[np.ix_(row_low, col_high)] * col_frac)
    bottom = (grid[np.ix_(row_high, col_low)] * (1 - col_frac)
              + grid[np.ix_(row_high, col_high)] * col_frac)
    return top * (1 - row_frac) + bottom * row_frac


def dice(predicted: np.ndarray, truth: np.ndarray) -> float:
    total = float(predicted.sum() + truth.sum())
    return 2.0 * float(np.logical_and(predicted, truth).sum()) / total if total > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--sample", type=int, default=400,
                    help="frames sampled for the ceiling; it is a geometric quantity and does "
                         "not need all 2,677")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.encoders import registry
    from representation_analysis.experiments.head_masks import HeadMasks

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort(args.cohort, labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    dense = Path(args.dense)

    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[keep]
    names = np.array([Path(p).stem for p in paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    mask_rows = heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows
    grid_masks = heads.masks_on_grid(found, mask_rows)

    rng = np.random.default_rng(args.seed)
    sample = rng.choice(len(mask_rows), size=min(args.sample, len(mask_rows)), replace=False)
    targets = []
    for index in sample:
        native = np.asarray(grid_masks[int(mask_rows[index])]).astype(bool)
        rows = np.minimum((np.arange(TARGET) * native.shape[0]) // TARGET, native.shape[0] - 1)
        cols = np.minimum((np.arange(TARGET) * native.shape[1]) // TARGET, native.shape[1] - 1)
        targets.append(native[np.ix_(rows, cols)])
    print("%d mask-bearing rows, ceiling measured on %d sampled frames at %dx%d"
          % (len(mask_rows), len(targets), TARGET, TARGET), flush=True)

    cells = sorted(p.name[:-10] for p in dense.glob("*_final.npy"))
    trained = [c for c in cells if "random" not in c]
    objective = {}
    for name in trained:
        try:
            objective[name] = str(getattr(registry.get(name), "objective", "UNRECORDED"))
        except Exception:
            objective[name] = "UNRECORDED"

    record = {"design": __doc__, "target": TARGET, "n_mask_rows": int(len(mask_rows)),
              "n_sampled": len(targets), "grids": {}, "ceilings": {}}
    for name in cells:
        shape = np.load(dense / ("%s_final.npy" % name), mmap_mode="r").shape
        record["grids"][name] = [int(shape[1]), int(shape[2]), int(shape[3])]

    for name in trained:
        rows, cols, dimension = record["grids"][name]
        majority, smooth = [], []
        for mask in targets:
            pooled = pool_to_grid(mask, rows, cols)
            majority.append(dice(replicate(pooled >= 0.5, TARGET), mask))
            smooth.append(dice(bilinear(pooled, TARGET) >= 0.5, mask))
        record["ceilings"][name] = {
            "grid": [rows, cols], "locations_per_frame": rows * cols,
            "feature_dim": dimension, "objective": objective[name],
            "block_pixels": TARGET / rows,
            "ceiling_majority": float(np.mean(majority)),
            "ceiling_bilinear": float(np.mean(smooth)),
            "ceiling_bilinear_sd": float(np.std(smooth, ddof=1))}

    coarsest = min(record["ceilings"][n]["locations_per_frame"] for n in trained)
    coarsest_name = [n for n in trained
                     if record["ceilings"][n]["locations_per_frame"] == coarsest]
    record["coarsest_grid"] = {"locations": int(coarsest), "encoders": coarsest_name,
                               "grid": record["ceilings"][coarsest_name[0]]["grid"]}

    print("\n%-28s %-26s %9s %9s %9s %12s %12s"
          % ("encoder", "objective", "grid", "locs", "px/cell", "ceil major", "ceil bilin"))
    for name in sorted(trained, key=lambda e: -record["ceilings"][e]["ceiling_bilinear"]):
        block = record["ceilings"][name]
        print("%-28s %-26s %4dx%-4d %9d %9.1f %12.4f %12.4f"
              % (name, block["objective"], block["grid"][0], block["grid"][1],
                 block["locations_per_frame"], block["block_pixels"],
                 block["ceiling_majority"], block["ceiling_bilinear"]))

    by_grid: dict = {}
    for name in trained:
        by_grid.setdefault(tuple(record["ceilings"][name]["grid"]), []).append(name)
    print("\ndistinct native grids: %d" % len(by_grid))
    for grid, members in sorted(by_grid.items(), key=lambda kv: -kv[0][0] * kv[0][1]):
        objectives = sorted({objective[m] for m in members})
        print("  %4dx%-4d  ceiling %.4f  %2d encoders: %s"
              % (grid[0], grid[1], record["ceilings"][members[0]]["ceiling_bilinear"],
                 len(members), ", ".join(members)))
        print("              objectives: %s" % ", ".join(objectives))

    finest = max(by_grid, key=lambda g: g[0] * g[1])
    finest_members = by_grid[finest]
    segmentation = [m for m in trained if objective[m] == "segmentation"]
    overlap = sorted(set(finest_members) & set(segmentation))
    record["finest_grid_is_segmentation"] = {
        "finest_grid": list(finest), "encoders_at_finest": sorted(finest_members),
        "segmentation_encoders": sorted(segmentation),
        "segmentation_at_finest": overlap,
        "share_of_finest_that_is_segmentation": len(overlap) / len(finest_members),
        "share_of_segmentation_at_finest": len(overlap) / len(segmentation)}
    print("\nTHE CONFOUND, stated as counts:")
    print("  finest grid %dx%d holds %d encoders: %s"
          % (finest[0], finest[1], len(finest_members), ", ".join(sorted(finest_members))))
    print("  segmentation-pretrained encoders: %s" % ", ".join(sorted(segmentation)))
    print("  of the %d at the finest grid, %d are segmentation (%s)"
          % (len(finest_members), len(overlap), ", ".join(overlap) if overlap else "none"))
    print("  of the %d segmentation encoders, %d are at the finest grid"
          % (len(segmentation), len(overlap)))
    record["verdict"] = (
        "the finest grid is dominated by segmentation-pretrained encoders (%d of %d): raw Dice "
        "CANNOT be compared across encoders and the ordering claim requires both "
        "ceiling-normalised native Dice AND the common-grid arm"
        % (len(overlap), len(finest_members))
        if len(overlap) / max(len(finest_members), 1) >= 0.5 else
        "the finest grid is NOT dominated by segmentation-pretrained encoders (%d of %d), so the "
        "resolution confound is weaker than feared -- but ceiling normalisation is still required "
        "because the ceilings differ" % (len(overlap), len(finest_members)))
    print("\n  verdict: %s" % record["verdict"])
    print("\n  coarsest grid in the panel: %dx%d (%s) -- the common-grid arm pools to this"
          % (record["coarsest_grid"]["grid"][0], record["coarsest_grid"]["grid"][1],
             ", ".join(coarsest_name)))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("GRID_CEILINGS_DONE")


if __name__ == "__main__":
    main()
