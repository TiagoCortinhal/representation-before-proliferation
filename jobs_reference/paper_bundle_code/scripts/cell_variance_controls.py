#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The agreement control that tests SIGNAL instead of geometry, with the radial and spatial arms.

**Why the cone restriction was the wrong control.** It asked whether a cell lies inside the imaging
cone, and all 49 passed at threshold 0.50 -- which says the cone mask is permissive at 7x7, not that
every cell carries information. The failure mode that could actually move the null is a cell whose
features do not VARY across frames: sixteen encoders agree perfectly on a constant, so a dead cell
manufactures agreement for reasons that have nothing to do with shared representation. Padding
regions are the obvious source -- SAM pads to a square canvas, so its corner cells are literally
constant -- but any cell can be near the floor for less obvious reasons and the point is to measure
rather than guess.

So the control becomes: per cell, the CROSS-FRAME variance of the pooled feature vectors, per
encoder; exclude cells at the floor; rerun the inside-against-outside statistic with and without the
exclusion. "At the floor" is defined against each encoder's own maximum cell rather than an absolute
number, because the encoders differ by orders of magnitude in feature scale and a shared absolute
threshold would silently exclude whole encoders.

**The floor is reported as a distribution before any exclusion is applied.** If no cell is near the
floor, that is the honest answer and the control is non-binding for a MEASURED reason rather than a
vacuous one. The opposite outcome -- several dead cells, concentrated in the corners -- would mean
the first agreement map was reading padding.

**The radial and spatial arms are rerun here on whatever cell set survives.** They were computed in
the earlier controls run and are reported there; they are repeated under the new exclusion because
an exclusion that changes the cell set changes both of them, and quoting the old interval beside a
new cell set would be a mismatch of exactly the kind item 1 of this ruling is about.

The spatial null is an exact enumeration -- every cyclic shift of the head mask times the four
reflections -- which preserves the mask's shape and size while destroying its alignment with the
anatomy. It replaces a bootstrap over encoder PAIRS, which answered a question about pairs when the
question is about a spatial arrangement, and was too narrow because neighbouring cells are strongly
autocorrelated.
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
GRID = 7


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--agreement", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--frames", type=int, default=2000,
                    help="frames subsampled for the variance estimate; identifying a CONSTANT "
                         "cell does not need all 12,058 and the full read is 271 GB")
    ap.add_argument("--floor", type=float, default=0.01,
                    help="a cell is at the floor if its cross-frame variance is below this "
                         "fraction of the encoder's own largest cell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.stats import spearmanr

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    stored = json.loads(Path(args.agreement).read_text())
    occupancy = np.asarray(stored["occupancy"], dtype=float)

    from dense_mask_probe import pool_feature_grid

    dense_rows = np.load(args.rows)
    total = len(dense_rows)
    rng = np.random.default_rng(args.seed)
    sample = np.sort(rng.choice(total, size=min(args.frames, total), replace=False))
    print("variance estimated on %d of %d frames" % (len(sample), total), flush=True)

    # ---- per-cell cross-frame variance, per encoder ----
    variance = {}
    for name in ENCODERS:
        path = Path(args.dense) / ("%s_final.npy" % name)
        if not path.exists():
            raise SystemExit("REFUSING: %s missing, so the exclusion would be decided by a "
                             "subset of the panel without saying so" % path)
        block = np.load(path, mmap_mode="r")
        # Chunked so a 25 GB cache is never resident; pooling first collapses the native grid.
        pooled = []
        step = 200
        for start in range(0, len(sample), step):
            rows = sample[start:start + step]
            chunk = np.asarray(block[rows], dtype=np.float32)
            pooled.append(pool_feature_grid(chunk, GRID, GRID))
            del chunk
        pooled = np.concatenate(pooled, axis=0)
        del block
        # Total variance of the cell's feature vector across frames: the trace of its covariance,
        # which is the rotation-invariant amount of cross-frame variation that cell carries.
        per_cell = pooled.var(axis=0, ddof=1).sum(axis=2)
        relative = per_cell / max(float(per_cell.max()), 1e-30)
        variance[name] = {"absolute": per_cell.tolist(), "relative": relative.tolist(),
                          "n_at_floor": int((relative < args.floor).sum()),
                          "min_relative": float(relative.min()),
                          "channels": int(pooled.shape[3])}
        print("  %-14s max %.4e, min/max %.3e, %d cell(s) below %.3f"
              % (name, float(per_cell.max()), float(relative.min()),
                 variance[name]["n_at_floor"], args.floor), flush=True)
        del pooled, per_cell
        gc.collect()

    relative_stack = np.array([variance[name]["relative"] for name in ENCODERS])
    at_floor_count = (relative_stack < args.floor).sum(axis=0)
    # A cell is excluded only if it is at the floor for EVERY encoder. One encoder's dead cell is
    # that encoder's problem; a cell that is dead for all sixteen is what manufactures agreement.
    dead = at_floor_count == len(ENCODERS)
    cells = ~dead
    print("\ncells at the floor for all %d encoders: %d of %d"
          % (len(ENCODERS), int(dead.sum()), GRID * GRID), flush=True)
    print("per-cell count of encoders at the floor:\n%s" % at_floor_count)
    print("median relative variance per cell:\n%s"
          % np.round(np.median(relative_stack, axis=0), 4))

    inside = occupancy >= 0.5
    centre = (GRID - 1) / 2.0
    rows_grid, columns_grid = np.mgrid[0:GRID, 0:GRID]
    radius = np.sqrt((rows_grid - centre) ** 2 + (columns_grid - centre) ** 2)

    def difference(values: np.ndarray, mask: np.ndarray, keep: np.ndarray) -> float:
        head = mask & keep
        other = (~mask) & keep
        if not head.any() or not other.any():
            return float("nan")
        return float(values[head].mean() - values[other].mean())

    def spatial_null(values: np.ndarray, mask: np.ndarray, keep: np.ndarray) -> dict:
        observed = difference(values, mask, keep)
        draws = []
        for flip_rows, flip_columns in itertools.product((False, True), repeat=2):
            base = mask[::-1, :] if flip_rows else mask
            base = base[:, ::-1] if flip_columns else base
            for shift_r in range(GRID):
                for shift_c in range(GRID):
                    moved = np.roll(np.roll(base, shift_r, axis=0), shift_c, axis=1)
                    if np.array_equal(moved, mask):
                        continue
                    value = difference(values, moved, keep)
                    if np.isfinite(value):
                        draws.append(value)
        draws = np.array(draws)
        more_extreme = int(np.sum(np.abs(draws) >= abs(observed)))
        return {"observed": observed, "n_draws": int(draws.size),
                "null_mean": float(draws.mean()), "null_sd": float(draws.std(ddof=1)),
                "null_2_5": float(np.percentile(draws, 2.5)),
                "null_97_5": float(np.percentile(draws, 97.5)),
                "p_two_sided": float((more_extreme + 1) / (draws.size + 1)),
                "z": float((observed - draws.mean()) / draws.std(ddof=1))
                if draws.std(ddof=1) > 0 else float("nan")}

    record = {"design": __doc__, "n_frames_for_variance": int(len(sample)),
              "floor_fraction": args.floor, "variance": variance,
              "encoders_at_floor_per_cell": at_floor_count.tolist(),
              "dead_cells": dead.tolist(), "n_dead": int(dead.sum()),
              "n_head_cells": int(inside.sum()), "arms": {}}

    everything = np.ones((GRID, GRID), dtype=bool)
    print("\n%-13s %-13s %-20s %10s %10s %9s %8s"
          % ("population", "measure", "arm", "difference", "null mean", "p(spatial)", "z"))
    for population in ("analysis", "mask_bearing"):
        for measure, key in (("cka", "cka_mean_map"), ("mutual_knn", "knn_mean_map"),
                             ("inside_share", "inside_share_map")):
            values = np.asarray(stored["maps"][population][key], dtype=float)
            arm = {}
            for label, keep in (("all_cells", everything), ("live_cells_only", cells)):
                arm[label] = spatial_null(values, inside, keep)
                flat_radius, flat_values = radius[keep], values[keep]
                slope = np.polyfit(flat_radius, flat_values, 1)
                residual = values - np.polyval(slope, radius)
                arm["radius_partialled_%s" % label] = spatial_null(residual, inside, keep)
                arm["radius_spearman_%s" % label] = [
                    float(v) for v in spearmanr(flat_radius, flat_values)]
                arm["occupancy_spearman_%s" % label] = [
                    float(v) for v in spearmanr(occupancy[keep], flat_values)]
            record["arms"].setdefault(population, {})[measure] = arm
            for label in ("all_cells", "live_cells_only",
                          "radius_partialled_all_cells", "radius_partialled_live_cells_only"):
                entry = arm[label]
                print("%-13s %-13s %-20s %10.6f %10.6f %9.4f %8.2f"
                      % (population, measure, label, entry["observed"], entry["null_mean"],
                         entry["p_two_sided"], entry["z"]))

    shifts = {}
    for population, block in record["arms"].items():
        for measure, arm in block.items():
            before = arm["all_cells"]["observed"]
            after = arm["live_cells_only"]["observed"]
            shifts["%s/%s" % (population, measure)] = {
                "all_cells": before, "live_cells_only": after, "shift": after - before,
                "sign_flipped": bool(np.sign(before) != np.sign(after))}
    record["exclusion_effect"] = shifts
    print("\n  effect of excluding dead cells:")
    for name, entry in shifts.items():
        print("    %-26s %+.6f -> %+.6f  (shift %+.6f)%s"
              % (name, entry["all_cells"], entry["live_cells_only"], entry["shift"],
                 "  SIGN FLIPPED" if entry["sign_flipped"] else ""))

    primary = record["arms"]["mask_bearing"]["cka"]["live_cells_only"]
    record["verdict"] = (
        "%d of %d cells are at the variance floor for all sixteen encoders. On the surviving cells "
        "the CKA inside-against-outside difference on mask-bearing frames is %+.6f against a "
        "spatial-permutation null of %+.6f (p = %.4f). %s"
        % (int(dead.sum()), GRID * GRID, primary["observed"], primary["null_mean"],
           primary["p_two_sided"],
           "The null stands: the shared structure is not spatially organised, and it is not "
           "standing because dead cells were propping it up."
           if primary["p_two_sided"] >= 0.05 else
           "This is significant on the live cells and the earlier null does NOT stand -- the "
           "dead cells were masking a real spatial effect."))
    print("\n  VERDICT: %s" % record["verdict"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8})
    figure, axes = plt.subplots(1, 4, figsize=(13.4, 3.6), constrained_layout=True)
    panels = (("median relative variance", np.median(relative_stack, axis=0), "viridis"),
              ("encoders at floor", at_floor_count.astype(float), "magma"),
              ("CKA per cell", np.asarray(stored["maps"]["mask_bearing"]["cka_mean_map"]),
               "magma"),
              ("head occupancy", occupancy, "viridis"))
    for axis, (title, values, cmap) in zip(axes, panels):
        image = axis.imshow(values, cmap=cmap, interpolation="nearest")
        axis.contour(inside.astype(float), levels=[0.5], colors=["#39ff14"], linewidths=1.2)
        if dead.any():
            axis.contour(dead.astype(float), levels=[0.5], colors=["white"], linewidths=1.0,
                         linestyles="--")
        axis.set_title(title, fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046)
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_cell_variance_controls.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_cell_variance_controls" % args.out)
    print("CELL_VARIANCE_CONTROLS_DONE")


if __name__ == "__main__":
    main()
