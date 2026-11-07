#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The three controls the agreement map was missing. The null is provisional until these land.

The first run split the 7x7 grid at head occupancy 0.5, took a bootstrap over the 111 encoder
pairs and reported no inside-against-outside difference. Three things were absent and each can
change the answer.

**1 THE ULTRASOUND-CONE RESTRICTION, which can flip the sign.** The corner cells of a 7x7 grid lie
outside the imaging cone entirely -- dead pixels, not tissue. They are counted as "outside the
head", so if agreement there is high for reasons that have nothing to do with anatomy, the outside
mean is inflated and the comparison is rigged against finding a difference. Removing them could
push outside BELOW inside and reverse the sign. The difference is reported WITH and WITHOUT the
restriction so the size of that effect is visible rather than argued.

**2 THE RADIAL-POSITION CONTROL.** The head sits near the middle of the frame, so "inside the head"
and "near the centre" are nearly the same cells. Any agreement gradient that runs with distance
from the cone apex would be read as an anatomy effect. Radius is partialled out and the
inside-outside difference recomputed on the residual, so what survives is not simply centrality.

**3 THE SPATIAL PERMUTATION NULL, which replaces an interval that was wrong.** A bootstrap over
encoder pairs treats the 49 cells as if the question were about pairs. It is not: the question is
about a SPATIAL arrangement, and neighbouring cells are strongly autocorrelated, so that interval
is too narrow. The correct null shifts and reflects the head mask over the grid and recomputes the
difference each time -- preserving the mask's SHAPE and SIZE while destroying its alignment with
the anatomy. Every cyclic shift and the four reflections give an exact enumeration rather than a
sample.

Everything is recomputed from the stored per-cell maps; nothing expensive is repeated.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

GRID = 7
TARGET = 224


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--agreement", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cone-threshold", type=float, default=0.5,
                    help="a cell is kept if at least this share of it lies inside the imaging "
                         "cone, averaged over frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.stats import spearmanr

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource

    config = Config()
    config.apply_threads()
    stored = json.loads(Path(args.agreement).read_text())
    occupancy = np.asarray(stored["occupancy"], dtype=float)

    # ---- per-cell CONE coverage, from the project's own cone masks ----
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    # The store is keyed by the BUILD's frame index, which lives only in the listing -- a row
    # position would bind frames to the wrong masks wherever the two orders disagree, silently.
    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = FrameSource.frame_index(Path(args.listing), "FETAL_PLANES")
    with np.load(Path(args.cache) / "frames.npz", allow_pickle=True) as frames:
        paths = np.array([str(p) for p in frames["path"]])
    edges = np.linspace(0, TARGET, GRID + 1).astype(int)
    coverage = np.zeros((GRID, GRID))
    counted, missing = 0, 0
    for row, path in enumerate(paths):
        if not keep[row]:
            continue
        build = index_of.get(str(path))
        if build is None or build not in store:
            missing += 1
            continue
        mask = np.asarray(store[build].cone).astype(bool)
        rows = np.minimum((np.arange(TARGET) * mask.shape[0]) // TARGET, mask.shape[0] - 1)
        columns = np.minimum((np.arange(TARGET) * mask.shape[1]) // TARGET, mask.shape[1] - 1)
        at_target = mask[np.ix_(rows, columns)]
        for r in range(GRID):
            for c in range(GRID):
                coverage[r, c] += float(
                    at_target[edges[r]:edges[r + 1], edges[c]:edges[c + 1]].mean())
        counted += 1
        if counted >= 2000:
            break
    if not counted:
        raise SystemExit("REFUSING: no cone masks were read (%d frames had no stored mask), so "
                         "the restriction cannot be applied" % missing)
    print("  %d frames read, %d had no stored cone mask" % (counted, missing), flush=True)
    coverage /= counted
    in_cone = coverage >= args.cone_threshold
    print("cone coverage read from %d frames; %d of %d cells kept at threshold %.2f"
          % (counted, int(in_cone.sum()), GRID * GRID, args.cone_threshold), flush=True)
    print("  coverage per cell:\n%s" % np.round(coverage, 3), flush=True)

    inside = occupancy >= 0.5
    centre = (GRID - 1) / 2.0
    rows, columns = np.mgrid[0:GRID, 0:GRID]
    radius = np.sqrt((rows - centre) ** 2 + (columns - centre) ** 2)

    def difference(values: np.ndarray, mask: np.ndarray, cells: np.ndarray) -> float:
        """Mean over head cells minus mean over non-head cells, within `cells`."""
        head = mask & cells
        other = (~mask) & cells
        if not head.any() or not other.any():
            return float("nan")
        return float(values[head].mean() - values[other].mean())

    def spatial_null(values: np.ndarray, mask: np.ndarray, cells: np.ndarray) -> dict:
        """Exact enumeration: every cyclic shift of the mask, times the four reflections.

        The mask's shape and the number of head cells are preserved, so the null asks only whether
        the ANATOMICAL ALIGNMENT matters -- not whether a region of that size would differ.
        """
        observed = difference(values, mask, cells)
        draws = []
        for flip_rows, flip_columns in itertools.product((False, True), repeat=2):
            base = mask[::-1, :] if flip_rows else mask
            base = base[:, ::-1] if flip_columns else base
            for shift_r in range(GRID):
                for shift_c in range(GRID):
                    moved = np.roll(np.roll(base, shift_r, axis=0), shift_c, axis=1)
                    if np.array_equal(moved, mask):
                        continue
                    value = difference(values, moved, cells)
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

    record = {"design": __doc__, "cone_coverage": coverage.tolist(),
              "cells_in_cone": int(in_cone.sum()), "cone_threshold": args.cone_threshold,
              "n_head_cells": int(inside.sum()), "arms": {}}

    everything = np.ones((GRID, GRID), dtype=bool)
    for population in ("analysis", "mask_bearing"):
        for measure, key in (("cka", "cka_mean_map"), ("mutual_knn", "knn_mean_map"),
                             ("inside_share", "inside_share_map")):
            values = np.asarray(stored["maps"][population][key], dtype=float)
            arm = {}
            # (1) with and without the cone restriction
            for name, cells in (("all_cells", everything), ("in_cone_only", in_cone)):
                arm[name] = spatial_null(values, inside, cells)
            # (2) radius partialled out, then the same test on the residual
            flat_radius = radius.ravel()
            flat_values = values.ravel()
            slope = np.polyfit(flat_radius, flat_values, 1)
            residual = (flat_values - np.polyval(slope, flat_radius)).reshape(GRID, GRID)
            arm["radius_partialled"] = spatial_null(residual, inside, in_cone)
            arm["radius_vs_agreement_spearman"] = [
                float(v) for v in spearmanr(flat_radius, flat_values)]
            arm["occupancy_vs_agreement_spearman"] = [
                float(v) for v in spearmanr(occupancy.ravel(), flat_values)]
            record["arms"].setdefault(population, {})[measure] = arm

    print("\n%-13s %-13s %-18s %10s %10s %9s %8s"
          % ("population", "measure", "arm", "difference", "null mean", "p(spatial)", "z"))
    for population, block in record["arms"].items():
        for measure, arm in block.items():
            for name in ("all_cells", "in_cone_only", "radius_partialled"):
                entry = arm[name]
                print("%-13s %-13s %-18s %10.6f %10.6f %9.4f %8.2f"
                      % (population, measure, name, entry["observed"], entry["null_mean"],
                         entry["p_two_sided"], entry["z"]))

    # ---- did the cone restriction change the sign? ----
    flips = {}
    for population, block in record["arms"].items():
        for measure, arm in block.items():
            before = arm["all_cells"]["observed"]
            after = arm["in_cone_only"]["observed"]
            flips["%s/%s" % (population, measure)] = {
                "all_cells": before, "in_cone_only": after,
                "shift": after - before,
                "sign_flipped": bool(np.sign(before) != np.sign(after))}
    record["cone_effect"] = flips
    print("\n  cone restriction, effect on the difference:")
    for name, entry in flips.items():
        print("    %-26s %+.6f -> %+.6f  (shift %+.6f)%s"
              % (name, entry["all_cells"], entry["in_cone_only"], entry["shift"],
                 "  SIGN FLIPPED" if entry["sign_flipped"] else ""))

    primary = record["arms"]["mask_bearing"]["cka"]["in_cone_only"]
    record["verdict"] = (
        "with the cone restriction and the spatial permutation null, the CKA inside-against-outside "
        "difference on mask-bearing frames is %+.6f against a null of %+.6f (p = %.4f). %s"
        % (primary["observed"], primary["null_mean"], primary["p_two_sided"],
           "The null stands: the shared structure is not spatially organised."
           if primary["p_two_sided"] >= 0.05 else
           "This is now significant and the first report's null does NOT stand."))
    print("\n  VERDICT: %s" % record["verdict"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 4, figsize=(13.2, 3.5), constrained_layout=True)
    panels = (("head occupancy", occupancy, "viridis"),
              ("cone coverage", coverage, "viridis"),
              ("CKA per cell", np.asarray(stored["maps"]["mask_bearing"]["cka_mean_map"]),
               "magma"),
              ("inside-share per cell",
               np.asarray(stored["maps"]["mask_bearing"]["inside_share_map"]), "magma"))
    for axis, (title, values, cmap) in zip(axes, panels):
        image = axis.imshow(values, cmap=cmap, interpolation="nearest")
        axis.contour(inside.astype(float), levels=[0.5], colors=["#39ff14"], linewidths=1.2)
        axis.contour(in_cone.astype(float), levels=[0.5], colors=["white"], linewidths=0.9,
                     linestyles="--")
        axis.set_title(title, fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046)
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_agreement_controls.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_agreement_controls" % args.out)
    print("AGREEMENT_CONTROLS_DONE")


if __name__ == "__main__":
    main()
