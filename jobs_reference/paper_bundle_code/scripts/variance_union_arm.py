#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The variance-floor exclusion at the STRICTER criterion, because mine excluded nothing.

The first pass excluded a cell only if it was at the floor for ALL SIXTEEN encoders. Nothing
qualified, so the control was non-binding -- which is a measured result, but it is non-binding
because of a choice I made rather than because the data is clean. The per-encoder numbers say
otherwise: **SAM has 3 cells and UltraSAM has 8 cells** below 1% of their own largest cell
(minimum relative variance 0.0012 and 0.0044), which is the square-canvas padding showing up
exactly where it was predicted to.

Why that matters even though no cell is dead for all sixteen. The agreement statistic averages over
111 CROSS-ARCHITECTURE PAIRS. A pair involving UltraSAM at one of its 8 dead cells contributes a
similarity computed against a near-constant vector on one side, which is agreement manufactured by
padding. The all-sixteen criterion cannot see that, because the other encoder in the pair is alive.

So the honest arm is the UNION: exclude any cell at the floor for ANY encoder. That is the strictest
defensible reading of "exclude cells at the floor" and it is the one that can actually move the
statistic. Both are reported; neither is presented as the single right answer, because the right
criterion depends on whether the quantity is per-encoder or per-pair and the agreement map is the
latter.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

GRID = 7


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--agreement", required=True)
    ap.add_argument("--variance", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from scipy.stats import spearmanr

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    stored = json.loads(Path(args.agreement).read_text())
    variance = json.loads(Path(args.variance).read_text())
    occupancy = np.asarray(stored["occupancy"], dtype=float)
    counts = np.asarray(variance["encoders_at_floor_per_cell"]).reshape(GRID, GRID)

    union_dead = counts >= 1
    all_dead = counts >= 16
    print("cells at the floor for ANY encoder: %d of %d" % (int(union_dead.sum()), GRID * GRID))
    print("cells at the floor for ALL encoders: %d of %d" % (int(all_dead.sum()), GRID * GRID))
    print("per-cell count of encoders at the floor:\n%s" % counts)
    head = occupancy >= 0.5
    print("of the %d excluded cells, %d are inside the head"
          % (int(union_dead.sum()), int((union_dead & head).sum())))

    centre = (GRID - 1) / 2.0
    rows_grid, columns_grid = np.mgrid[0:GRID, 0:GRID]
    radius = np.sqrt((rows_grid - centre) ** 2 + (columns_grid - centre) ** 2)

    def difference(values, mask, keep) -> float:
        a, b = mask & keep, (~mask) & keep
        if not a.any() or not b.any():
            return float("nan")
        return float(values[a].mean() - values[b].mean())

    def spatial_null(values, mask, keep) -> dict:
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
        more = int(np.sum(np.abs(draws) >= abs(observed)))
        return {"observed": observed, "n_draws": int(draws.size),
                "null_mean": float(draws.mean()), "null_sd": float(draws.std(ddof=1)),
                "null_2_5": float(np.percentile(draws, 2.5)),
                "null_97_5": float(np.percentile(draws, 97.5)),
                "p_two_sided": float((more + 1) / (draws.size + 1)),
                "z": float((observed - draws.mean()) / draws.std(ddof=1))
                if draws.std(ddof=1) > 0 else float("nan")}

    everything = np.ones((GRID, GRID), dtype=bool)
    live = ~union_dead
    record = {"design": __doc__, "n_union_dead": int(union_dead.sum()),
              "n_all_dead": int(all_dead.sum()),
              "union_dead_inside_head": int((union_dead & head).sum()),
              "counts": counts.tolist(), "arms": {}}

    print("\n%-13s %-13s %-22s %10s %10s %9s %8s"
          % ("population", "measure", "arm", "difference", "null mean", "p(spatial)", "z"))
    for population in ("analysis", "mask_bearing"):
        for measure, key in (("cka", "cka_mean_map"), ("mutual_knn", "knn_mean_map"),
                             ("inside_share", "inside_share_map")):
            values = np.asarray(stored["maps"][population][key], dtype=float)
            arm = {}
            for label, keep in (("all_cells", everything), ("union_live_only", live)):
                arm[label] = spatial_null(values, head, keep)
                slope = np.polyfit(radius[keep], values[keep], 1)
                arm["radius_partialled_%s" % label] = spatial_null(
                    values - np.polyval(slope, radius), head, keep)
                arm["occupancy_spearman_%s" % label] = [
                    float(v) for v in spearmanr(occupancy[keep], values[keep])]
            record["arms"].setdefault(population, {})[measure] = arm
            for label in ("all_cells", "union_live_only",
                          "radius_partialled_union_live_only"):
                entry = arm[label]
                print("%-13s %-13s %-22s %10.6f %10.6f %9.4f %8.2f"
                      % (population, measure, label, entry["observed"], entry["null_mean"],
                         entry["p_two_sided"], entry["z"]))

    print("\n  effect of the UNION exclusion:")
    shifts = {}
    for population, block in record["arms"].items():
        for measure, arm in block.items():
            before, after = arm["all_cells"]["observed"], arm["union_live_only"]["observed"]
            shifts["%s/%s" % (population, measure)] = {
                "all_cells": before, "union_live_only": after, "shift": after - before,
                "sign_flipped": bool(np.sign(before) != np.sign(after)),
                "p_all": arm["all_cells"]["p_two_sided"],
                "p_union": arm["union_live_only"]["p_two_sided"]}
            entry = shifts["%s/%s" % (population, measure)]
            print("    %-26s %+.6f -> %+.6f (shift %+.6f, p %.4f -> %.4f)%s"
                  % ("%s/%s" % (population, measure), before, after, entry["shift"],
                     entry["p_all"], entry["p_union"],
                     "  SIGN FLIPPED" if entry["sign_flipped"] else ""))
    record["exclusion_effect"] = shifts

    primary = record["arms"]["mask_bearing"]["cka"]["union_live_only"]
    record["verdict"] = (
        "excluding every cell at the floor for ANY encoder removes %d of %d cells (%d of them "
        "inside the head). On what survives, the CKA inside-against-outside difference on "
        "mask-bearing frames is %+.6f against a spatial-permutation null of %+.6f (p = %.4f). %s"
        % (int(union_dead.sum()), GRID * GRID, int((union_dead & head).sum()),
           primary["observed"], primary["null_mean"], primary["p_two_sided"],
           "The null stands under the STRICTEST exclusion as well, so it is not an artefact of "
           "padding-driven agreement in the SAM-lineage encoders."
           if primary["p_two_sided"] >= 0.05 else
           "The null does NOT stand under the strict exclusion: the dead padding cells were "
           "masking a real spatial effect, and the agreement map must be rebuilt on live cells."))
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("VARIANCE_UNION_DONE")


if __name__ == "__main__":
    main()
