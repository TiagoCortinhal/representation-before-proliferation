#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The capacity figure: three curves on one parameter axis, plus the band-restricted comparison.

Built from the retained per-pair cells rather than by rerunning the ladder -- which is what "save
every cell" was for.

**Three things on one capacity axis.**

1. **autoencoder against autoencoder** -- the ONLY clean capacity measurement, because capacity is
   the only thing varying: same data, same objective, same architecture.
2. **autoencoder against the panel** -- reported TWICE. As the mean over all sixteen, and
   restricted to the ELEVEN encoders inside the 85.7M-89.7M band. The restricted version is the
   homogeneous comparison population, so **if the two curves differ it is the four edge encoders
   doing it**, and that has to be visible rather than averaged away.
3. **the panel's own internal agreement** -- drawn as a BAND over its sixteen values, not a single
   line, because eleven of them are stacked at one capacity and a line would imply a spread the
   panel does not have.

**The combined curve crosses a training-data and objective boundary.** The autoencoders are
in-domain and single-objective; the panel is neither. So curve 2 is not a capacity measurement at
all, and the figure says so in its caption rather than leaving the reader to assume otherwise.

**Two axes, not interchangeable.** Parameter count is capacity; holdout MSE is what the capacity
achieved. The ladder spans 6x in parameters and 3.3x in reconstruction, so both are drawn.

PDF is primary: PNG rendering on this project is not byte-reproducible across environments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BAND = (85_000_000, 90_000_000)
"""The homogeneous capacity band. Eleven of sixteen panel encoders sit inside 85.7M-89.7M."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ladder-json", required=True)
    ap.add_argument("--measure", default="mutual_knn", choices=("mutual_knn", "cka"))
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    record = json.loads(Path(args.ladder_json).read_text())
    matrices = record["matrices"]
    axis = record["capacity_axis"]
    panel_params = axis["panel_parameters"]
    if not isinstance(panel_params, dict) or "error" in panel_params:
        raise SystemExit("REFUSING: panel parameter counts absent from the ladder record (%s). "
                         "The capacity axis cannot be drawn without them."
                         % panel_params.get("error", "missing"))

    widths = sorted(int(w) for w in axis["autoencoder_parameters"])
    ae_params = [axis["autoencoder_parameters"][str(w)] for w in widths]
    ae_mse = [axis["autoencoder_holdout_mse"][str(w)] for w in widths]

    band = sorted(e for e, p in panel_params.items() if BAND[0] <= p <= BAND[1])
    outside = sorted(e for e in panel_params if e not in band)
    print("band %0.1fM-%0.1fM holds %d of %d panel encoders" % (BAND[0] / 1e6, BAND[1] / 1e6,
                                                                len(band), len(panel_params)))
    print("  inside : %s" % band)
    print("  outside: %s" % ", ".join("%s (%.1fM)" % (e, panel_params[e] / 1e6)
                                      for e in outside))

    measure = args.measure
    all_sixteen, band_eleven = [], []
    for width in widths:
        cells = matrices["ae_vs_panel"][str(width)]
        all_sixteen.append(float(np.mean([cells[e][measure] for e in cells])))
        band_eleven.append(float(np.mean([cells[e][measure] for e in band])))
    among = []
    for width in widths:
        partners = [v[measure] for key, v in matrices["ae_vs_ae"].items()
                    if str(width) in key.split("|")]
        among.append(float(np.mean(partners)) if partners else float("nan"))
    panel_values = [matrices["panel_internal_mean"][e][measure] for e in panel_params]

    summary = {"measure": measure, "widths": widths, "parameters": ae_params,
               "holdout_mse": ae_mse,
               "band": {"low": BAND[0], "high": BAND[1], "inside": band, "outside": outside,
                        "n_inside": len(band), "n_outside": len(outside)},
               "ae_vs_panel_all16": all_sixteen,
               "ae_vs_panel_band11": band_eleven,
               "ae_vs_ae_mean": among,
               "panel_internal": {"values": panel_values,
                                  "mean": float(np.mean(panel_values)),
                                  "min": float(np.min(panel_values)),
                                  "max": float(np.max(panel_values))},
               "clean_capacity_curve": "ae_vs_ae_mean only; the panel curves cross a "
                                       "training-data and objective boundary"}
    difference = [a - b for a, b in zip(all_sixteen, band_eleven)]
    summary["all16_minus_band11"] = difference
    summary["edge_encoders_matter"] = bool(max(abs(d) for d in difference) > 0.01)

    print("\\n  %-8s %12s %12s %14s %14s %14s %12s"
          % ("width", "parameters", "holdout MSE", "AE-vs-AE", "AE-vs-panel16",
             "AE-vs-band11", "difference"))
    for index, width in enumerate(widths):
        print("  %-8d %12d %12.6f %14.6f %14.6f %14.6f %+12.6f"
              % (width, ae_params[index], ae_mse[index], among[index],
                 all_sixteen[index], band_eleven[index], difference[index]))
    print("\\n  panel internal agreement over its 16 values: mean %.6f [%.6f, %.6f]"
          % (summary["panel_internal"]["mean"], summary["panel_internal"]["min"],
             summary["panel_internal"]["max"]))
    print("  do the four edge encoders change the curve? %s (max |difference| %.6f)"
          % (summary["edge_encoders_matter"], max(abs(d) for d in difference)))

    plt.rcParams.update({"font.size": 8, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)
    for panel_index, (x_values, x_label, log) in enumerate(
            ((ae_params, "parameters", True), (ae_mse, "held-out reconstruction MSE", False))):
        axis_now = axes[panel_index]
        axis_now.axhspan(summary["panel_internal"]["min"], summary["panel_internal"]["max"],
                         color="0.75", alpha=0.35, linewidth=0,
                         label="panel internal (16 values)")
        axis_now.axhline(summary["panel_internal"]["mean"], color="0.35", linewidth=0.9,
                         linestyle="--")
        axis_now.plot(x_values, among, "o-", color="#1f4e79", linewidth=1.8,
                      label="AE vs AE (clean capacity test)")
        axis_now.plot(x_values, all_sixteen, "s-", color="#c0504d", linewidth=1.5,
                      label="AE vs panel, all 16")
        axis_now.plot(x_values, band_eleven, "^--", color="#e08214", linewidth=1.3,
                      label="AE vs panel, band of 11")
        if log:
            axis_now.set_xscale("log")
            for value in sorted(panel_params.values()):
                axis_now.axvline(value, color="0.85", linewidth=0.6, zorder=0)
        axis_now.set_xlabel(x_label)
        axis_now.set_ylabel("%s agreement" % measure.replace("_", " "))
        axis_now.grid(True, linewidth=0.3, alpha=0.4)
    axes[0].legend(frameon=False, fontsize=6.3, loc="best")
    axes[0].set_title("capacity axis: parameters (grey lines = panel encoders)", fontsize=8.5)
    axes[1].set_title("what the capacity achieved", fontsize=8.5)
    figure.suptitle("Only the AE-vs-AE curve is a clean capacity measurement; the panel curves "
                    "cross a training-data and objective boundary", fontsize=8)
    for extension in ("pdf", "png"):
        figure.savefig("%s_capacity.%s" % (args.out_prefix, extension), bbox_inches="tight")
    plt.close(figure)
    print("\\nwrote %s_capacity.pdf and .png" % args.out_prefix)

    Path("%s_capacity.json" % args.out_prefix).write_text(json.dumps(summary, indent=1))
    print("wrote %s_capacity.json" % args.out_prefix)
    print("LADDER_FIGURE_DONE")


if __name__ == "__main__":
    main()
