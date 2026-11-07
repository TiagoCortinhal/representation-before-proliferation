#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The agreement-vs-k curves as the primary output. 2 x 2: measure by space, plus a raw companion.

Replaces the table of selected k. The two k values we had been quoting -- CKNNA at its maximum and
mutual k-NN at the largest k we ran -- were both chosen AFTER seeing the numbers and neither had a
stated reason, which is picking favourable points.

**Mutual k-NN is plotted as ENRICHMENT over chance.** Its chance rate is k/(n-1) and rises linearly
with k, so the raw curve climbs for a reason that has nothing to do with agreement. Plotting raw
alone would mislead in precisely the direction that flatters the hypothesis. Raw is kept as a
companion figure so the shape is still inspectable.

**CKNNA is plotted raw, because it has no analytic chance rate.** That asymmetry between the two
rows is stated in the caption rather than hidden by forcing both onto one axis.

Bands are the 10th-90th percentile ACROSS PAIRS, not a standard error: the per-pair distribution is
the quantity of interest (111 cross pairs, 9 same) and it is visibly skewed, so a symmetric
interval would misdescribe it. The median is drawn with the mean so a single outlying pair cannot
pass for the typical one.

PDF is the primary artefact. On this project PNG rendering is not byte-reproducible across
environments -- it depends on the FreeType version -- while the PDF is environment-independent, so
the PDF is what any check runs against.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPACE_LABEL = {"unwhitened": "analysis space (150 PCs, unwhitened)",
               "whitened": "whitened space (150 PCs)"}
CROSS = "#1f4e79"
SAME = "#c0504d"


def series(block: dict, ks: list, measure: str, field: str, space: str):
    """Per-k mean, median and 10-90 band of the per-pair values for one block."""
    mean, median, low, high, present = [], [], [], [], []
    for k in ks:
        entry = block["spaces"][space]["ks"][str(k)]
        if measure == "cknna" and not isinstance(entry.get("cknna"), dict):
            continue
        cells = entry["cells"]
        same_block = field == "same"
        values = []
        for key, cell in cells.items():
            left, right = key.split("|", 1)
            is_same = block["architecture_of"][left] == block["architecture_of"][right]
            if is_same != same_block:
                continue
            value = cell[measure]
            if value is None:
                continue
            values.append(float(value))
        if not values:
            continue
        array = np.asarray(values)
        if measure == "mutual_knn":
            array = array / entry["chance"]
        present.append(k)
        mean.append(array.mean())
        median.append(np.median(array))
        low.append(np.quantile(array, 0.10))
        high.append(np.quantile(array, 0.90))
    return (np.asarray(present), np.asarray(mean), np.asarray(median),
            np.asarray(low), np.asarray(high))


def draw(axis, block, ks, measure, space, ylabel, reference_k):
    for field, colour, label in (("cross", CROSS, "cross-architecture (111 pairs)"),
                                 ("same", SAME, "same-architecture (9 pairs)")):
        k_present, mean, median, low, high = series(block, ks, measure, field, space)
        if not len(k_present):
            continue
        axis.fill_between(k_present, low, high, color=colour, alpha=0.15, linewidth=0)
        axis.plot(k_present, mean, color=colour, linewidth=1.8, label=label)
        axis.plot(k_present, median, color=colour, linewidth=0.9, linestyle=":")
    if reference_k is not None:
        axis.axvline(reference_k, color="0.45", linewidth=0.8, linestyle="--")
        axis.annotate("reference k = %d" % reference_k, xy=(reference_k, 0.02),
                      xycoords=("data", "axes fraction"), rotation=90,
                      fontsize=6.5, color="0.35", ha="right", va="bottom")
    axis.set_xlabel("k (neighbours)")
    axis.set_ylabel(ylabel)
    axis.set_xlim(min(ks), max(ks))
    axis.grid(True, linewidth=0.3, alpha=0.4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--knn-json", required=True)
    ap.add_argument("--architecture-json", required=True,
                    help="corrected_matrix.json, for the per-encoder architecture map")
    ap.add_argument("--reference-k", type=int, default=10)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    block = json.loads(Path(args.knn_json).read_text())
    block["architecture_of"] = json.loads(
        Path(args.architecture_json).read_text())["architecture"]
    ks = sorted(int(k) for k in block["spaces"]["unwhitened"]["ks"])
    print("k values present: %d, from %d to %d" % (len(ks), min(ks), max(ks)))

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False})

    # ---- primary: 2 x 2, rows = measure, columns = space ----
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    for column, space in enumerate(("unwhitened", "whitened")):
        draw(axes[0, column], block, ks, "mutual_knn", space,
             "mutual k-NN enrichment over chance", args.reference_k)
        axes[0, column].set_title("%s\nmutual k-NN (enrichment)" % SPACE_LABEL[space])
        # Labelled, because an unlabelled line at 1.0 is not a chance curve to a reader. In
        # enrichment space chance IS 1.0 by construction; the companion figure draws the raw
        # chance rate k/(n-1) against k for the same reason.
        axes[0, column].axhline(1.0, color="0.2", linewidth=0.7,
                                label="chance (enrichment = 1)")
        draw(axes[1, column], block, ks, "cknna", space, "CKNNA (raw)", args.reference_k)
        axes[1, column].set_title("CKNNA (raw, no analytic chance rate)")
    axes[0, 0].legend(frameon=False, fontsize=6.8, loc="best")
    figure.suptitle("Agreement against neighbourhood size k, all 120 pairs", fontsize=9.5)
    for extension in ("pdf", "png"):
        figure.savefig("%s_curves.%s" % (args.out_prefix, extension), bbox_inches="tight")
    plt.close(figure)
    print("wrote %s_curves.pdf and .png" % args.out_prefix)

    # ---- companion: mutual k-NN RAW, both spaces ----
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for column, space in enumerate(("unwhitened", "whitened")):
        # Raw is read straight from the stored block means rather than re-derived from the cells,
        # so the companion panel cannot drift from the numbers in the result file.
        for field, colour, label in (("cross_architecture", CROSS, "cross-architecture"),
                                     ("same_architecture", SAME, "same-architecture")):
            values = [block["spaces"][space]["ks"][str(k)]["mutual_knn"][field]["mean"]
                      for k in ks]
            axes[column].plot(ks, values, color=colour, linewidth=1.8, label=label)
        chance = [block["spaces"][space]["ks"][str(k)]["chance"] for k in ks]
        axes[column].plot(ks, chance, color="0.3", linewidth=1.0, linestyle="--",
                          label="chance = k/(n-1)")
        axes[column].set_xlabel("k (neighbours)")
        axes[column].set_ylabel("mutual k-NN (raw)")
        axes[column].set_title(SPACE_LABEL[space])
        axes[column].set_xlim(min(ks), max(ks))
        axes[column].grid(True, linewidth=0.3, alpha=0.4)
    axes[0].legend(frameon=False, fontsize=6.8, loc="best")
    figure.suptitle("Companion: raw mutual k-NN rises with k because chance does", fontsize=9.5)
    for extension in ("pdf", "png"):
        figure.savefig("%s_raw.%s" % (args.out_prefix, extension), bbox_inches="tight")
    plt.close(figure)
    print("wrote %s_raw.pdf and .png" % args.out_prefix)

    # ---- the shape, described numerically so the text need quote no single k ----
    shape = {}
    for space in ("unwhitened", "whitened"):
        for measure, label in (("mutual_knn", "enrichment"), ("cknna", "raw")):
            k_present, mean, _median, _low, _high = series(block, ks, measure, "cross", space)
            if not len(k_present):
                continue
            peak = int(k_present[int(np.argmax(mean))])
            shape["%s|%s" % (measure, space)] = {
                "quantity": label,
                "k_min": int(k_present.min()), "k_max": int(k_present.max()),
                "value_at_k_min": float(mean[0]), "value_at_k_max": float(mean[-1]),
                "argmax_k": peak, "max_value": float(mean.max()),
                "monotone_increasing": bool(np.all(np.diff(mean) >= -1e-12)),
                "monotone_decreasing": bool(np.all(np.diff(mean) <= 1e-12)),
                "n_local_maxima": int(sum(1 for i in range(1, len(mean) - 1)
                                          if mean[i] > mean[i - 1] and mean[i] > mean[i + 1])),
            }
            entry = shape["%s|%s" % (measure, space)]
            print("  %-12s %-12s %s: %.6f at k=%d -> %.6f at k=%d, argmax k=%d, "
                  "monotone up %s down %s, interior maxima %d"
                  % (measure, space, label, entry["value_at_k_min"], entry["k_min"],
                     entry["value_at_k_max"], entry["k_max"], entry["argmax_k"],
                     entry["monotone_increasing"], entry["monotone_decreasing"],
                     entry["n_local_maxima"]))
    Path("%s_shape.json" % args.out_prefix).write_text(json.dumps(shape, indent=1))
    print("wrote %s_shape.json" % args.out_prefix)
    print("FIGURE_KNN_DONE")


if __name__ == "__main__":
    main()
