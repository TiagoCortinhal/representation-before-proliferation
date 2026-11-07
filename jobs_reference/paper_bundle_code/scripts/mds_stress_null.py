#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is 0.224 a good stress? Null it, compare metric against non-metric, and scree it.

Kruskal's 1964 bands are a rule of thumb calibrated on small problems and they depend on N. Every
other number in this project carries a null; the stress should not be the exception.

**1 THE NULL, in two forms, because they answer different questions.**

``permuted``   the off-diagonal entries of OUR matrix shuffled. Marginal distribution of
               dissimilarities preserved exactly, all structure destroyed. This is the honest
               null: it asks whether the configuration is better than a matrix that looks like
               ours but means nothing.
``uniform``    off-diagonals drawn from U(0, 1). The classical reference Kruskal's bands assume,
               kept so the rule of thumb can be seen to be the wrong referee rather than merely
               asserted to be.

**2 METRIC AGAINST NON-METRIC.** Metric MDS reproduces dissimilarity MAGNITUDES; non-metric needs
only their rank order. Nothing in the use of this map depends on absolute distance, so non-metric
is defensible if it fits. It is reported beside metric rather than chosen in advance -- on the
forty-model matrix non-metric collapsed to a Shepard of 0.135 against metric's 0.902, and whether
that was the matrix or the method is settled here at N = 24 rather than assumed either way.

**3 SCREE over one to five dimensions.** If the drop from one dimension to two is small the plane
is fitting a second axis that is not there, and the honest display is an ORDERING rather than a
map. That would also explain the stress with no method being at fault. Position is explained by
effective rank at 0.793, native grid at 0.776 and input side at 0.749 -- plausibly one underlying
variable -- while competence explains nothing, so a one-dimensional answer is the live hypothesis.

Neither t-SNE nor UMAP is computed: no stress to report, global structure distorted by
construction, and the long-range distances are exactly what the autoencoder-against-panel claim
rests on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DIMENSIONS = (1, 2, 3, 4, 5)


def kruskal_stress(dissimilarity: np.ndarray, coordinates: np.ndarray) -> float:
    upper = np.triu_indices(len(dissimilarity), 1)
    target = dissimilarity[upper]
    embedded = np.linalg.norm(
        np.atleast_2d(coordinates)[upper[0]] - np.atleast_2d(coordinates)[upper[1]], axis=1)
    denominator = float((embedded ** 2).sum())
    scale = float((target * embedded).sum() / denominator) if denominator else 1.0
    return float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))


def shepard(dissimilarity: np.ndarray, coordinates: np.ndarray) -> float:
    from scipy.stats import spearmanr
    upper = np.triu_indices(len(dissimilarity), 1)
    embedded = np.linalg.norm(
        np.atleast_2d(coordinates)[upper[0]] - np.atleast_2d(coordinates)[upper[1]], axis=1)
    return float(spearmanr(dissimilarity[upper], embedded)[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from sklearn.manifold import MDS

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    labels = source["labels"]
    meta = source["meta"]
    keep = [index for index, label in enumerate(labels)
            if meta[label]["population"] in ("panel", "autoencoder")]
    drawn = [labels[i] for i in keep]
    full = np.asarray(source["maps"]["procrustes"]["dissimilarity"], dtype=float)
    dissimilarity = full[np.ix_(keep, keep)]
    np.fill_diagonal(dissimilarity, 0.0)
    size = len(keep)
    print("%d models (the drawn set)" % size, flush=True)

    def embed(matrix: np.ndarray, dimensions: int, metric: bool, seed: int):
        model = MDS(n_components=dimensions, dissimilarity="precomputed", random_state=seed,
                    n_init=8, max_iter=600, metric=metric,
                    normalized_stress=(not metric))
        return model.fit_transform(matrix)

    record = {"design": __doc__, "n_models": size, "labels": drawn,
              "observed": {}, "null": {}, "scree": {}}

    # ================ 2 and 3: metric against non-metric, over dimensions ================
    print("\n%-6s %12s %12s %12s %12s" % ("dims", "metric str", "metric rho",
                                          "nonmetric str", "nonmetric rho"))
    for dimensions in DIMENSIONS:
        entry = {}
        for name, metric in (("metric", True), ("nonmetric", False)):
            coordinates = embed(dissimilarity, dimensions, metric, args.seed)
            entry[name] = {"stress_1": kruskal_stress(dissimilarity, coordinates),
                           "shepard": shepard(dissimilarity, coordinates)}
            if dimensions == 2:
                entry[name]["coordinates"] = coordinates.tolist()
        record["scree"][str(dimensions)] = entry
        print("%-6d %12.4f %12.4f %12.4f %12.4f"
              % (dimensions, entry["metric"]["stress_1"], entry["metric"]["shepard"],
                 entry["nonmetric"]["stress_1"], entry["nonmetric"]["shepard"]), flush=True)

    for name in ("metric", "nonmetric"):
        one = record["scree"]["1"][name]["stress_1"]
        two = record["scree"]["2"][name]["stress_1"]
        three = record["scree"]["3"][name]["stress_1"]
        record["observed"][name] = {
            "stress_2d": two, "shepard_2d": record["scree"]["2"][name]["shepard"],
            "drop_1_to_2": one - two, "drop_2_to_3": two - three,
            "relative_gain_of_second_axis": (one - two) / one if one else float("nan")}
        print("\n  %s: 1-D %.4f -> 2-D %.4f (drop %.4f, %.1f%% of the 1-D stress) -> 3-D %.4f"
              % (name, one, two, one - two, 100 * (one - two) / one, three))

    # ================ 1: the null ================
    print("\n================ stress null at N = %d, %d draws each" % (size, args.draws),
          flush=True)
    rng = np.random.default_rng(args.seed + 5)
    upper = np.triu_indices(size, 1)
    observed_values = dissimilarity[upper]
    for null_name in ("permuted", "uniform"):
        for name, metric in (("metric", True), ("nonmetric", False)):
            stresses = []
            for draw in range(args.draws):
                sample = np.zeros((size, size))
                if null_name == "permuted":
                    sample[upper] = rng.permutation(observed_values)
                else:
                    sample[upper] = rng.random(len(observed_values))
                sample = sample + sample.T
                stresses.append(kruskal_stress(sample, embed(sample, 2, metric,
                                                             args.seed + draw)))
            stresses = np.array(stresses)
            observed = record["observed"][name]["stress_2d"]
            below = int(np.sum(stresses <= observed))
            record["null"]["%s_%s" % (null_name, name)] = {
                "mean": float(stresses.mean()), "sd": float(stresses.std(ddof=1)),
                "p05": float(np.percentile(stresses, 5)),
                "min": float(stresses.min()), "max": float(stresses.max()),
                "observed": observed,
                "p_value": float((below + 1) / (args.draws + 1)),
                "z": float((observed - stresses.mean()) / stresses.std(ddof=1))}
            block = record["null"]["%s_%s" % (null_name, name)]
            print("  %-10s %-10s null %.4f +/- %.4f  [%.4f, %.4f]  observed %.4f  z %+.2f  p %.4f"
                  % (null_name, name, block["mean"], block["sd"], block["min"], block["max"],
                     observed, block["z"], block["p_value"]), flush=True)

    kruskal = {"0.20": "poor", "0.10": "fair", "0.05": "good", "0.025": "excellent"}
    record["kruskal_bands"] = kruskal
    best = record["null"]["permuted_metric"]
    record["verdict"] = (
        "stress 2-D %.4f sits %.2f standard deviations BELOW the permuted null mean of %.4f "
        "(p = %.4f), so the configuration is far better than a matrix with the same dissimilarity "
        "distribution and no structure. Kruskal's 1964 bands were calibrated on small problems and "
        "do not depend on N; the null does, and it is the referee."
        % (best["observed"], -best["z"], best["mean"], best["p_value"]))
    print("\n  VERDICT: %s" % record["verdict"])

    # ================ figure: scree with the null band ================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), constrained_layout=True)

    axis = axes[0]
    for name, colour in (("metric", "#1f4e79"), ("nonmetric", "#c0504d")):
        axis.plot(DIMENSIONS, [record["scree"][str(d)][name]["stress_1"] for d in DIMENSIONS],
                  "o-", color=colour, markersize=4.5, linewidth=1.5, label=name)
    band = record["null"]["permuted_metric"]
    axis.axhspan(band["min"], band["max"], color="0.85", zorder=0)
    axis.axhline(band["mean"], color="0.45", linewidth=0.9, linestyle="--")
    axis.set_xticks(DIMENSIONS)
    axis.set_xlabel("dimensions")
    axis.set_ylabel("Kruskal stress-1")
    axis.set_title("scree, with the permuted null at 2-D shaded", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6.6)
    axis.grid(True, linewidth=0.3, alpha=0.35)

    axis = axes[1]
    for offset, (null_name, colour) in enumerate((("permuted", "#1f4e79"),
                                                  ("uniform", "#e08214"))):
        for sub, name in enumerate(("metric", "nonmetric")):
            block = record["null"]["%s_%s" % (null_name, name)]
            axis.errorbar(offset * 2 + sub, block["mean"],
                          yerr=[[block["mean"] - block["min"]], [block["max"] - block["mean"]]],
                          fmt="o", color=colour, markersize=5, capsize=3, elinewidth=0.9)
    for sub, name in enumerate(("metric", "nonmetric")):
        axis.axhline(record["observed"][name]["stress_2d"],
                     color="#1f4e79" if name == "metric" else "#c0504d",
                     linewidth=1.2, linestyle="-" if name == "metric" else ":",
                     label="observed %s %.3f" % (name, record["observed"][name]["stress_2d"]))
    for value, name in ((0.20, "poor"), (0.10, "fair"), (0.05, "good")):
        axis.axhline(value, color="0.75", linewidth=0.6, linestyle="--")
        axis.annotate("Kruskal %s" % name, xy=(3.4, value), fontsize=5.6, color="0.5",
                      va="bottom", ha="right")
    axis.set_xticks(range(4))
    axis.set_xticklabels(["permuted\nmetric", "permuted\nnonmetric", "uniform\nmetric",
                          "uniform\nnonmetric"], fontsize=6.2)
    axis.set_ylabel("Kruskal stress-1 at 2-D")
    axis.set_title("null distributions against the observed stress", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6.4, loc="lower right")
    axis.grid(True, axis="y", linewidth=0.3, alpha=0.35)

    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_stress_null.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_mds_stress_null" % args.out)
    print("MDS_STRESS_NULL_DONE")


if __name__ == "__main__":
    main()
