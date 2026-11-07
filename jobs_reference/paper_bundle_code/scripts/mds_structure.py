#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is there structure in the model space, and what is it organised by? Nine analyses, with nulls.

The map shows little obvious clustering. That is either a finding or a failure of the projection,
and the way to tell is to interrogate the DISSIMILARITY MATRIX directly -- where no stress value
intervenes -- and to attach a null to every claim.

**1 PERMUTATION NULLS on every grouping.** Separation is mean within-group similarity minus mean
between-group similarity. Labels are shuffled 10,000 times and the observed value is placed in that
null. The objective separation of +0.0296 currently has no null at all, and with twelve within-pairs
against ninety-nine it could sit anywhere.

**2 GROUPINGS BEYOND OBJECTIVE.** Architecture family, INPUT RESOLUTION, native grid size, feature
width and training domain. This project has found geometry effects repeatedly -- the analysed array
shape decodes the scanner at 0.999 -- so input resolution is the grouping most likely to be real,
and it has never been tested on the model space.

**3 NEAREST-NEIGHBOUR PURITY.** For each model, does its nearest neighbour share its label? No
threshold, no centroid, and the same permutation gives its null.

**4 HIERARCHICAL CLUSTERING with the COPHENETIC CORRELATION.** Asks whether the matrix has tree
structure at all, independent of any 2-D projection. A high cophenetic correlation means a
dendrogram is the better figure; a low one means there is no clean hierarchy and the paper should
say so.

**5 EIGENVALUE SPECTRUM of the double-centred matrix.** The effective dimensionality of the model
space, and the negative-eigenvalue mass that says how non-Euclidean the dissimilarity is.

**6 COORDINATES AGAINST EXTERNAL VARIABLES.** MDS axes are arbitrary in orientation, so a
correlation with a single axis would be meaningless. The multiple correlation R of regressing a
variable on BOTH coordinates is rotation-invariant, and that is what is reported. If position
tracks input resolution, the map is a resolution axis and the figure means something different
from what it appears to mean.

**7 CONVEX-HULL AREA per population**, normalised by the total configuration area, with a
permutation null over population labels. This is "area of agreement" made falsifiable.

**8 CONFIGURATION AGREEMENT ACROSS MEASURES.** Procrustes disparity between the maps produced by
Procrustes, mutual k-NN and RSA. Four measures agreeing on ordering is already known; this asks
whether they agree on GEOMETRY.

**9 INSIDE AGAINST RESIDUAL** configuration alignment, when the shared-space run is available. If
the residual map is a rotation of the inside map, the residual carries the same structure and the
paper's second claim weakens.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
DRAWS = 10000


def separation(similarity: np.ndarray, labels: list) -> float:
    size = len(labels)
    within, between = [], []
    for i, j in itertools.combinations(range(size), 2):
        (within if labels[i] == labels[j] else between).append(similarity[i, j])
    if not within or not between:
        return float("nan")
    return float(np.mean(within) - np.mean(between))


def purity(similarity: np.ndarray, labels: list) -> float:
    size = len(labels)
    masked = similarity.copy()
    np.fill_diagonal(masked, -np.inf)
    hits = [labels[int(np.argmax(masked[i]))] == labels[i] for i in range(size)]
    return float(np.mean(hits))


def permutation_null(similarity: np.ndarray, labels: list, statistic, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    observed = statistic(similarity, labels)
    draws = np.array([statistic(similarity, list(rng.permutation(labels)))
                      for _ in range(DRAWS)])
    exceed = int(np.sum(draws >= observed))
    return {"observed": observed, "null_mean": float(draws.mean()),
            "null_sd": float(draws.std(ddof=1)),
            "null_p95": float(np.percentile(draws, 95)),
            "p_value": float((exceed + 1) / (DRAWS + 1)),
            "z": float((observed - draws.mean()) / draws.std(ddof=1))
            if draws.std(ddof=1) > 0 else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--rsa-native", required=True)
    ap.add_argument("--rsa-mds", default=None)
    ap.add_argument("--figure-data", required=True)
    ap.add_argument("--ceilings", required=True)
    ap.add_argument("--shared", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.cluster.hierarchy import linkage, cophenet, dendrogram
    from scipy.spatial.distance import squareform
    from scipy.spatial import ConvexHull
    from scipy.stats import spearmanr
    from sklearn.linear_model import LinearRegression
    from sklearn.manifold import MDS

    from representation_analysis.config import Config
    from representation_analysis.encoders import registry

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    native = json.loads(Path(args.rsa_native).read_text())
    figure_data = json.loads(Path(args.figure_data).read_text())
    ceilings = json.loads(Path(args.ceilings).read_text()).get("ceilings", {})

    # ---- the 16-encoder similarity matrices, one per measure ----
    all_labels = source["labels"]
    position = {label: index for index, label in enumerate(all_labels)}
    keep = [position[name] for name in ENCODERS]
    matrices = {}
    for measure in ("procrustes", "mutual_knn"):
        full = 1.0 - np.asarray(source["maps"][measure]["dissimilarity"], dtype=float)
        matrices[measure] = full[np.ix_(keep, keep)]
    matrices["rsa"] = np.asarray(native["similarity_matrix"], dtype=float)
    print("16-encoder matrices: %s" % list(matrices), flush=True)

    # ---- external variables, read from the registry rather than assumed ----
    attributes, numeric = {}, {}
    for name in ENCODERS:
        spec = registry.get(name)
        grid = ceilings.get(name, {}).get("grid", [None, None])
        attributes[name] = {
            "objective": str(spec.objective),
            "architecture": str(spec.architecture),
            "domain": str(spec.domain),
            "family": str(spec.family),
            "input_side": int(spec.side),
            "native_grid": int(grid[0]) if grid[0] else None,
            "feature_width": int(spec.dim)}
        panel = figure_data["f3a"]["panel"]["per_encoder"].get(name, {})
        rank = [p for p in figure_data["f3b"]["panel"] if p["label"].endswith(":" + name)]
        numeric[name] = {
            "input_side": float(spec.side),
            "feature_width": float(spec.dim),
            "native_grid": float(grid[0]) if grid[0] else float("nan"),
            "competence": float(panel.get("competence") or float("nan")),
            "agreement": float(panel.get("agreement_mean_vs_others") or float("nan")),
            "effective_rank": float(rank[0]["effective_rank"]) if rank else float("nan"),
            "inside_share": float(rank[0]["observed"]) if rank else float("nan")}
    groupings = ["objective", "architecture", "domain", "family", "input_side", "native_grid"]
    record = {"design": __doc__, "n_encoders": len(ENCODERS), "draws": DRAWS,
              "attributes": attributes, "groupings": {}, "purity": {}, "spectrum": {},
              "external": {}, "hull": {}, "cross_measure": {}}

    print("\n================ 1-3: grouping separation and nearest-neighbour purity")
    print("  %-10s %-14s %9s %9s %8s %7s | %8s %8s %7s"
          % ("measure", "grouping", "separation", "null mean", "z", "p", "purity", "null", "p"))
    for measure, matrix in matrices.items():
        for grouping in groupings:
            labels = [attributes[name][grouping] for name in ENCODERS]
            if len(set(labels)) < 2 or len(set(labels)) == len(labels):
                continue
            sep = permutation_null(matrix, labels, separation, args.seed)
            pur = permutation_null(matrix, labels, purity, args.seed + 1)
            record["groupings"].setdefault(measure, {})[grouping] = sep
            record["purity"].setdefault(measure, {})[grouping] = pur
            print("  %-10s %-14s %9.4f %9.4f %8.2f %7.4f | %8.3f %8.3f %7.4f"
                  % (measure, grouping, sep["observed"], sep["null_mean"], sep["z"],
                     sep["p_value"], pur["observed"], pur["null_mean"], pur["p_value"]))

    print("\n================ 4: hierarchy")
    for measure, matrix in matrices.items():
        distance = 1.0 - matrix
        np.fill_diagonal(distance, 0.0)
        condensed = squareform(np.clip(distance, 0, None), checks=False)
        tree = linkage(condensed, method="average")
        cophenetic = float(cophenet(tree, condensed)[0])
        record.setdefault("hierarchy", {})[measure] = {
            "cophenetic_correlation": cophenetic,
            "reading": "above ~0.8 the matrix is well described by a tree and a dendrogram is the "
                       "better figure; below, there is no clean hierarchy"}
        print("  %-12s cophenetic correlation %.4f" % (measure, cophenetic))

    print("\n================ 5: effective dimensionality")
    for measure, matrix in matrices.items():
        distance = 1.0 - matrix
        np.fill_diagonal(distance, 0.0)
        size = len(ENCODERS)
        centring = np.eye(size) - np.ones((size, size)) / size
        gram = -0.5 * centring @ (distance ** 2) @ centring
        values = np.sort(np.linalg.eigvalsh(gram))[::-1]
        positive = values[values > 0]
        cumulative = np.cumsum(positive) / positive.sum()
        record["spectrum"][measure] = {
            "eigenvalues": [float(v) for v in values[:10]],
            "cumulative_variance": [float(v) for v in cumulative[:10]],
            "dimensions_for_80pc": int(np.searchsorted(cumulative, 0.80) + 1),
            "dimensions_for_90pc": int(np.searchsorted(cumulative, 0.90) + 1),
            "negative_mass": float(np.abs(values[values < 0]).sum() / np.abs(values).sum())}
        block = record["spectrum"][measure]
        print("  %-12s 2-D %.3f, 80%% at %d dims, 90%% at %d dims, negative mass %.3f"
              % (measure, cumulative[1], block["dimensions_for_80pc"],
                 block["dimensions_for_90pc"], block["negative_mass"]))

    print("\n================ 6: coordinates against external variables")
    configurations = {}
    for measure, matrix in matrices.items():
        distance = 1.0 - matrix
        np.fill_diagonal(distance, 0.0)
        model = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed,
                    n_init=8, max_iter=600, metric=True)
        configurations[measure] = model.fit_transform(distance)
    variables = ["input_side", "feature_width", "native_grid", "competence", "agreement",
                 "effective_rank", "inside_share"]
    print("  %-12s %s" % ("measure", "".join("%16s" % v[:15] for v in variables)))
    for measure, coordinates in configurations.items():
        row = {}
        for variable in variables:
            target = np.array([numeric[name][variable] for name in ENCODERS])
            good = np.isfinite(target)
            if good.sum() < 5:
                row[variable] = None
                continue
            fit = LinearRegression().fit(coordinates[good], target[good])
            predicted = fit.predict(coordinates[good])
            # Multiple R against BOTH coordinates: rotation-invariant, which a single-axis
            # correlation would not be.
            r = float(np.sqrt(max(0.0, 1.0 - np.var(target[good] - predicted)
                                  / np.var(target[good]))))
            rng = np.random.default_rng(args.seed + 7)
            null = []
            for _ in range(1000):
                shuffled = rng.permutation(target[good])
                fitted = LinearRegression().fit(coordinates[good], shuffled)
                null.append(np.sqrt(max(0.0, 1.0 - np.var(shuffled - fitted.predict(
                    coordinates[good])) / np.var(shuffled))))
            row[variable] = {"multiple_r": r, "null_mean": float(np.mean(null)),
                             "p_value": float((np.sum(np.array(null) >= r) + 1) / 1001)}
        record["external"][measure] = row
        print("  %-12s %s" % (measure, "".join(
            "%16s" % ("%.3f (p%.3f)" % (row[v]["multiple_r"], row[v]["p_value"])
                      if row[v] else "n/a") for v in variables)))

    print("\n================ 7: convex-hull area by population (40 models)")
    full_procrustes = 1.0 - np.asarray(source["maps"]["procrustes"]["dissimilarity"], dtype=float)
    meta = source["meta"]
    distance = 1.0 - full_procrustes
    np.fill_diagonal(distance, 0.0)
    whole = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed,
                n_init=8, max_iter=600, metric=True).fit_transform(distance)
    total = ConvexHull(whole).volume
    populations = {}
    rng = np.random.default_rng(args.seed + 11)
    for population in ("panel", "autoencoder", "twin"):
        members = [index for index, label in enumerate(all_labels)
                   if meta[label]["population"] == population]
        if len(members) < 3:
            continue
        area = ConvexHull(whole[members]).volume / total
        null = []
        for _ in range(2000):
            picked = rng.choice(len(all_labels), size=len(members), replace=False)
            null.append(ConvexHull(whole[picked]).volume / total)
        populations[population] = {
            "share_of_total_area": float(area), "n": len(members),
            "null_mean": float(np.mean(null)),
            "p_value": float((np.sum(np.array(null) <= area) + 1) / 2001)}
        print("  %-12s area share %.4f  null %.4f  p(tighter) %.4f  n=%d"
              % (population, area, np.mean(null), populations[population]["p_value"],
                 len(members)))
    record["hull"] = populations

    print("\n================ 8: do the measures agree on GEOMETRY?")
    from scipy.spatial import procrustes as procrustes_align
    for first, second in itertools.combinations(configurations, 2):
        _, _, disparity = procrustes_align(configurations[first], configurations[second])
        rho = spearmanr((1 - matrices[first])[np.triu_indices(16, 1)],
                        (1 - matrices[second])[np.triu_indices(16, 1)])[0]
        record["cross_measure"]["%s_vs_%s" % (first, second)] = {
            "procrustes_disparity": float(disparity),
            "pairwise_rank_correlation": float(rho)}
        print("  %-12s vs %-12s configuration disparity %.4f, pair rank correlation %+.4f"
              % (first, second, disparity, rho))

    if args.shared and Path(args.shared).exists():
        shared = json.loads(Path(args.shared).read_text())
        inside = np.asarray(shared["embeddings"]["inside"]["coordinates"])
        residual = np.asarray(shared["embeddings"]["residual"]["coordinates"])
        _, _, disparity = procrustes_align(inside, residual)
        record["inside_vs_residual"] = {
            "procrustes_disparity": float(disparity),
            "reading": "near 0 means the residual map is a rotation of the inside map and carries "
                       "the same structure; near 1 means they are unrelated spaces"}
        print("\n================ 9: inside against residual configuration")
        print("  disparity %.4f" % disparity)
    else:
        record["inside_vs_residual"] = {"status": "shared-space run not available yet"}

    # ================ figures ================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, 3, figsize=(14.0, 8.2), constrained_layout=True)

    axis = axes[0, 0]
    for measure in matrices:
        cumulative = record["spectrum"][measure]["cumulative_variance"]
        axis.plot(range(1, len(cumulative) + 1), cumulative, "o-", markersize=3.5, label=measure)
    axis.axhline(0.8, color="0.6", linewidth=0.7, linestyle=":")
    axis.axhline(0.9, color="0.6", linewidth=0.7, linestyle="--")
    axis.set_xlabel("dimension")
    axis.set_ylabel("cumulative variance")
    axis.set_title("effective dimensionality", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6.4)
    axis.grid(True, linewidth=0.3, alpha=0.35)

    axis = axes[0, 1]
    names = [g for g in groupings if g in record["groupings"]["procrustes"]]
    width = 0.26
    for offset, measure in zip((-width, 0, width), matrices):
        values = [record["groupings"][measure][g]["observed"] for g in names]
        nulls = [record["groupings"][measure][g]["null_p95"] for g in names]
        axis.bar(np.arange(len(names)) + offset, values, width, label=measure)
        axis.plot(np.arange(len(names)) + offset, nulls, "_", color="0.2", markersize=9)
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(names, rotation=30, ha="right", fontsize=6.4)
    axis.set_ylabel("within minus between")
    axis.set_title("grouping separation; dashes are the null 95th percentile", fontsize=8.5)
    axis.legend(frameon=False, fontsize=6.4)
    axis.grid(True, axis="y", linewidth=0.3, alpha=0.35)

    axis = axes[0, 2]
    for offset, measure in zip((-width, 0, width), matrices):
        values = [record["purity"][measure][g]["observed"] for g in names]
        nulls = [record["purity"][measure][g]["null_mean"] for g in names]
        axis.bar(np.arange(len(names)) + offset, values, width, label=measure)
        axis.plot(np.arange(len(names)) + offset, nulls, "_", color="0.2", markersize=9)
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(names, rotation=30, ha="right", fontsize=6.4)
    axis.set_ylabel("nearest-neighbour purity")
    axis.set_title("purity; dashes are the null mean", fontsize=8.5)
    axis.grid(True, axis="y", linewidth=0.3, alpha=0.35)

    axis = axes[1, 0]
    distance = 1.0 - matrices["procrustes"]
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(np.clip(distance, 0, None), checks=False), method="average")
    dendrogram(tree, labels=list(ENCODERS), ax=axis, leaf_font_size=6.0,
               color_threshold=0, above_threshold_color="0.4")
    axis.set_title("Procrustes dendrogram, cophenetic %.3f"
                   % record["hierarchy"]["procrustes"]["cophenetic_correlation"], fontsize=8.5)
    axis.tick_params(axis="x", rotation=90)

    axis = axes[1, 1]
    grid = np.array([[record["external"][m][v]["multiple_r"] if record["external"][m][v] else
                      np.nan for v in variables] for m in matrices])
    image = axis.imshow(grid, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(variables)))
    axis.set_xticklabels(variables, rotation=35, ha="right", fontsize=6.2)
    axis.set_yticks(range(len(matrices)))
    axis.set_yticklabels(list(matrices), fontsize=6.6)
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            if np.isfinite(grid[row, column]):
                axis.text(column, row, "%.2f" % grid[row, column], ha="center", va="center",
                          fontsize=5.8, color="white")
    axis.set_title("multiple R of position against each variable", fontsize=8.5)
    figure.colorbar(image, ax=axis, fraction=0.04)

    axis = axes[1, 2]
    if populations:
        names_p = list(populations)
        axis.bar(range(len(names_p)), [populations[p]["share_of_total_area"] for p in names_p],
                 0.5, color="#1f4e79")
        axis.plot(range(len(names_p)), [populations[p]["null_mean"] for p in names_p], "_",
                  color="0.2", markersize=14)
        axis.set_xticks(range(len(names_p)))
        axis.set_xticklabels(names_p, fontsize=6.8)
        axis.set_ylabel("convex-hull area / total")
        axis.set_title("population spread; dashes are the null mean", fontsize=8.5)
        axis.grid(True, axis="y", linewidth=0.3, alpha=0.35)

    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_structure.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_mds_structure" % args.out)
    print("MDS_STRUCTURE_DONE")


if __name__ == "__main__":
    main()
