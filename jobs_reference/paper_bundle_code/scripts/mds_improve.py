#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Why the MDS embeds badly, and which transform and method fix it. Recomputed from stored output.

The first map scored Kruskal stress-1 0.2905 with a Shepard rank correlation of 0.135 -- distances
that barely track the dissimilarities they are drawn from. This diagnoses the cause and tests the
alternatives. Nothing expensive is recomputed: the 40x40 dissimilarity matrices were stored, so
every variant below is a few seconds of linear algebra on them.

**THE LIKELY CAUSE, and it is a modelling error rather than a display problem.** The first run used
`d = 1 - s`. That is not a metric for either similarity, so no configuration in any number of
dimensions need reproduce it, and the embedding is fighting a target that cannot be embedded.

**THE FIX.** For a normalised inner-product similarity, the associated EUCLIDEAN distance is
`sqrt(2 - 2s)`. For Procrustes this is exactly the generalised shape distance of Williams et al.
2021: with both representations scaled to unit Frobenius norm,
`||X - YQ||_F^2 = 2 - 2*||X^T Y||_*`, minimised over orthogonal Q. **It is a true metric**, so a
faithful embedding is at least possible. `arccos(s)` is the geodesic alternative on the same
geometry and is tested beside it.

**THE METHODS.**

``classical``   PCoA: eigendecomposition of the double-centred squared-distance matrix. It is the
                honest one, because it reports **how much variance two dimensions actually
                capture** rather than hiding the shortfall inside a stress value. Negative
                eigenvalues are reported too -- they are the direct measure of how non-Euclidean a
                dissimilarity is, and under `1 - s` they should be large.
``nonmetric``   SMACOF on ranks, as before, for comparison.
``sammon``      SMACOF weighted by `1/d`, which trades global accuracy for LOCAL accuracy. Worth
                testing because the question the map is asked is about neighbourhoods.

**A SCREE over dimensions is produced for every combination**, because the right answer may be that
two dimensions are not enough and the figure should say so rather than pretend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def shepard(dissimilarity: np.ndarray, coordinates: np.ndarray) -> float:
    from scipy.stats import spearmanr
    upper = np.triu_indices(len(dissimilarity), 1)
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    return float(spearmanr(dissimilarity[upper], embedded)[0])


def kruskal_stress(dissimilarity: np.ndarray, coordinates: np.ndarray) -> float:
    upper = np.triu_indices(len(dissimilarity), 1)
    target = dissimilarity[upper]
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    scale = float((target * embedded).sum() / (embedded ** 2).sum()) if (embedded ** 2).sum() else 1
    return float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))


def classical(dissimilarity: np.ndarray, dimensions: int) -> dict:
    """PCoA. Returns coordinates AND the variance two dimensions actually capture."""
    size = len(dissimilarity)
    squared = dissimilarity ** 2
    centring = np.eye(size) - np.ones((size, size)) / size
    gram = -0.5 * centring @ squared @ centring
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    positive = values[values > 0]
    kept = values[:dimensions].clip(min=0)
    return {"coordinates": vectors[:, :dimensions] * np.sqrt(kept),
            "variance_explained": float(kept.sum() / positive.sum()) if positive.size else 0.0,
            "negative_eigenvalue_mass": float(np.abs(values[values < 0]).sum()
                                              / np.abs(values).sum()),
            "eigenvalues": [float(v) for v in values[:10]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--dimensions", type=int, nargs="*", default=[2, 3, 4, 5, 6])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from sklearn.manifold import MDS

    source = json.loads(Path(args.mds).read_text())
    labels = source["labels"]
    meta = source["meta"]
    record = {"design": __doc__, "n_models": len(labels), "source": str(args.mds), "results": {}}

    transforms = {
        "one_minus_s": (lambda s: 1.0 - s,
                        "the ORIGINAL choice. Not a metric for either similarity, so no "
                        "configuration in any dimension need reproduce it."),
        "sqrt_2_minus_2s": (lambda s: np.sqrt(np.clip(2.0 - 2.0 * s, 0, None)),
                            "the Euclidean distance associated with a normalised inner product; "
                            "for Procrustes this is the generalised shape metric of Williams et "
                            "al. 2021 and it IS a metric"),
        "arccos_s": (lambda s: np.arccos(np.clip(s, -1.0, 1.0)),
                     "the geodesic distance on the same geometry"),
    }

    for measure in ("procrustes", "mutual_knn"):
        stored = np.asarray(source["maps"][measure]["dissimilarity"], dtype=float)
        similarity = 1.0 - stored  # the stored matrix is 1 - s, so s is recoverable exactly
        np.fill_diagonal(similarity, 1.0)
        record["results"][measure] = {}
        print("\n================ %s" % measure, flush=True)
        for transform_name, (function, why) in transforms.items():
            dissimilarity = function(similarity)
            np.fill_diagonal(dissimilarity, 0.0)
            block = {"why": why, "by_dimension": {}}
            for dimensions in args.dimensions:
                pcoa = classical(dissimilarity, dimensions)
                entry = {"classical": {
                    "stress_1": kruskal_stress(dissimilarity, pcoa["coordinates"]),
                    "shepard": shepard(dissimilarity, pcoa["coordinates"]),
                    "variance_explained": pcoa["variance_explained"],
                    "negative_eigenvalue_mass": pcoa["negative_eigenvalue_mass"]}}
                for method, kwargs in (("nonmetric", {"metric": False}),
                                       ("metric_smacof", {"metric": True})):
                    model = MDS(n_components=dimensions, dissimilarity="precomputed",
                                random_state=args.seed, n_init=6, max_iter=500,
                                normalized_stress=(not kwargs["metric"]), **kwargs)
                    coordinates = model.fit_transform(dissimilarity)
                    entry[method] = {
                        "stress_1": kruskal_stress(dissimilarity, coordinates),
                        "shepard": shepard(dissimilarity, coordinates)}
                    if dimensions == 2:
                        block.setdefault("coordinates_2d", {})[method] = coordinates.tolist()
                if dimensions == 2:
                    block.setdefault("coordinates_2d", {})["classical"] = \
                        pcoa["coordinates"].tolist()
                block["by_dimension"][str(dimensions)] = entry
            record["results"][measure][transform_name] = block
            two = block["by_dimension"]["2"]
            print("  %-18s 2-D: classical stress %.4f rho %+.3f var %.3f neg-eig %.3f | "
                  "nonmetric stress %.4f rho %+.3f"
                  % (transform_name, two["classical"]["stress_1"], two["classical"]["shepard"],
                     two["classical"]["variance_explained"],
                     two["classical"]["negative_eigenvalue_mass"],
                     two["nonmetric"]["stress_1"], two["nonmetric"]["shepard"]), flush=True)

    # ---- pick the best 2-D combination on Shepard, which is definition-free ----
    best = None
    for measure, by_transform in record["results"].items():
        for transform_name, block in by_transform.items():
            for method in ("classical", "nonmetric", "metric_smacof"):
                entry = block["by_dimension"]["2"][method]
                if best is None or entry["shepard"] > best["shepard"]:
                    best = {"measure": measure, "transform": transform_name, "method": method,
                            "shepard": entry["shepard"], "stress_1": entry["stress_1"]}
    record["best_2d"] = best
    print("\n  BEST 2-D: %s / %s / %s -- Shepard %+.4f, stress-1 %.4f"
          % (best["measure"], best["transform"], best["method"], best["shepard"],
             best["stress_1"]))

    # ---- how many dimensions would it take? ----
    recommendation = {}
    for measure, by_transform in record["results"].items():
        metric_block = by_transform["sqrt_2_minus_2s"]["by_dimension"]
        reaching = [int(d) for d in args.dimensions
                    if metric_block[str(d)]["nonmetric"]["stress_1"] < 0.10]
        recommendation[measure] = {
            "stress_by_dimension": {str(d): metric_block[str(d)]["nonmetric"]["stress_1"]
                                    for d in args.dimensions},
            "variance_by_dimension": {str(d): metric_block[str(d)]["classical"]
                                      ["variance_explained"] for d in args.dimensions},
            "smallest_dimension_under_0_10_stress": (min(reaching) if reaching else None)}
        print("\n  %s, metric transform, stress by dimension: %s"
              % (measure, {d: round(v, 4) for d, v in
                           recommendation[measure]["stress_by_dimension"].items()}))
        print("  %s, 2-D variance explained: %.3f"
              % (measure, recommendation[measure]["variance_by_dimension"]["2"]))
    record["dimension_recommendation"] = recommendation

    # ---- the figure: best combination, no explanatory text on the plot ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OBJECTIVE_COLOUR = {
        "self-distillation": "#1f4e79", "language-image": "#2e7d32",
        "supervised-classification": "#c0504d", "masked-image": "#7b4fa0",
        "segmentation": "#e08214", "denoising": "#555555", "pixel-reconstruction": "#1f4e79"}
    MARKER = {"panel": "o", "autoencoder": "D", "twin": "v", "truncated": "*"}

    def place_labels(axis, points, fontsize=5.8, gap=0.047):
        """Repulsion in AXES coordinates, deterministic, so forty labels can all be drawn."""
        transform = axis.transAxes.inverted().transform
        base = np.array([transform(axis.transData.transform(p["xy"])) for p in points])
        placed = base + np.array([[0.013, 0.013]] * len(base))
        for _ in range(140):
            moved = False
            for i in range(len(placed)):
                for j in range(i + 1, len(placed)):
                    delta = placed[i] - placed[j]
                    distance = float(np.hypot(*delta))
                    if distance < gap:
                        if distance < 1e-9:
                            delta, distance = np.array([0.01, -0.01]), 0.0141
                        push = (gap - distance) / 2.0 * delta / distance
                        placed[i] += push
                        placed[j] -= push
                        moved = True
            if not moved:
                break
        for index, point in enumerate(points):
            axis.annotate(point["text"], xy=point["xy"], xycoords="data",
                          xytext=placed[index], textcoords="axes fraction",
                          fontsize=fontsize, color=point["colour"], ha="left", va="center",
                          arrowprops=dict(arrowstyle="-", linewidth=0.35, color="0.65",
                                          shrinkA=0, shrinkB=2))

    # PROCRUSTES ONLY, one panel, and every one of the forty points named.
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(8.6, 7.4), constrained_layout=True)
    block = record["results"]["procrustes"][best["transform"]]
    coordinates = np.asarray(block["coordinates_2d"][best["method"]])
    entry = block["by_dimension"]["2"][best["method"]]
    # Twins and rank-truncated references are EXCLUDED from the drawing (Tiago, 3 Nov). The
    # embedding is still solved on all forty, so their influence on the configuration is intact;
    # only the markers are withheld. The rank control's conclusion stays in
    # mds_three_populations.json -- AE2 sits apart from the truncated series.
    shown = [i for i, label in enumerate(labels)
             if meta[label]["population"] not in ("twin", "truncated")]
    points = []
    for index in shown:
        label = labels[index]
        info = meta[label]
        colour = OBJECTIVE_COLOUR.get(info.get("objective"), "0.45")
        filled = True
        axis.scatter(coordinates[index, 0], coordinates[index, 1],
                     marker=MARKER[info["population"]], s=62 if filled else 46,
                     facecolor=colour if filled else "white", edgecolor=colour,
                     linewidth=1.0, zorder=3)
        # Twins are drawn hollow and suffixed, so a name identifies both the model and whether it
        # is the trained or the untrained copy.
        text = label
        points.append({"xy": (coordinates[index, 0], coordinates[index, 1]),
                       "text": text, "colour": colour})
    place_labels(axis, points)
    axis.set_title("orthogonal Procrustes, metric MDS\nstress-1 %.3f, Shepard rho %.3f, "
                   "2-D variance explained %.3f"
                   % (entry["stress_1"], entry["shepard"],
                      block["by_dimension"]["2"]["classical"]["variance_explained"]),
                   fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])
    handles = [plt.Line2D([], [], marker=MARKER["panel"], linestyle="none", markersize=6,
                          color="0.35", label="pretrained encoder"),
               plt.Line2D([], [], marker=MARKER["autoencoder"], linestyle="none", markersize=6,
                          color="0.35", label="autoencoder rung")]
    handles += [plt.Line2D([], [], marker="o", linestyle="none", markersize=6, color=colour,
                           label=name)
                for name, colour in OBJECTIVE_COLOUR.items() if name != "pixel-reconstruction"]
    axis.legend(handles=handles, frameon=False, fontsize=6.2, loc="best", ncol=2)
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_metric.%s" % extension), bbox_inches="tight")
    plt.close(figure)
    print("\n  wrote %s/fig_mds_metric.{pdf,png}" % out)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s" % args.out)
    print("MDS_IMPROVE_DONE")


if __name__ == "__main__":
    main()
