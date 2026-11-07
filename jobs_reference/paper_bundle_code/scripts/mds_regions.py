#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The Procrustes map with its regions delimited -- and only the regions a null supports.

**What may be outlined and what may not.** Permutation tests on this matrix say the POPULATIONS are
real: the panel occupies 0.18 of the configuration's area against a null of 0.68, and the
autoencoder rungs 0.13 against 0.44. Pretraining OBJECTIVE is not significant on any measure
(Procrustes p = 0.125, mutual k-NN p = 0.207, RSA p = 0.949), so an objective region would draw a
boundary the data does not support and a reader would believe it. Only populations get a hull, and
each hull's area share and p-value are recomputed ON THIS EMBEDDING so the number and the picture
are the same object.

**Two boundary styles, because they answer different questions.** The convex HULL is what the
permutation test is computed on, so it is the one carrying the p-value. The covariance ELLIPSE at
two standard deviations is robust to a single extreme member -- and MOFO is exactly that, being the
one model the dendrogram separates from all fifteen others. Both are drawn, the hull solid and the
ellipse dashed, so a region that depends entirely on one outlier is visible as a large gap between
the two.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
POPULATION_STYLE = {
    "panel": {"colour": "#1f4e79", "label": "pretrained encoders", "marker": "o"},
    "autoencoder": {"colour": "#c0504d", "label": "autoencoder rungs", "marker": "D"},
}


def place_labels(axis, points, fontsize=6.2, gap=0.052):
    transform = axis.transAxes.inverted().transform
    base = np.array([transform(axis.transData.transform(p["xy"])) for p in points])
    placed = base + np.array([[0.014, 0.014]] * len(base))
    for _ in range(160):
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
        axis.annotate(point["text"], xy=point["xy"], xycoords="data", xytext=placed[index],
                      textcoords="axes fraction", fontsize=fontsize, color=point["colour"],
                      ha="left", va="center",
                      arrowprops=dict(arrowstyle="-", linewidth=0.35, color="0.65",
                                      shrinkA=0, shrinkB=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--structure", required=True)
    ap.add_argument("--figure-data", required=True)
    ap.add_argument("--field", default="effective_rank",
                    help="external variable whose fitted surface shades the plane. Position "
                         "correlates with effective rank at R=0.793 (p=0.002), native grid 0.776 "
                         "and input side 0.749, but with COMPETENCE only 0.535 and not "
                         "significantly -- so the plane is a geometry axis and the shading says "
                         "which geometry.")
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.spatial import ConvexHull
    from scipy.stats import spearmanr
    from sklearn.manifold import MDS

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    structure = json.loads(Path(args.structure).read_text())
    labels = source["labels"]
    meta = source["meta"]

    dissimilarity = np.asarray(source["maps"]["procrustes"]["dissimilarity"], dtype=float)
    np.fill_diagonal(dissimilarity, 0.0)
    # The SAME pipeline as the map that was kept: metric SMACOF on 1 - s, solved on all forty so
    # the configuration is unchanged; only the drawing is restricted.
    coordinates = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed,
                      n_init=10, max_iter=800, metric=True).fit_transform(dissimilarity)
    upper = np.triu_indices(len(labels), 1)
    target = dissimilarity[upper]
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    scale = float((target * embedded).sum() / (embedded ** 2).sum())
    stress = float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))
    shepard = float(spearmanr(target, embedded)[0])
    print("stress-1 %.4f  Shepard %+.4f" % (stress, shepard), flush=True)

    total = ConvexHull(coordinates).volume
    rng = np.random.default_rng(args.seed + 3)
    record = {"design": __doc__, "stress_1": stress, "shepard": shepard,
              "objective_not_outlined": structure["groupings"]["procrustes"]["objective"],
              "regions": {}}

    for population, style in POPULATION_STYLE.items():
        members = [index for index, label in enumerate(labels)
                   if meta[label]["population"] == population]
        hull = ConvexHull(coordinates[members])
        area = hull.volume / total
        null = [ConvexHull(coordinates[rng.choice(len(labels), size=len(members),
                                                  replace=False)]).volume / total
                for _ in range(args.draws)]
        record["regions"][population] = {
            "n": len(members), "hull_area_share": float(area),
            "null_mean": float(np.mean(null)),
            "p_tighter_than_chance": float((np.sum(np.array(null) <= area) + 1)
                                           / (args.draws + 1)),
            "members": [labels[i] for i in members]}
        block = record["regions"][population]
        print("  %-12s hull %.4f  null %.4f  p %.4f  n=%d"
              % (population, area, block["null_mean"], block["p_tighter_than_chance"],
                 len(members)), flush=True)

    # ---- the field that gives the PLANE meaning, not just the point sets ----
    #
    # Outlining a cloud says where models are; it says nothing about what a location MEANS. The
    # structure analysis measured that position tracks effective rank at R = 0.793, so a smooth
    # fit of rank over the coordinates turns the background into readable regions. It is drawn
    # only where there are models to support it: extrapolating a fitted surface into empty corners
    # would invent structure.
    figure_data = json.loads(Path(args.figure_data).read_text())
    field = {}
    for point in figure_data["f3b"]["panel"]:
        field[point["label"].split(":", 1)[1]] = point["effective_rank"]
    for point in figure_data["f3b"]["rungs"]:
        field[point["label"]] = point["effective_rank"]
    drawn = [index for index, label in enumerate(labels)
             if meta[label]["population"] in POPULATION_STYLE]
    values = np.array([field.get(labels[i], np.nan) for i in drawn])
    good = np.isfinite(values)
    record["field"] = {
        "variable": args.field,
        "multiple_r": structure["external"]["procrustes"].get(args.field, {}).get("multiple_r"),
        "p_value": structure["external"]["procrustes"].get(args.field, {}).get("p_value"),
        "n_with_value": int(good.sum()),
        "range": [float(np.nanmin(values)), float(np.nanmax(values))]}
    print("  field %s: R=%.3f (p=%.3f) over %d models"
          % (args.field, record["field"]["multiple_r"] or float("nan"),
             record["field"]["p_value"] or float("nan"), int(good.sum())), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Ellipse

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(9.4, 7.8), constrained_layout=True)

    # Radial-basis interpolation of the field, masked to the convex hull of ALL drawn models so
    # nothing is shaded where no model stands.
    from scipy.interpolate import RBFInterpolator
    from matplotlib.path import Path as MplPath
    cloud = coordinates[drawn][good]
    span = cloud.max(axis=0) - cloud.min(axis=0)
    grid_x, grid_y = np.meshgrid(
        np.linspace(cloud[:, 0].min() - 0.05 * span[0], cloud[:, 0].max() + 0.05 * span[0], 260),
        np.linspace(cloud[:, 1].min() - 0.05 * span[1], cloud[:, 1].max() + 0.05 * span[1], 260))
    sample = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    surface = RBFInterpolator(cloud, np.log10(values[good]), smoothing=1.0,
                              kernel="thin_plate_spline")(sample)
    outline = MplPath(cloud[ConvexHull(cloud).vertices])
    surface[~outline.contains_points(sample, radius=0.02 * float(span.max()))] = np.nan
    contours = axis.contourf(grid_x, grid_y, surface.reshape(grid_x.shape), levels=12,
                             cmap="YlGnBu", alpha=0.45, zorder=0)
    lines = axis.contour(grid_x, grid_y, surface.reshape(grid_x.shape), levels=6,
                         colors="0.45", linewidths=0.5, zorder=1)
    axis.clabel(lines, inline=True, fontsize=5.4,
                fmt=lambda v: "%.0f" % (10 ** v))
    bar = figure.colorbar(contours, ax=axis, fraction=0.04, pad=0.02)
    bar.set_label("effective rank (log scale)", fontsize=7)
    bar.set_ticks(np.log10([2, 5, 10, 20, 50]))
    bar.set_ticklabels(["2", "5", "10", "20", "50"])
    points = []
    for population, style in POPULATION_STYLE.items():
        members = [index for index, label in enumerate(labels)
                   if meta[label]["population"] == population]
        cloud = coordinates[members]
        hull = ConvexHull(cloud)
        axis.add_patch(Polygon(cloud[hull.vertices], closed=True, facecolor=style["colour"],
                               alpha=0.08, edgecolor=style["colour"], linewidth=1.3, zorder=2))
        # Two standard deviations of the covariance: a region that does not depend on the single
        # most extreme member, which the hull necessarily does.
        centre = cloud.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(cloud.T))
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        angle = float(np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0])))
        axis.add_patch(Ellipse(centre, 2 * 2 * np.sqrt(values[0]), 2 * 2 * np.sqrt(values[1]),
                               angle=angle, facecolor="none", edgecolor=style["colour"],
                               linewidth=1.0, linestyle="--", alpha=0.75, zorder=3))
        for index in members:
            axis.scatter(coordinates[index, 0], coordinates[index, 1], marker=style["marker"],
                         s=58, facecolor=style["colour"], edgecolor="white", linewidth=0.7,
                         zorder=4)
            points.append({"xy": (coordinates[index, 0], coordinates[index, 1]),
                           "text": labels[index], "colour": style["colour"]})
    place_labels(axis, points)
    axis.set_title("orthogonal Procrustes, metric MDS\nstress-1 %.3f, Shepard rho %.3f"
                   % (stress, shepard), fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])
    handles = []
    for population, style in POPULATION_STYLE.items():
        block = record["regions"][population]
        handles.append(plt.Line2D([], [], marker=style["marker"], linestyle="none", markersize=6,
                                  color=style["colour"],
                                  label="%s (n=%d), hull %.2f of area, p=%.4f"
                                        % (style["label"], block["n"], block["hull_area_share"],
                                           block["p_tighter_than_chance"])))
    handles.append(plt.Line2D([], [], linestyle="--", color="0.4", linewidth=1.0,
                              label="2 SD covariance ellipse"))
    axis.legend(handles=handles, frameon=False, fontsize=6.4, loc="best")
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_regions_field.%s" % extension),
                       bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s and fig_mds_regions" % args.out)
    print("MDS_REGIONS_DONE")


if __name__ == "__main__":
    main()
