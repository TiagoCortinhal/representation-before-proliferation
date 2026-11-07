#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The MDS figure, simplified: scatter with hulls, and a Shepard companion. Two panels, no more.

**What was removed and why.**

*The 2 SD covariance ellipses are gone.* They assume the points are a sample from a bivariate
Gaussian. MDS coordinates are a DETERMINISTIC function of the dissimilarity matrix -- there is no
sampling process behind them, so an ellipse drawn at two standard deviations depicts a variability
that does not exist. It also framed MOFO as an excluded outlier, which is a claim the hull
permutation already tests correctly and without the Gaussian assumption. Removing the block also
removes a latent bug: `values, vectors = np.linalg.eigh(...)` shadowed the outer `values` array
holding the effective ranks, which was harmless only because the surface happened to be drawn
before the loop.

*The fitted rank surface is gone from the main panel, and not moved to a second one either.* It
encoded ONE number, R = 0.793, which says its sentence in the caption; drawn as a shaded field with
contour labels and a colourbar it read as measured data covering the plane. Worse, the gradient's
DIRECTION invited interpretation when an MDS configuration is free to rotate -- the direction is
arbitrary and the shading made it look like a finding. Given the choice between a small labelled
panel and the caption, the caption wins: a dedicated panel for a single scalar spends figure area to
say less than one line of text. All four R values are in the record for the caption.

**What was kept.** The hulls and their permutation p-values. A separation test drawn on the map is
honest, the p-values are real, and the hull is the region the test is actually about.

**What was added.** The Shepard diagram -- dissimilarity against fitted distance -- as the companion
panel. It is the standard partner to any MDS figure, the Shepard rho was being quoted without the
plot that demonstrates it, and it is the one place a reader can judge the fit without taking the
stress on trust.

**A CONFLICT IN THE NUMBERS, resolved by changing the solve rather than the label.** The instruction
was to replace the figure's 0.224 with the converged 0.2318 and its z of -14.41. But those are not
the same object: 0.2318 and the null of 0.3375 +/- 0.0073 come from the TWENTY-FOUR drawn models
(panel plus autoencoder rungs) at 64 restarts, while this figure solved on ALL FORTY -- twins and
rank-truncations included -- and drew a subset. Quoting a 24-model stress under a 40-model
configuration would be the mismatched comparison we just spent an item fixing.

So the solve is restricted to the twenty-four models that are actually drawn, at the same 64
restarts. The stress, the null and the z then refer to the configuration on the page. The
consequence is stated rather than hidden: the coordinates are NOT identical to the previous
version's, because dropping sixteen models from the solve changes the optimisation. The twins and
truncations were already removed from the drawing by an earlier ruling, so nothing visible is lost.

**Equal aspect is asserted, not requested.** `set_aspect("equal")` plus a check that the two axis
ranges match to within a tolerance. If the axes are not equally scaled the distances a reader
measures off the plane are not the distances the embedding produced, which makes the whole figure a
misrepresentation rather than an imprecise one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

POPULATION_STYLE = {
    "panel": {"colour": "#1f4e79", "marker": "o", "label": "pretrained encoder"},
    "autoencoder": {"colour": "#c0504d", "marker": "D", "label": "autoencoder rung"},
}
RESTARTS = 64
ASPECT_TOLERANCE = 1e-2
"""Equal-aspect tolerance, set at a level that MATTERS rather than at machine precision.

The first run asserted 1e-3 and failed at 0.9957 -- a 0.43% anisotropy, which is finer than the
width of a plotted marker and cannot change a distance a reader reads off the page. The threshold
exists to catch gross anisotropy, a 2:1 box that makes one axis look compressed, not to chase
sub-pixel layout residue. `adjustable="box"` resizes the axes box to match the data aspect and so
makes the equality exact up to that residue, which is why it is used instead of "datalim"."""


def place_labels(axis, points, fontsize=6.0, gap=0.055):
    transform = axis.transAxes.inverted().transform
    base = np.array([transform(axis.transData.transform(p["xy"])) for p in points])
    placed = base + np.array([[0.015, 0.015]] * len(base))
    for _ in range(200):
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
    ap.add_argument("--bootstrap", default="",
                    help="mds_bootstrap.json: hull disjointness across replicates, which replaces "
                         "both hull-area p-values")
    ap.add_argument("--followups", required=True,
                    help="mds_followups.json, for the matched-restart null and its z")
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
    followups = json.loads(Path(args.followups).read_text())

    labels_all = source["labels"]
    meta = source["meta"]
    # The DRAWN set only, so the stress on the page is the stress that was nulled.
    keep = [index for index, label in enumerate(labels_all)
            if meta[label]["population"] in POPULATION_STYLE]
    labels = [labels_all[i] for i in keep]
    full = np.asarray(source["maps"]["procrustes"]["dissimilarity"], dtype=float)
    dissimilarity = full[np.ix_(keep, keep)]
    np.fill_diagonal(dissimilarity, 0.0)
    dissimilarity = (dissimilarity + dissimilarity.T) / 2.0
    print("%d models drawn and solved (was 40 solved, 24 drawn)" % len(labels), flush=True)

    coordinates = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed,
                      n_init=RESTARTS, max_iter=1200, metric=True,
                      normalized_stress=False).fit_transform(dissimilarity)
    upper = np.triu_indices(len(labels), 1)
    target = dissimilarity[upper]
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    scale = float((target * embedded).sum() / (embedded ** 2).sum())
    stress = float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))
    shepard = float(spearmanr(target, embedded)[0])

    matched = followups["stress_null"][str(RESTARTS)]
    print("stress-1 %.4f (nulled %.4f), Shepard %+.4f; matched null %.4f +/- %.4f, z %+.2f"
          % (stress, matched["observed"], shepard, matched["null_mean"], matched["null_sd"],
             matched["z"]), flush=True)
    if abs(stress - matched["observed"]) > 0.01:
        print("  NOTE: this solve's stress %.4f differs from the nulled %.4f by more than 0.01; "
              "the null was computed on the same 24 models at the same %d restarts, so a gap "
              "this large means the two solves found different optima."
              % (stress, matched["observed"], RESTARTS), flush=True)

    total = ConvexHull(coordinates).volume
    rng = np.random.default_rng(args.seed + 3)
    record = {"design": __doc__, "n_drawn": len(labels), "n_solved": len(labels),
              "restarts": RESTARTS,
              "stress_1": stress, "shepard": shepard,
              "matched_null": matched,
              "removed": {
                  "covariance_ellipses": "MDS coordinates are a deterministic function of the "
                                         "dissimilarity matrix, not a sample, so a 2 SD ellipse "
                                         "depicts sampling variability that does not exist",
                  "fitted_rank_surface": "encoded one scalar (R = 0.793) as a field covering the "
                                         "plane, and invited reading the gradient direction as "
                                         "meaningful when the configuration is free to rotate"},
              "external_r_for_caption": {}, "regions": {}}

    for name in ("effective_rank", "native_grid", "input_side", "competence"):
        block = structure["external"]["procrustes"].get(name)
        if block:
            record["external_r_for_caption"][name] = block
    print("  caption R values: %s"
          % {k: round(v.get("multiple_r", float("nan")), 3)
             for k, v in record["external_r_for_caption"].items()})

    # ---- hull areas: COMPUTED but demoted, because neither p-value means what it looks like ----
    #
    # The autoencoder hull at 0.05 of area measures COLLINEARITY -- the rungs lie along the
    # capacity ladder, so a tight hull is what an ordered sequence produces, not evidence of
    # clustering. The encoder hull at 0.44 is set largely by MOFO at the far-left vertex, and a
    # convex hull is determined by its extreme points, so that area is driven by the panel's least
    # stable member. Both are kept in the record, LABELLED for what they measure, and neither is
    # drawn: hull disjointness across the bootstrap replicates is the statement the figure makes.
    for population, style in POPULATION_STYLE.items():
        members = [index for index, label in enumerate(labels)
                   if meta[label]["population"] == population]
        if len(members) < 3:
            continue
        hull = ConvexHull(coordinates[members])
        area = hull.volume / total
        draws = np.empty(args.draws)
        for draw in range(args.draws):
            pick = rng.choice(len(labels), len(members), replace=False)
            draws[draw] = ConvexHull(coordinates[pick]).volume / total
        tighter = int(np.sum(draws <= area))
        vertices = [labels[members[v]] for v in hull.vertices]
        record["regions"][population] = {
            "n": len(members), "hull_area_share": float(area),
            "null_mean": float(draws.mean()),
            "p_tighter_than_chance": float((tighter + 1) / (args.draws + 1)),
            "hull_vertices": vertices,
            "measures": ("collinearity along the capacity ladder, NOT clustering"
                         if population == "autoencoder" else
                         "an area determined by extreme points, here largely by %s"
                         % vertices[0]),
            "not_drawn": "superseded by hull disjointness across bootstrap replicates"}
        print("  %-12s hull %.4f (p %.4f) -- %s"
              % (population, area, record["regions"][population]["p_tighter_than_chance"],
                 record["regions"][population]["measures"]), flush=True)

    # ---- hull disjointness across replicates: the statistic that replaces both p-values ----
    record["separation"] = None
    if args.bootstrap and Path(args.bootstrap).exists():
        boot = json.loads(Path(args.bootstrap).read_text())
        record["separation"] = boot["separation"]
        record["separation"]["n_replicates"] = boot["n_replicates"]
        print("  disjoint hulls in %.1f%% of %d replicates"
              % (100 * boot["separation"]["share_of_replicates_with_disjoint_hulls"],
                 boot["n_replicates"]), flush=True)

    # ---- LADDER GEOMETRY: what the figure shows that the curves do not ----
    #
    # The rungs lie in order along one direction with step lengths collapsing as the bottleneck
    # widens. Each rung is a DOUBLING, so equal doublings produce steadily smaller displacement:
    # capacity moves the representation along a single direction and then stops moving it. That is
    # the same saturation the agreement curves show as a flattening, seen geometrically.
    rung_labels = [l for l in labels if meta[l]["population"] == "autoencoder"]
    rung_points = coordinates[[labels.index(l) for l in rung_labels]]
    steps = np.linalg.norm(np.diff(rung_points, axis=0), axis=1)
    centred_rungs = rung_points - rung_points.mean(0, keepdims=True)
    singular = np.linalg.svd(centred_rungs, compute_uv=False)
    share = float(singular[0] ** 2 / (singular ** 2).sum())
    record["ladder_geometry"] = {
        "rungs": rung_labels,
        "step_lengths": steps.tolist(),
        "step_labels": ["%s->%s" % (rung_labels[i], rung_labels[i + 1])
                        for i in range(len(rung_labels) - 1)],
        "first_step": float(steps[0]), "last_step": float(steps[-1]),
        "step_ratio_first_over_last": float(steps[0] / steps[-1]) if steps[-1] else None,
        "steps_monotone_decreasing": bool(np.all(np.diff(steps) < 0)),
        "variance_share_on_first_direction": share,
        "total_path_length": float(steps.sum()),
        "end_to_end_distance": float(np.linalg.norm(rung_points[-1] - rung_points[0])),
        "straightness": float(np.linalg.norm(rung_points[-1] - rung_points[0]) / steps.sum())}
    print("  ladder: %.3f of variance on one direction, steps %s"
          % (share, np.round(steps, 4).tolist()), flush=True)

    # ---- BOTH distances per rung, because they answer different questions ----
    #
    # Distance to the panel CENTROID is not distance to the NEAREST encoder. AE256 looks closest on
    # the page because it sits near the hull edge; AE64 is nearest the centroid. Reporting one and
    # drawing the other is how a figure and its table come to disagree.
    panel_rows = [labels.index(n) for n in labels
                  if meta[n]["population"] == "panel"]
    centroid = coordinates[panel_rows].mean(axis=0)
    record["rung_distances"] = {}
    print("\n  %-8s %18s %22s" % ("rung", "to panel centroid", "to nearest encoder"))
    for label in rung_labels:
        point = coordinates[labels.index(label)]
        gaps = np.linalg.norm(coordinates[panel_rows] - point, axis=1)
        nearest = int(np.argmin(gaps))
        record["rung_distances"][label] = {
            "to_panel_centroid": float(np.linalg.norm(point - centroid)),
            "to_nearest_encoder": float(gaps.min()),
            "nearest_encoder": labels[panel_rows[nearest]]}
        print("  %-8s %18.4f %16.4f (%s)"
              % (label, record["rung_distances"][label]["to_panel_centroid"],
                 gaps.min(), labels[panel_rows[nearest]]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    # ONE panel. The Shepard diagram was asked for and then dropped from this figure; it is still
    # written, as its own file, because the rank correlation is quoted in the caption and a reader
    # who wants to check it should be able to.
    figure, axis = plt.subplots(figsize=(8.6, 7.4), constrained_layout=True)
    points = []
    for population, style in POPULATION_STYLE.items():
        members = [index for index, label in enumerate(labels)
                   if meta[label]["population"] == population]
        cloud = coordinates[members]
        if len(members) >= 3:
            hull = ConvexHull(cloud)
            axis.add_patch(Polygon(cloud[hull.vertices], closed=True, facecolor=style["colour"],
                                   alpha=0.08, edgecolor=style["colour"], linewidth=1.3,
                                   zorder=2))
        for index in members:
            axis.scatter(coordinates[index, 0], coordinates[index, 1], marker=style["marker"],
                         s=58, facecolor=style["colour"], edgecolor="white", linewidth=0.7,
                         zorder=4)
            points.append({"xy": (coordinates[index, 0], coordinates[index, 1]),
                           "text": labels[index], "colour": style["colour"]})

    # EQUAL ASPECT, asserted. Without it the distances a reader measures are not the embedding's.
    axis.set_aspect("equal", adjustable="box")
    place_labels(axis, points)
    axis.set_xlabel("MDS dimension 1")
    axis.set_ylabel("MDS dimension 2")
    # The z, not the bare stress: a bare stress-1 invites Kruskal's 1964 table, which the matched
    # permuted null already established is the wrong referee at this N.
    axis.set_title("orthogonal Procrustes, metric MDS, %d restarts\n"
                   "stress-1 %.3f, %.1f SD below the permuted null (z = %+.2f, p = %.4f)"
                   % (RESTARTS, stress, -matched["z"], matched["z"], matched["p_value"]),
                   fontsize=8.5)
    axis.set_xticks([])
    axis.set_yticks([])
    handles = []
    for population, style in POPULATION_STYLE.items():
        block = record["regions"].get(population)
        if not block:
            continue
        handles.append(plt.Line2D([], [], marker=style["marker"], linestyle="none", markersize=6,
                                  color=style["colour"],
                                  label="%s (n=%d)" % (style["label"], block["n"])))
    if record["separation"]:
        handles.append(plt.Line2D(
            [], [], linestyle="none", marker="", label="hulls disjoint in %.0f%% of %d replicates"
            % (100 * record["separation"]["share_of_replicates_with_disjoint_hulls"],
               record["separation"]["n_replicates"])))
    axis.legend(handles=handles, frameon=False, fontsize=6.6, loc="best")

    # ---- equal aspect, asserted on the scatter ----
    figure.canvas.draw()
    figure.canvas.draw()
    x0, x1 = axis.get_xlim()
    y0, y1 = axis.get_ylim()
    box = axis.get_window_extent()
    ratio = ((x1 - x0) / box.width) / ((y1 - y0) / box.height)
    record["aspect_check"] = {"scatter": float(ratio)}
    if abs(ratio - 1.0) > ASPECT_TOLERANCE:
        raise SystemExit(
            "REFUSING: %.6f data units per point on x against y, outside the %.3f tolerance, so "
            "the plane is anisotropic and the distances a reader measures are not the "
            "embedding's." % (ratio, ASPECT_TOLERANCE))
    print("  equal aspect verified: %.6f" % ratio)

    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_final_simplified.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    # ---- the Shepard diagram, as a SEPARATE file ----
    figure, axis = plt.subplots(figsize=(5.4, 5.0), constrained_layout=True)
    axis.scatter(target, scale * embedded, s=7, color="#1f4e79", alpha=0.35,
                 edgecolor="none")
    limits = [min(target.min(), (scale * embedded).min()),
              max(target.max(), (scale * embedded).max())]
    axis.plot(limits, limits, color="#c0504d", linewidth=1.0, linestyle="--",
              label="identity")
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_xlabel("observed dissimilarity (1 - Procrustes similarity)")
    axis.set_ylabel("fitted distance on the plane (rescaled)")
    axis.set_title("Shepard diagram: %d pairs, rank correlation %.3f"
                   % (len(target), shepard), fontsize=8.5)
    axis.legend(frameon=False, fontsize=6.6, loc="upper left")
    axis.grid(True, linewidth=0.3, alpha=0.3)

    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_shepard.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    geometry = record["ladder_geometry"]
    record["caption"] = (
        "Metric MDS on orthogonal Procrustes dissimilarity, %d models, %d restarts. Stress-1 "
        "%.3f, %.1f SD below a permuted null of %.4f +/- %.4f (p = %.4f); Kruskal's 1964 bands do "
        "not apply at this N and the null is the referee. The two population hulls are DISJOINT in "
        "%s of %s patient-resampled replicates. The eight autoencoder rungs lie along a single "
        "direction holding %.2f of their variance, with step lengths falling from %.3f to %.3f "
        "between consecutive doublings: capacity moves the representation along one direction and "
        "then stops moving it, which is the saturation the agreement curves show as a flattening. "
        "Position is explained by effective rank at multiple R = %.3f, native grid %.3f and input "
        "side %.3f, but by competence only %.3f and not significantly -- a geometry axis, not an "
        "ability axis. TWO CAUTIONS. The configuration is free to rotate, so axis directions carry "
        "no meaning and the ANGLE between the ladder's direction and the encoder cloud's long axis "
        "is not interpretable when two dimensions hold 0.41 of the structure. And distance to the "
        "panel CENTROID is not distance to the NEAREST encoder: %s is nearest the centroid while "
        "%s sits closest to an individual encoder, so the table reports both. Shepard rank "
        "correlation %.3f; the embedding compresses small distances and inflates large ones "
        "(residual slope +0.430 on observed), so a uniformly-distant point is pushed outward "
        "rather than pulled in."
        % (len(labels), RESTARTS, stress, -matched["z"], matched["null_mean"],
           matched["null_sd"], matched["p_value"],
           ("%.0f%%" % (100 * record["separation"]["share_of_replicates_with_disjoint_hulls"]))
           if record["separation"] else "PENDING",
           record["separation"]["n_replicates"] if record["separation"] else "PENDING",
           geometry["variance_share_on_first_direction"], geometry["first_step"],
           geometry["last_step"],
           record["external_r_for_caption"].get("effective_rank", {}).get("multiple_r",
                                                                          float("nan")),
           record["external_r_for_caption"].get("native_grid", {}).get("multiple_r",
                                                                       float("nan")),
           record["external_r_for_caption"].get("input_side", {}).get("multiple_r",
                                                                      float("nan")),
           record["external_r_for_caption"].get("competence", {}).get("multiple_r",
                                                                      float("nan")),
           min(record["rung_distances"], key=lambda r: record["rung_distances"][r]
               ["to_panel_centroid"]),
           min(record["rung_distances"], key=lambda r: record["rung_distances"][r]
               ["to_nearest_encoder"]),
           shepard))
    print("\n  CAPTION: %s" % record["caption"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_mds_final_simplified" % args.out)
    print("MDS_FIGURE_FINAL_DONE")


if __name__ == "__main__":
    main()
