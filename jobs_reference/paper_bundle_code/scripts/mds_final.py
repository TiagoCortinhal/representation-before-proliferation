#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The map, drawn the way the structure analysis says it should be drawn.

Every choice here is a measured one rather than a default:

**Metric SMACOF, not non-metric.** Measured on this matrix: non-metric reached a Shepard rank
correlation of 0.135, metric reached 0.902 on the identical dissimilarity. The rank-only objective
collapses here.

**Coloured by TRAINING DOMAIN, not by pretraining objective.** Objective separation is not
significant on any measure (Procrustes p = 0.125, k-NN p = 0.207, RSA p = 0.949). Domain is
significant on all three (p = 0.017, 0.0007, 0.0033). Colouring by a grouping that does not
separate invites a reader to see clusters that the permutation null says are not there.

**Marker size is EFFECTIVE RANK**, because that is what governs position. The multiple correlation
of a model's coordinates against effective rank is 0.793 (p = 0.002), against native grid 0.776 and
input side 0.749, while against COMPETENCE it is 0.535 and not significant. The map is a geometry
axis and the figure should show that rather than let a reader assume it is an ability axis.

**Two planes, not one.** Two dimensions carry 0.41 of the Procrustes structure and eight are needed
for 0.80, so a single plane is a quarter of the picture. Dimensions 1-2 and 3-4 are drawn side by
side with their variance shares, which is the honest alternative to presenting 41% as if it were
the whole.

**Procrustes only.** RSA agrees on pair ORDERING (rank correlation 0.51-0.70) but not on GEOMETRY:
its configuration disparity against Procrustes is 0.872 and against mutual k-NN 0.854, and it
carries 19% negative eigenvalue mass where the other two carry none. A map is a geometry claim, so
the measure that disagrees about geometry is not the one to draw.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
DOMAIN_COLOUR = {"natural": "#1f4e79", "medical": "#c0504d", "ultrasound": "#e08214",
                 "fetal-ultrasound": "#e08214", "unrecorded": "0.5"}


def place_labels(axis, points, fontsize=6.0, gap=0.055):
    transform = axis.transAxes.inverted().transform
    base = np.array([transform(axis.transData.transform(p["xy"])) for p in points])
    placed = base + np.array([[0.015, 0.015]] * len(base))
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from sklearn.manifold import MDS
    from scipy.stats import spearmanr

    from representation_analysis.config import Config
    from representation_analysis.encoders import registry

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    structure = json.loads(Path(args.structure).read_text())
    figure_data = json.loads(Path(args.figure_data).read_text())

    labels = source["labels"]
    meta = source["meta"]
    position = {label: index for index, label in enumerate(labels)}
    shown = [label for label in labels
             if meta[label]["population"] in ("panel", "autoencoder")]

    dissimilarity = np.asarray(source["maps"]["procrustes"]["dissimilarity"], dtype=float)
    np.fill_diagonal(dissimilarity, 0.0)

    # FOUR dimensions solved, two planes drawn. A single plane is 41% of the structure and the
    # scree says eight dimensions are needed for 80%.
    model = MDS(n_components=4, dissimilarity="precomputed", random_state=args.seed,
                n_init=10, max_iter=800, metric=True)
    coordinates = model.fit_transform(dissimilarity)
    upper = np.triu_indices(len(labels), 1)
    target = dissimilarity[upper]

    def score(pair: tuple) -> dict:
        subset = coordinates[:, list(pair)]
        embedded = np.linalg.norm(subset[upper[0]] - subset[upper[1]], axis=1)
        scale = float((target * embedded).sum() / (embedded ** 2).sum())
        return {"stress_1": float(np.sqrt(((target - scale * embedded) ** 2).sum()
                                          / (target ** 2).sum())),
                "shepard": float(spearmanr(target, embedded)[0])}

    spectrum = structure["spectrum"]["procrustes"]["cumulative_variance"]
    share = {0: spectrum[0], 1: spectrum[1] - spectrum[0],
             2: spectrum[2] - spectrum[1], 3: spectrum[3] - spectrum[2]}

    attributes, rank = {}, {}
    for name in ENCODERS:
        spec = registry.get(name)
        attributes[name] = str(spec.domain)
    for point in figure_data["f3b"]["panel"]:
        rank[point["label"].split(":", 1)[1]] = point["effective_rank"]
    for point in figure_data["f3b"]["rungs"]:
        rank[point["label"]] = point["effective_rank"]
    ranks = np.array([rank.get(label, np.nan) for label in shown], dtype=float)
    finite = np.isfinite(ranks)
    sizes = 30 + 150 * (ranks - np.nanmin(ranks)) / (np.nanmax(ranks) - np.nanmin(ranks))
    sizes[~finite] = 40

    record = {"design": __doc__, "n_drawn": len(shown),
              "planes": {}, "domains": {name: attributes[name] for name in ENCODERS},
              "effective_rank": {label: rank.get(label) for label in shown},
              "why_domain": structure["groupings"]["procrustes"]["domain"],
              "why_not_objective": structure["groupings"]["procrustes"]["objective"],
              "why_rank_is_size": structure["external"]["procrustes"]["effective_rank"],
              "competence_is_not": structure["external"]["procrustes"]["competence"]}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(13.4, 6.4), constrained_layout=True)
    for axis, pair in zip(axes, ((0, 1), (2, 3))):
        block = score(pair)
        record["planes"]["dims_%d_%d" % (pair[0] + 1, pair[1] + 1)] = dict(
            block, variance_share=float(share[pair[0]] + share[pair[1]]))
        points = []
        for label in shown:
            index = position[label]
            is_rung = meta[label]["population"] == "autoencoder"
            colour = ("#555555" if is_rung
                      else DOMAIN_COLOUR.get(attributes.get(label, "unrecorded"), "0.5"))
            axis.scatter(coordinates[index, pair[0]], coordinates[index, pair[1]],
                         marker="D" if is_rung else "o",
                         s=sizes[shown.index(label)],
                         facecolor=colour, edgecolor="white", linewidth=0.7, zorder=3)
            points.append({"xy": (coordinates[index, pair[0]], coordinates[index, pair[1]]),
                           "text": label, "colour": colour})
        place_labels(axis, points)
        axis.set_xlabel("dimension %d" % (pair[0] + 1))
        axis.set_ylabel("dimension %d" % (pair[1] + 1))
        axis.set_title("dimensions %d-%d: %.1f%% of structure, stress-1 %.3f, Shepard rho %.3f"
                       % (pair[0] + 1, pair[1] + 1,
                          100 * (share[pair[0]] + share[pair[1]]),
                          block["stress_1"], block["shepard"]), fontsize=8.5)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(True, linewidth=0.3, alpha=0.3)

    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=6, color=colour,
                          label=name)
               for name, colour in DOMAIN_COLOUR.items() if name != "unrecorded"]
    handles.append(plt.Line2D([], [], marker="D", linestyle="none", markersize=6,
                              color="#555555", label="autoencoder rung"))
    for value in (np.nanmin(ranks), np.nanmedian(ranks), np.nanmax(ranks)):
        handles.append(plt.Line2D(
            [], [], marker="o", linestyle="none", color="0.55",
            markersize=np.sqrt(30 + 150 * (value - np.nanmin(ranks))
                               / (np.nanmax(ranks) - np.nanmin(ranks))),
            label="effective rank %.0f" % value))
    axes[0].legend(handles=handles, frameon=False, fontsize=6.2, loc="best", ncol=2)

    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_final.%s" % extension), bbox_inches="tight")
    plt.close(figure)
    for name, block in record["planes"].items():
        print("  %-12s variance %.3f  stress-1 %.4f  Shepard %+.4f"
              % (name, block["variance_share"], block["stress_1"], block["shepard"]))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s and fig_mds_final" % args.out)
    print("MDS_FINAL_DONE")


if __name__ == "__main__":
    main()
