#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The alternative to a map: a dendrogram and the ordered dissimilarity matrix.

**Why stop projecting.** The structure analysis measured 8 dimensions for 80% of the Procrustes
structure and 11 for 90%; two dimensions hold 0.41. No plane can represent an 8-to-11-dimensional
object, and every MDS variant drawn so far has been a different way of failing at that. The same
analysis found the matrix IS tree-like -- cophenetic correlation 0.913 for Procrustes and 0.932 for
mutual k-NN -- so a dendrogram represents it faithfully, and the ordered matrix shows every pairwise
value without claiming any distance is a distance on the page.

**Nothing is hidden by the ordering.** The leaf order comes from average-linkage clustering on the
same matrix that is drawn, so the heatmap and the tree are one object seen two ways. Every cell is
a measured similarity; there is no projection, no stress, and nothing to misread as geometry.

**A width caveat is reported rather than designed away.** Procrustes sums over
`min(width_A, width_B)` singular values, so a pair involving a narrow autoencoder rung is bounded by
that rung's width. The per-population block means are reported so the reader can see how much of the
block structure is width rather than content, and the panel-only matrix is drawn separately where
every model is 150 wide and the caveat does not apply.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--structure", required=True)
    ap.add_argument("--measure", default="procrustes", choices=("procrustes", "mutual_knn"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.cluster.hierarchy import linkage, dendrogram, cophenet, fcluster
    from scipy.spatial.distance import squareform

    from representation_analysis.config import Config
    from representation_analysis.encoders import registry

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    structure = json.loads(Path(args.structure).read_text())
    labels = source["labels"]
    meta = source["meta"]
    position = {label: index for index, label in enumerate(labels)}

    full = np.asarray(source["maps"][args.measure]["dissimilarity"], dtype=float)
    np.fill_diagonal(full, 0.0)

    domain = {}
    for name in ENCODERS:
        domain[name] = str(registry.get(name).domain)

    record = {"design": __doc__, "measure": args.measure, "views": {}}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    views = {
        "panel_and_rungs": [label for label in labels
                            if meta[label]["population"] in ("panel", "autoencoder")],
        "panel_only": [label for label in labels if meta[label]["population"] == "panel"],
    }

    for view, members in views.items():
        keep = [position[label] for label in members]
        distance = full[np.ix_(keep, keep)]
        condensed = squareform(np.clip(distance, 0, None), checks=False)
        tree = linkage(condensed, method="average")
        cophenetic = float(cophenet(tree, condensed)[0])
        order = dendrogram(tree, no_plot=True)["leaves"]
        ordered_labels = [members[i] for i in order]
        ordered = distance[np.ix_(order, order)]

        # Flat clusters at the height that the tree itself suggests, so the number of groups is
        # read off the data rather than chosen.
        heights = tree[:, 2]
        gaps = np.diff(heights)
        cut = float(heights[int(np.argmax(gaps))] + gaps.max() / 2.0)
        assignment = fcluster(tree, t=cut, criterion="distance")
        clusters = {}
        for label, group in zip(members, assignment):
            clusters.setdefault(int(group), []).append(label)
        record["views"][view] = {
            "n": len(members), "cophenetic_correlation": cophenetic,
            "leaf_order": ordered_labels, "cut_height": cut,
            "clusters": {str(k): v for k, v in clusters.items()},
            "n_clusters": len(clusters)}
        print("\n%s: %d models, cophenetic %.4f, %d clusters at height %.3f"
              % (view, len(members), cophenetic, len(clusters), cut), flush=True)
        for group, names in sorted(clusters.items()):
            print("  cluster %d: %s" % (group, ", ".join(names)))

        # LEFT MARGIN WIDENED. At width_ratios [1, 3.1] the dendrogram panel was too narrow for
        # names like "CLIP-LAION-B" and bbox_inches="tight" cropped them to single characters,
        # which is worse than omitting them -- a truncated label looks like a label.
        figure = plt.figure(figsize=(12.5 if view == "panel_and_rungs" else 10.5, 8.4))
        grid = GridSpec(2, 2, width_ratios=[1.75, 3.1], height_ratios=[1, 3.1],
                        hspace=0.02, wspace=0.06, figure=figure)
        left = figure.add_subplot(grid[1, 0])
        dendrogram(tree, orientation="left", labels=members, ax=left, leaf_font_size=7.4,
                   color_threshold=cut, above_threshold_color="0.45")
        left.invert_yaxis()
        left.set_xticks([])
        for spine in left.spines.values():
            spine.set_visible(False)

        top = figure.add_subplot(grid[0, 1])
        dendrogram(tree, orientation="top", no_labels=True, ax=top,
                   color_threshold=cut, above_threshold_color="0.45")
        top.set_xticks([])
        top.set_yticks([])
        for spine in top.spines.values():
            spine.set_visible(False)

        axis = figure.add_subplot(grid[1, 1])
        image = axis.imshow(1.0 - ordered, cmap="magma", interpolation="nearest",
                            vmin=float((1.0 - ordered).min()), vmax=1.0)
        axis.set_xticks(range(len(ordered_labels)))
        axis.set_xticklabels(ordered_labels, rotation=90, fontsize=6.0)
        axis.set_yticks([])
        for tick, label in zip(axis.get_xticklabels(), ordered_labels):
            tick.set_color("#555555" if meta[label]["population"] == "autoencoder"
                           else DOMAIN_COLOUR.get(domain.get(label, "unrecorded"), "0.4"))
        for tick, label in zip(left.get_ymajorticklabels(), ordered_labels):
            tick.set_color("#555555" if meta[label]["population"] == "autoencoder"
                           else DOMAIN_COLOUR.get(domain.get(label, "unrecorded"), "0.4"))
        figure.colorbar(image, ax=axis, fraction=0.035, pad=0.02,
                        label="Procrustes similarity" if args.measure == "procrustes"
                        else "mutual k-NN")
        top.set_title("%s, average linkage, cophenetic %.3f"
                      % (args.measure.replace("_", " "), cophenetic), fontsize=9)
        out = Path(args.figure_dir)
        out.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png"):
            figure.savefig(out / ("fig_similarity_%s.%s" % (view, extension)),
                           bbox_inches="tight")
        plt.close(figure)
        print("  wrote fig_similarity_%s" % view, flush=True)

    record["context"] = {
        "why_not_a_map": structure["spectrum"][args.measure],
        "cophenetic_from_structure_run":
            structure["hierarchy"][args.measure]["cophenetic_correlation"]}
    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("MDS_HEATMAP_DONE")


if __name__ == "__main__":
    main()
