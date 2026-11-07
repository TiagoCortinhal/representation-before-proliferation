#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""F2: the dissimilarity heatmap, both panels, 16 x 16, panel-only, native pooling, 12,058 frames.

**Both panels are built here, not just the missing one.** The existing Procrustes heatmap reads
`mds_three_populations.json`, which is MEAN-POOLED and on the 4,878 holdout -- it contains the
autoencoder rungs and uses the non-canonical convention. F2 is panel-only, so by the standing rules
it takes 12,058 frames and native pooling, and that applies to panel (a) as much as to (b). Adding
(b) alongside a stale (a) would have produced a figure whose two panels disagree about what they
are measuring.

**(a) Procrustes similarity**, with the dendrogram. **(b) mutual k-NN**, same sixteen, SAME LEAF
ORDER, no dendrogram -- the ordering is shared so a second tree would only crowd it, and two
orderings would make the panels uncomparable cell for cell.

**The published same-recipe band of 0.245-0.603 is shaded on panel (b)'s colourbar.** That is the
whole point of the fallback ruling: our blocks are put against an independent group's reference
with NO conversion between measures, which is only possible on mutual k-NN because that is where
the published values live. Their own pooling convention is unrecorded, so the comparison is
approximate, and the caption says so.

**The SAM-family 3 x 3 sub-block is boxed with its mean on both panels** -- three pairs from one
verified lineage (SAM -> MedSAM at cosine 0.717 with 12 bitwise-identical tensors, SAM -> UltraSAM
at 0.940), labelled as an EXAMPLE and not as a level. No interval is claimed from three pairs.

**Two measures over the same models in the same order is a robustness test, reported as one
number.** The correlation between the two matrices' off-diagonal entries says whether the block
structure is measure-dependent. If the blocks agree, that is robustness we currently only assert;
if they differ, it is the instrument-disagreement result shown rather than tabulated.
"""

from __future__ import annotations

import gc
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
SAM_FAMILY = ("SAM", "MedSAM", "UltraSAM")
VIEW_WIDTH = 150
K = 49
PUBLISHED_RECIPE = (0.245, 0.603)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--max-rows", type=int, default=0, help="0 = all 12,058")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
    from scipy.spatial.distance import squareform
    from scipy.stats import spearmanr

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.space import ReleaseSpace

    config = Config()
    config.apply_threads()
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    rows = (np.arange(int(keep.sum())) if not args.max_rows
            else np.arange(int(keep.sum()))[:args.max_rows])
    print("F2: %d frames, NATIVE pooling, panel only" % len(rows), flush=True)

    views, norms = {}, {}
    for name in PANEL:
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep][rows]
        view = builder.build(name, block.astype(np.float64)).unwhitened
        views[name] = view - view.mean(0, keepdims=True)
        norms[name] = float(np.linalg.norm(views[name]))
        del block, view
        gc.collect()

    # ---- (a) Procrustes similarity, via one stacked Gram ----
    offsets, cursor = {}, 0
    for name in PANEL:
        offsets[name] = (cursor, cursor + views[name].shape[1])
        cursor += views[name].shape[1]
    stacked = np.concatenate([views[n] for n in PANEL], axis=1)
    gram = stacked.T @ stacked
    del stacked
    gc.collect()
    procrustes = np.eye(len(PANEL))
    for i, a in enumerate(PANEL):
        for j, b in enumerate(PANEL):
            if j <= i:
                continue
            a0, a1 = offsets[a]
            b0, b1 = offsets[b]
            nuclear = float(np.linalg.svd(gram[a0:a1, b0:b1], compute_uv=False).sum())
            value = nuclear / (norms[a] * norms[b]) if norms[a] * norms[b] else np.nan
            procrustes[i, j] = procrustes[j, i] = value
    del gram
    gc.collect()
    print("  (a) Procrustes done", flush=True)

    # ---- (b) mutual k-NN, same sixteen ----
    masks = {}
    n = len(rows)
    for name in PANEL:
        self_gram = views[name] @ views[name].T
        np.fill_diagonal(self_gram, -np.inf)
        nearest = np.argpartition(-self_gram, kth=K, axis=1)[:, :K]
        del self_gram
        mask = np.zeros((n, n), dtype=bool)
        mask[np.repeat(np.arange(n), K), nearest.ravel()] = True
        masks[name] = mask
        del nearest
        gc.collect()
    knn = np.eye(len(PANEL))
    for i, a in enumerate(PANEL):
        for j, b in enumerate(PANEL):
            if j <= i:
                continue
            value = float(np.count_nonzero(masks[a] & masks[b])) / (n * K)
            knn[i, j] = knn[j, i] = value
    del masks, views
    gc.collect()
    print("  (b) mutual k-NN done", flush=True)

    # ---- seriation from PANEL (a), applied to BOTH ----
    distance = 1.0 - procrustes
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(np.clip(distance, 0, None), checks=False)
    tree = linkage(condensed, method="average")
    cophenetic = float(cophenet(tree, condensed)[0])
    order = dendrogram(tree, no_plot=True)["leaves"]
    labels = [PANEL[i] for i in order]
    print("  seriation (from Procrustes, shared): %s" % ", ".join(labels), flush=True)

    upper = np.triu_indices(len(PANEL), 1)
    agreement = float(spearmanr(procrustes[upper], knn[upper])[0])
    sam_index = [PANEL.index(n) for n in SAM_FAMILY]
    sam_pairs = np.triu_indices(len(SAM_FAMILY), 1)
    sam_means = {
        "procrustes": float(procrustes[np.ix_(sam_index, sam_index)][sam_pairs].mean()),
        "mutual_knn": float(knn[np.ix_(sam_index, sam_index)][sam_pairs].mean())}
    panel_means = {"procrustes": float(procrustes[upper].mean()),
                   "mutual_knn": float(knn[upper].mean())}
    print("  SAM-family mean: Procrustes %.4f, mutual k-NN %.4f"
          % (sam_means["procrustes"], sam_means["mutual_knn"]))
    print("  whole panel mean: Procrustes %.4f, mutual k-NN %.4f"
          % (panel_means["procrustes"], panel_means["mutual_knn"]))
    print("  off-diagonal agreement between the two measures: Spearman %.4f" % agreement)

    record = {"design": __doc__, "n_frames": int(len(rows)), "pooling": "native",
              "labels_in_seriation_order": labels,
              "cophenetic_correlation": cophenetic,
              "procrustes": procrustes.tolist(), "mutual_knn": knn.tolist(),
              "encoder_order": list(PANEL),
              "sam_family_mean": sam_means, "panel_mean": panel_means,
              "measure_agreement_spearman": agreement,
              "published_same_recipe_band": list(PUBLISHED_RECIPE),
              "published_convention": "unrecorded; the comparison is approximate"}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 8})
    figure = plt.figure(figsize=(15.0, 7.2))
    grid = GridSpec(1, 3, width_ratios=[1.1, 3.0, 3.0], wspace=0.22, figure=figure)

    left = figure.add_subplot(grid[0, 0])
    dendrogram(tree, orientation="left", labels=list(PANEL), ax=left, leaf_font_size=8.0,
               color_threshold=0, above_threshold_color="0.35")
    left.invert_yaxis()
    left.set_xticks([])
    for spine in left.spines.values():
        spine.set_visible(False)

    def draw(axis, matrix, title, cmap, band=None):
        ordered = matrix[np.ix_(order, order)]
        image = axis.imshow(ordered, cmap=cmap, interpolation="nearest")
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=90, fontsize=7.4)
        axis.set_yticks(range(len(labels)))
        axis.set_yticklabels(labels, fontsize=7.4)
        # SAM-family block, boxed where those three sit in the SHARED order
        positions = sorted(labels.index(n) for n in SAM_FAMILY)
        if positions == list(range(positions[0], positions[0] + 3)):
            axis.add_patch(Rectangle((positions[0] - 0.5, positions[0] - 0.5), 3, 3,
                                     fill=False, edgecolor="#39ff14", linewidth=1.8))
        else:
            for p in positions:
                axis.add_patch(Rectangle((p - 0.5, p - 0.5), 1, 1, fill=False,
                                         edgecolor="#39ff14", linewidth=1.4))
        bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
        if band:
            bar.ax.axhspan(band[0], band[1], color="#39ff14", alpha=0.30, zorder=3)
            bar.ax.annotate("published\nsame-recipe\n%.3f-%.3f" % band,
                            xy=(1.8, (band[0] + band[1]) / 2), xycoords=("axes fraction", "data"),
                            fontsize=6.0, va="center", color="0.25")
        axis.set_title(title, fontsize=8.5)
        return image

    draw(figure.add_subplot(grid[0, 1]), procrustes,
         "(a) orthogonal Procrustes similarity\nSAM family (boxed) %.3f against panel mean %.3f"
         % (sam_means["procrustes"], panel_means["procrustes"]), "magma")
    draw(figure.add_subplot(grid[0, 2]), knn,
         "(b) mutual k-NN, k=%d, same ordering\nSAM family %.3f, panel mean %.3f"
         % (K, sam_means["mutual_knn"], panel_means["mutual_knn"]), "magma",
         band=PUBLISHED_RECIPE)

    figure.suptitle("Sixteen encoders, %d frames, native pooling. Leaf order from (a), shared by "
                    "(b); cophenetic %.3f. Off-diagonal agreement between measures: Spearman %.3f."
                    % (len(rows), cophenetic, agreement), fontsize=9)
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_f2_heatmap.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_f2_heatmap" % args.out)
    print("F2_HEATMAP_DONE")


if __name__ == "__main__":
    main()
