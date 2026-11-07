#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""F8: the plane-probe counterpart to F6, plus the statistic that tells us whether it is redundant.

**The two arms index frames in DIFFERENT coordinate systems and the figure is worthless if that is
assumed rather than checked.** The mask probe selects `candidate` as a position in the
MASK-BEARING SUBSET (2,677 frames); the classification probe selects the same rule but records
`mask_rows[position]`, an ANALYSIS-SET row (12,058 frames). F6 therefore carries rows 1888/1723 and
the plane arm carries 9257/8525 for what the selection rule says is the same pair of frames. Equal
mask areas (17381 and 17380 px) are suggestive, not proof -- two frames can share an area. Every
row is resolved to a frame PATH through the cache listing and the pair is asserted identical. A
mismatch refuses rather than draws: a grid claiming to line up panel for panel while showing two
different frames is the worst failure available here.

**Panel ordering is F6's, not this figure's own.** Ordering by mass ratio would make the two grids
disagree panel for panel and destroy the only thing the pair is for. F6 orders by span-normalised
Dice; so does this.

**TWO CAVEATS travel in the caption, because both bound what a panel means.**

1. The frame-level plane label is applied at every location, which is naive multiple-instance
   learning. A confident location means that location CORRELATES with the frame's label, not that
   the plane is visible there. Nothing here licenses "the encoder sees the plane at this spot".

2. There is NO GEOMETRIC CEILING for a class target. F6's numbers are span-normalised against a
   measured per-encoder ceiling; these are not, because no such ceiling exists for a label with no
   spatial extent. The two figures' numbers are NOT comparable and the caption says so.

**The statistic the pair needs: do the head map and the plane map differ in LOCATION, or only in
SPREAD?** The head maps are sharply concentrated and the plane maps are 1.155x denser on anatomy,
so they plainly differ in spread. If they correlate near 1 the plane probe is rediscovering the head
and this figure is redundant; if they decorrelate the plane evidence sits where the head probe does
not, and that is a finding.

The primary correlation POOLS THE HEAD MAP TO 7x7 before comparing. The head map is native-grid
(up to 64x64) and the plane map is 7x7; correlating them at 224 lets a resolution mismatch drive the
coefficient, and the question is about location at the plane probe's own resolution. The 224
correlation is reported beside it so the choice is visible rather than hidden, and each map's
correlation with the ground-truth mask is reported as the reference both are measured against.

Terminology, as in F6's footnote: these are the PROBE'S OWN PREDICTION MAPS. For a linear probe on
frozen features evaluated at the output grid, that is exactly what Grad-CAM computes -- the gradient
of a 1x1 convolution with respect to the dense features is the probe weights, so the channel-
weighted sum IS the prediction. The deeper internal-layer Grad-CAM stays cancelled: it reaches 15 of
16, excludes SD-DIFT structurally, and needs a per-architecture layer choice, so it is not
comparable across the panel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
GRID = 7
TARGET = 224


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def pool_to_grid(values: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Mean over each cell of a `grid` x `grid` partition of a square map."""
    edges = np.linspace(0, values.shape[0], grid + 1).astype(int)
    columns = np.linspace(0, values.shape[1], grid + 1).astype(int)
    out = np.zeros((grid, grid))
    for r in range(grid):
        for c in range(grid):
            out[r, c] = float(values[edges[r]:edges[r + 1], columns[c]:columns[c + 1]].mean())
    return out


def resolve_paths(config, labels: Path, cache: Path, annotations: str) -> tuple:
    """Return (analysis_paths, mask_bearing_analysis_rows) so either arm's index can be decoded.

    Reproduces, line for line, the row construction both probes use. Anything else here and the
    identity check would be testing my reimplementation rather than their agreement.
    """
    from representation_analysis.data import FrameSource
    from representation_analysis.experiments.head_masks import HeadMasks

    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=labels)
    keep = np.asarray(cohort.keep)
    with np.load(cache / "frames.npz", allow_pickle=True) as frames:
        every = np.array([str(p) for p in frames["path"]])
    analysis_paths = every[keep]

    names = np.array([Path(p).stem for p in analysis_paths])
    row_of_name = {name: index for index, name in enumerate(names.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])
    heads = HeadMasks(config, annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    mask_rows = np.asarray(heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows)
    return analysis_paths, mask_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plane-maps", required=True, help="maps_plane directory")
    ap.add_argument("--native-maps", required=True, help="maps_native directory (F6 as drawn)")
    ap.add_argument("--classification", required=True)
    ap.add_argument("--mask-arm", required=True, help="mask_probe_grid7_maps.json")
    ap.add_argument("--figure-data", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.stats import pearsonr, spearmanr

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()

    classification = json.loads(Path(args.classification).read_text())
    mask_arm = json.loads(Path(args.mask_arm).read_text())
    figure_data = json.loads(Path(args.figure_data).read_text())

    plane_rows = [int(r) for r in classification["exported_frames"]["rows"]]
    head_rows = [int(r) for r in mask_arm["exported_frames"]["rows"]]
    print("plane arm exported rows %s (analysis space)" % plane_rows)
    print("head  arm exported rows %s (mask-bearing space)" % head_rows)

    # ================ 0: are these the same frames? ================
    analysis_paths, mask_rows = resolve_paths(
        config, Path(args.labels), Path(args.cache), args.annotations)
    print("%d analysis rows, %d mask-bearing" % (len(analysis_paths), len(mask_rows)))

    pairs = []
    for position, (plane_row, head_row) in enumerate(zip(plane_rows, head_rows)):
        if not 0 <= plane_row < len(analysis_paths):
            raise SystemExit("REFUSING: plane row %d is outside the analysis set" % plane_row)
        if not 0 <= head_row < len(mask_rows):
            raise SystemExit("REFUSING: head row %d is outside the mask-bearing set" % head_row)
        plane_path = str(analysis_paths[plane_row])
        head_path = str(analysis_paths[int(mask_rows[head_row])])
        same = plane_path == head_path
        print("  %-10s plane row %5d -> %s" % ("primary" if not position else "robustness",
                                               plane_row, Path(plane_path).name))
        print("  %-10s head  row %5d -> %s   %s"
              % ("", head_row, Path(head_path).name, "SAME FRAME" if same else "*** DIFFERENT"))
        if not same:
            raise SystemExit(
                "REFUSING: the two arms exported DIFFERENT frames at position %d (%s against %s). "
                "The grids cannot be compared panel for panel and the figure would assert "
                "something false." % (position, Path(plane_path).name, Path(head_path).name))
        pairs.append({"position": position, "plane_row": plane_row, "head_row": head_row,
                      "path": plane_path, "name": Path(plane_path).name})

    # F6's ordering, taken from F6's own source rather than recomputed.
    span = {name: figure_data["f4"]["encoders"][name]["native"]["span_normalised"]
            for name in ENCODERS}
    ordered = sorted(ENCODERS, key=lambda e: -span[e])
    print("\nF6 panel order (span-normalised, descending): %s" % ", ".join(ordered))

    ratios = {name: classification["encoders"][name]["inside_over_outside"] for name in ENCODERS}

    with np.load(Path(args.native_maps) / "ground_truth.npz") as store:
        truth = {int(r): np.asarray(store["frame%d" % int(r)]).astype(bool)
                 for r in store["rows"]}

    def head_map(name: str, head_row: int) -> np.ndarray:
        """The head map AS F6 DRAWS IT -- the native-grid whole-head probe, upsampled to 224.

        Not the 7x7 inside/residual arm: that is F7's decomposition, and correlating against a
        component would answer a different question from the one asked.
        """
        path = Path(args.native_maps) / ("%s__whole.npz" % name)
        if not path.exists():
            raise SystemExit("REFUSING: no head map for %s; the statistic would omit an encoder"
                             % name)
        with np.load(path) as store:
            key = "frame%d_logits224" % head_row
            if key not in store:
                raise SystemExit("REFUSING: %s has no held-out head map for frame %d"
                                 % (path, head_row))
            if "folds" not in store:
                raise SystemExit("REFUSING: %s records no fold index" % path)
            return sigmoid(np.asarray(store[key], dtype=np.float64))

    def plane_map(name: str, plane_row: int) -> tuple:
        path = Path(args.plane_maps) / ("%s__plane.npz" % name)
        if not path.exists():
            raise SystemExit("REFUSING: %s missing; the grid would silently omit an encoder"
                             % path)
        with np.load(path) as store:
            for key in ("frame%d_map224" % plane_row, "frame%d_grid" % plane_row):
                if key not in store:
                    raise SystemExit("REFUSING: %s has no %s" % (path, key))
            if "folds" not in store:
                raise SystemExit("REFUSING: %s records no fold index, so the map cannot be shown "
                                 "to be held out" % path)
            return (np.asarray(store["frame%d_map224" % plane_row], dtype=np.float64),
                    np.asarray(store["frame%d_grid" % plane_row], dtype=np.float64))

    # ================ the statistic: same location, or only same spread? ================
    record = {"design": __doc__, "frames": pairs, "panel_order": ordered,
              "mass_ratio": ratios, "correlation": {}, "caveats": {
                  "multiple_instance": classification["multiple_instance_caveat"],
                  "no_ceiling": "a class target has no geometric ceiling, so nothing here is "
                                "span-normalised and these numbers must not be compared with "
                                "F6's span-normalised Dice.",
                  "terminology": "these are the probe's own prediction maps, which for a linear "
                                 "probe on frozen features at the output grid is exactly what "
                                 "Grad-CAM computes."}}

    print("\n%-14s %8s %9s %9s %9s %9s %9s"
          % ("encoder", "ratio", "r(7x7)", "rho(7x7)", "r(224)", "head~GT", "plane~GT"))
    for name in ordered:
        per_frame = []
        for pair in pairs:
            head_224 = head_map(name, pair["head_row"])
            plane_224, plane_grid = plane_map(name, pair["plane_row"])
            head_grid = pool_to_grid(head_224)
            mask = truth[pair["head_row"]]
            mask_grid = pool_to_grid(mask.astype(float))
            per_frame.append({
                "row": pair["plane_row"],
                "pearson_grid": float(pearsonr(head_grid.ravel(), plane_grid.ravel())[0]),
                "pearson_grid_p": float(pearsonr(head_grid.ravel(), plane_grid.ravel())[1]),
                "spearman_grid": float(spearmanr(head_grid.ravel(), plane_grid.ravel())[0]),
                "pearson_224": float(pearsonr(head_224.ravel(), plane_224.ravel())[0]),
                "head_vs_truth_grid": float(pearsonr(head_grid.ravel(),
                                                     mask_grid.ravel())[0]),
                "plane_vs_truth_grid": float(pearsonr(plane_grid.ravel(),
                                                      mask_grid.ravel())[0])})
        block = {"per_frame": per_frame}
        for key in ("pearson_grid", "spearman_grid", "pearson_224",
                    "head_vs_truth_grid", "plane_vs_truth_grid"):
            block[key] = float(np.mean([f[key] for f in per_frame]))
        record["correlation"][name] = block
        print("%-14s %8.3f %9.3f %9.3f %9.3f %9.3f %9.3f"
              % (name, ratios[name], block["pearson_grid"], block["spearman_grid"],
                 block["pearson_224"], block["head_vs_truth_grid"],
                 block["plane_vs_truth_grid"]), flush=True)

    means = {key: float(np.mean([record["correlation"][n][key] for n in ENCODERS]))
             for key in ("pearson_grid", "spearman_grid", "pearson_224",
                         "head_vs_truth_grid", "plane_vs_truth_grid")}
    record["panel_mean"] = means
    values = np.array([record["correlation"][n]["pearson_grid"] for n in ENCODERS])
    record["panel_range"] = [float(values.min()), float(values.max())]
    record["n_above_half"] = int(np.sum(values > 0.5))
    print("\n  PANEL MEAN  r(7x7) %.3f   rho(7x7) %.3f   r(224) %.3f   head~GT %.3f  plane~GT %.3f"
          % (means["pearson_grid"], means["spearman_grid"], means["pearson_224"],
             means["head_vs_truth_grid"], means["plane_vs_truth_grid"]))
    print("  range of r(7x7) across the panel [%.3f, %.3f]; %d of 16 above 0.5"
          % (values.min(), values.max(), record["n_above_half"]))

    record["reading"] = (
        "panel-mean correlation between the head map and the plane map, pooled to 7x7, is %.3f "
        "(range [%.3f, %.3f], %d of 16 above 0.5). %s"
        % (means["pearson_grid"], values.min(), values.max(), record["n_above_half"],
           "Near 1: the plane probe is rediscovering the head and this figure is redundant."
           if means["pearson_grid"] > 0.8 else
           "The two maps are NOT the same map. The plane evidence is not simply where the head "
           "probe puts its mass, so the figure carries information F6 does not."
           if means["pearson_grid"] < 0.5 else
           "Partly shared, partly not: the plane evidence overlaps the head but is not reducible "
           "to it. The figure is not redundant and the overlap must be stated, not elided."))
    print("\n  READING: %s" % record["reading"])

    # ================ the figure ================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8})
    for pair in pairs:
        figure, axes = plt.subplots(3, 6, figsize=(12.4, 6.6), constrained_layout=True)
        flat = axes.ravel()
        mask = truth[pair["head_row"]]

        axis = flat[0]
        axis.imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title("ground truth\n%.3f of frame" % mask.mean(), fontsize=7)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_linewidth(1.6)

        for position, name in enumerate(ordered):
            axis = flat[position + 1]
            plane_224, _ = plane_map(name, pair["plane_row"])
            axis.imshow(plane_224, cmap="magma", interpolation="nearest")
            axis.contour(mask.astype(float), levels=[0.5], colors=["#39ff14"], linewidths=0.8)
            axis.set_title("%s\nmass ratio %.3fx" % (name, ratios[name]), fontsize=6.4)
            axis.set_xticks([])
            axis.set_yticks([])
        for spare in range(len(ordered) + 1, len(flat)):
            flat[spare].axis("off")

        figure.suptitle(
            "Plane-evidence maps, held-out fold, in F6's panel order (span-normalised Dice, "
            "descending). Green outline is the ground-truth head.", fontsize=9)
        out = Path(args.figure_dir)
        out.mkdir(parents=True, exist_ok=True)
        suffix = "primary" if pair["position"] == 0 else "robustness"
        for extension in ("pdf", "png"):
            figure.savefig(out / ("fig_f8_plane_maps_%s.%s" % (suffix, extension)),
                           bbox_inches="tight")
        plt.close(figure)
        print("  wrote fig_f8_plane_maps_%s" % suffix)

    # correlation panel, so the statistic has a picture and not only a column
    figure, axis = plt.subplots(figsize=(7.6, 3.4), constrained_layout=True)
    positions = np.arange(len(ordered))
    axis.bar(positions, [record["correlation"][n]["pearson_grid"] for n in ordered],
             color="#1f4e79", width=0.62)
    axis.axhline(means["pearson_grid"], color="#c0504d", linewidth=1.1, linestyle="--",
                 label="panel mean %.3f" % means["pearson_grid"])
    axis.axhline(0.0, color="0.3", linewidth=0.7)
    axis.set_xticks(positions)
    axis.set_xticklabels(ordered, rotation=90, fontsize=6.2)
    axis.set_ylabel("r, head map against plane map (7x7)")
    axis.legend(frameon=False, fontsize=7)
    axis.grid(True, axis="y", linewidth=0.3, alpha=0.35)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    for extension in ("pdf", "png"):
        figure.savefig(Path(args.figure_dir) / ("fig_f8_head_plane_correlation.%s" % extension),
                       bbox_inches="tight")
    plt.close(figure)
    print("  wrote fig_f8_head_plane_correlation")

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("PLANE_FIGURE_DONE")


if __name__ == "__main__":
    main()
