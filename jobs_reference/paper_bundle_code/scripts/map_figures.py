#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""F6 and F7: spatial figures built from the PROBE's prediction maps, not from saliency.

**Why the probe map, and why it satisfies the requirement better than Grad-CAM.** For a frozen
encoder with a linear probe evaluated at the output grid, Grad-CAM reduces EXACTLY to the probe's
prediction map: the gradient of a 1x1 convolution with respect to the dense features is the probe
weights, so the channel-weighted sum IS the prediction. Anything deeper forces a per-architecture
layer choice -- the reachability problem and the attention objection together -- and attention
rollout cannot cover the convolutional encoders at all. The probe map is the only procedure that is
one identical thing across all sixteen.

**F6** sixteen panels on one frame, each encoder's predicted head probability upsampled to 224,
     ground truth shown once beside them, **ordered by span-normalised score** so the picture and
     the ranking are the same statement, with each score printed on its panel. A second frame is
     produced as a robustness panel.

**F7** inside-share against residual on the same frame, for encoders drawn from BOTH sides of the
     6-of-16 split -- one where the residual wins and one where the inside-share does -- so the
     figure shows the split rather than only the favourable case.

**Every map is HELD OUT.** The probe exported each frame from the fold in which that frame was in
the test set; the fold index travels with the map and is asserted here to be present. An in-sample
map would flatter every encoder equally and silently.

**Frames were chosen by rule, not by eye:** closest to the MEDIAN mask area, from distinct
subjects. The rule and the resulting areas are printed in the caption.

Attention maps, if ever wanted, are a SEPARATE labelled figure over the attention-based subset only
with the Chefer caveat. Never in this grid: two methods drawn as one row of panels read as one
quantity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def load_maps(directory: Path, tag: str, row: int) -> np.ndarray:
    path = directory / ("%s.npz" % tag)
    if not path.exists():
        raise SystemExit("REFUSING: %s missing; the figure would silently omit an encoder" % path)
    with np.load(path) as store:
        key = "frame%d_logits224" % row
        if key not in store:
            raise SystemExit("REFUSING: %s has no held-out map for frame %d (has %s)"
                             % (path, row, sorted(k for k in store.files if k.startswith("frame"))))
        if "folds" not in store:
            raise SystemExit("REFUSING: %s records no fold index, so the map cannot be shown to "
                             "be held out" % path)
        return np.asarray(store[key], dtype=np.float64)


def outline(axis, mask: np.ndarray, colour: str, width: float) -> None:
    """Ground-truth boundary as a contour, so it never hides the prediction beneath it."""
    axis.contour(mask.astype(float), levels=[0.5], colors=[colour], linewidths=width)


def figure_six(args, ground, scores, row: int, suffix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(ENCODERS, key=lambda e: -scores[e]["span"])
    figure, axes = plt.subplots(3, 6, figsize=(12.4, 6.6), constrained_layout=True)
    flat = axes.ravel()

    truth = ground["frame%d" % row].astype(bool)
    axis = flat[0]
    axis.imshow(truth, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axis.set_title("ground truth\n%.3f of frame" % truth.mean(), fontsize=7)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_linewidth(1.6)

    for position, name in enumerate(ordered):
        axis = flat[position + 1]
        probability = sigmoid(load_maps(Path(args.maps), "%s__whole" % name, row))
        axis.imshow(probability, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
        outline(axis, truth, "#39ff14", 0.8)
        block = scores[name]
        axis.set_title("%s  %s\nspan %+.3f" % (name, block["grid"], block["span"]), fontsize=6.4)
        axis.set_xticks([])
        axis.set_yticks([])
        if block["span"] < 0:
            for spine in axis.spines.values():
                spine.set_color("#8c2d04")
                spine.set_linewidth(1.6)
    for spare in range(len(ordered) + 1, len(flat)):
        flat[spare].axis("off")

    figure.suptitle("Predicted head probability, held-out fold, ordered by span-normalised score. "
                    "Green outline is the ground-truth ellipse.", fontsize=9)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_f6_probe_maps_%s.%s" % (suffix, extension)),
                       bbox_inches="tight")
    plt.close(figure)
    print("  wrote fig_f6_probe_maps_%s" % suffix)


def figure_seven(args, ground, scores, row: int, picks: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = ground["frame%d" % row].astype(bool)
    figure, axes = plt.subplots(len(picks), 3, figsize=(7.2, 2.5 * len(picks)),
                                constrained_layout=True)
    if len(picks) == 1:
        axes = axes[None, :]
    for position, name in enumerate(picks):
        block = scores[name]
        for column, (component, label) in enumerate(
                (("inside", "inside the 37 shared directions"),
                 ("residual", "residual (top 37 of the complement)"))):
            axis = axes[position, column]
            probability = sigmoid(load_maps(Path(args.grid7_maps),
                                            "%s__%s" % (name, component), row))
            axis.imshow(probability, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
            outline(axis, truth, "#39ff14", 0.9)
            axis.set_title("%s\n%s  Dice %.3f"
                           % (name if column == 0 else label, "" if column else label,
                              block["grid7"][component]), fontsize=6.6)
            axis.set_xticks([])
            axis.set_yticks([])
        axis = axes[position, 2]
        axis.imshow(truth, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title("ground truth", fontsize=6.6)
        axis.set_xticks([])
        axis.set_yticks([])
        winner = ("RESIDUAL wins" if block["grid7"]["residual"] > block["grid7"]["inside"]
                  else "INSIDE wins")
        axis.set_ylabel(winner, fontsize=6.4)

    figure.suptitle("Where the head is readable: shared subspace against its residual, 7x7 grid.\n"
                    "Encoders drawn from BOTH sides of the 6-of-16 split.", fontsize=9)
    out = Path(args.out)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_f7_inside_vs_residual.%s" % extension), bbox_inches="tight")
    plt.close(figure)
    print("  wrote fig_f7_inside_vs_residual")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True, help="maps_native directory")
    ap.add_argument("--grid7-maps", required=True, help="maps_grid7 directory")
    ap.add_argument("--figure-data", required=True)
    ap.add_argument("--native-arm", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.figure_data).read_text())
    f4 = data["f4"]

    with np.load(Path(args.maps) / "ground_truth.npz") as store:
        rows = [int(r) for r in store["rows"]]
        ground = {("frame%d" % r): np.asarray(store["frame%d" % r]) for r in rows}
    sample = json.loads((Path(args.native_arm)
                         / ("%s.json" % ENCODERS[0])).read_text())["exported_frames"]
    ground["median_area"] = sample["median_area_px"]
    for row, area in zip(sample["rows"], sample["areas_px"]):
        ground["area_%d" % row] = area
    print("frames %s; areas %s; median %.0f"
          % (rows, [round(a) for a in sample["areas_px"]], sample["median_area_px"]))

    scores = {}
    for name in ENCODERS:
        block = f4["encoders"][name]
        common = block.get("common_grid_7x7", {})
        scores[name] = {
            "span": block["native"]["span_normalised"],
            "grid": "%dx%d" % tuple(block["native_grid"]),
            "grid7": {"inside": common.get("inside", {}).get("dice"),
                      "residual": common.get("residual", {}).get("dice")}}

    # Picks for F7: the largest RESIDUAL win and the largest INSIDE win, so both sides of the
    # 6-of-16 split are represented and neither is the merely favourable case.
    gaps = {name: scores[name]["grid7"]["residual"] - scores[name]["grid7"]["inside"]
            for name in ENCODERS
            if scores[name]["grid7"]["residual"] is not None}
    residual_side = max(gaps, key=gaps.get)
    inside_side = min(gaps, key=gaps.get)
    picks = [residual_side, inside_side]
    print("F7 picks: %s (residual wins by %+.4f), %s (inside wins by %+.4f)"
          % (residual_side, gaps[residual_side], inside_side, -gaps[inside_side]))

    for position, row in enumerate(rows[:2]):
        figure_six(args, ground, scores, row, "primary" if position == 0 else "robustness")
    # F7 needs the 7x7 arm's inside/residual maps, which come from a separate job. F6 depends only
    # on the native exports, so it is not held hostage to that job finishing.
    grid7 = Path(args.grid7_maps)
    if any(grid7.glob("*__residual.npz")):
        figure_seven(args, ground, scores, rows[0], picks)
    else:
        print("F7 SKIPPED: no inside/residual maps in %s yet. F6 is unaffected." % grid7)
    print("MAP_FIGURES_DONE")


if __name__ == "__main__":
    main()
