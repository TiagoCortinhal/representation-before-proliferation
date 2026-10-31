#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is the sub-plane harder than the scanner? A paired comparison on the same frames.

Run::

    PYTHONPATH=src:scripts python scripts/run_target_difficulty.py \\
        --oof out/task2_final/reports/radial_decoding \\
        --commit <hash> --out <folder>/r5c_target_difficulty

**Paired, which is what makes it answerable.** Every frame has a difficulty for both targets,
measured by the same encoders through the same patient-grouped folds, so the comparison is
within-frame and the question is the sign of a per-frame difference rather than the gap between
two independently estimated means. Two marginal distributions could overlap heavily and still
have the sub-plane harder on almost every frame, or not overlap and be driven by a handful of
frames; only the paired view distinguishes those.

Difficulty of a frame is the mean probability the probes put on its TRUE class, averaged over the
encoders. Both targets have three classes, so 1/3 is chance for both and the scales are already
comparable without correction -- but the chance-corrected scale is reported too, because every
other figure in this pack is corrected and a reader moving between them should not have to
convert.

**The interval is a patient jackknife over the same twenty blocks** used everywhere else here,
taken on the MEDIAN of the per-frame differences. The median rather than the mean because the
per-frame difficulty of a near-ceiling target is strongly left-skewed, and a mean difference
would be moved by the tail rather than by the typical frame.

Three panels, because "harder overall" is three claims and they can disagree:

* **a** the two distributions, which says whether they overlap at all;
* **b** the paired scatter, which says whether the ordering holds frame by frame;
* **c** the profile against radius, which says whether it holds everywhere or only inside the
  head. A target can be harder on average and easier in the rings that matter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = ("DINOv2-B_final", "DINOv2_final", "MAE-B_final", "Sup-ViT-B_final",
            "RAD-DINO_final", "ConvNeXt-B_third",
           "ResNet50_third")
"""The seven clean encoders. ResNet50 third stage rejoined after the uniform V100S re-extraction:
the L4-against-V100S comparison under the same balanced probe moved no per-ring value by more than
0.007, with all 24 jackknife intervals overlapping. SAM-family arms are excluded for the reason the
other figures give."""

INSIDE_HEAD = 4
CLASSES = 3
TARGETS = ("subplane", "scanner")
SHOWN = {"subplane": "sub-plane", "scanner": "scanner"}
COLOUR = {"subplane": "#0072B2", "scanner": "#D55E00"}


def corrected(value):
    return (np.asarray(value, dtype=np.float64) - 1.0 / CLASSES) / (1.0 - 1.0 / CLASSES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "mathtext.rm": "cmr10",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    import matplotlib.pyplot as plt

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial
    from representation_analysis.resampling import Resampler

    config = Config()
    config.apply_threads()
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    labels = radial.bin_labels()
    n_bins = len(labels)

    store = {}
    for path in sorted(Path(args.oof).glob("*_oof.npz")):
        stem = path.stem[: -len("_oof")]
        if stem in ENCODERS:
            with np.load(path, allow_pickle=True) as got:
                store[stem] = {key: got[key] for key in got.files}
    if not store:
        raise SystemExit("none of the clean encoders has an _oof file in %s" % args.oof)

    reference = store[next(iter(store))]
    patient = reference["patient"]
    scanner = np.array([str(s) for s in reference["scanner"]])
    n_frames = len(patient)

    # Mean probability on the true class, per ring per frame, over the encoders.
    per_ring = {}
    for target in TARGETS:
        total = np.zeros((n_bins, n_frames))
        counted = np.zeros_like(total)
        for stem in store:
            block = store[stem]
            total += np.where(block["%s_covered" % target],
                              block["%s_probability" % target], 0.0)
            counted += block["%s_covered" % target]
        with np.errstate(invalid="ignore"):
            per_ring[target] = np.where(counted > 0, total / np.maximum(counted, 1), np.nan)

    inside = {t: np.nanmean(per_ring[t][:INSIDE_HEAD], axis=0) for t in TARGETS}
    usable = np.isfinite(inside["subplane"]) & np.isfinite(inside["scanner"])
    difference = inside["scanner"][usable] - inside["subplane"][usable]

    point = float(np.median(difference))
    replicates = []
    for keep in resampler.leave_one_group_out(patient[usable]):
        replicates.append(float(np.median(difference[keep])))
    interval = Resampler.jackknife(point, replicates).as_dict()
    share_harder = float((difference > 0).mean())

    figure, panels = plt.subplots(1, 3, figsize=(7.4, 2.6), constrained_layout=True)

    # (a) the two distributions
    edges = np.linspace(0.0, 1.0, 41)
    for target in TARGETS:
        panels[0].hist(inside[target][usable], bins=edges, histtype="step", linewidth=1.2,
                       color=COLOUR[target], label=SHOWN[target])
    panels[0].axvline(1.0 / CLASSES, color="0.4", linewidth=0.8, linestyle=":")
    panels[0].text(1.0 / CLASSES + 0.015, panels[0].get_ylim()[1] * 0.55, "chance",
                   fontsize=5.5, color="0.4", rotation=90, va="center")
    # "inside the head", not "r < 1": Computer Modern OT1 maps "<" to an inverted exclamation
    # mark in text mode, the mirror of the ">" trap that hit panel b earlier. Mathmode would
    # also work; words are clearer on an axis label.
    panels[0].set_xlabel("probability of the true class (inside the head)")
    panels[0].set_ylabel("frames")
    panels[0].set_title("a  the two distributions", loc="left")
    panels[0].legend(frameon=False, loc="upper left")

    # (b) paired, frame by frame
    for machine in sorted(set(scanner[usable].tolist())):
        mine = scanner[usable] == machine
        panels[1].scatter(inside["subplane"][usable][mine], inside["scanner"][usable][mine],
                          s=1.2, alpha=0.25, linewidths=0, label=machine)
    panels[1].plot([0, 1], [0, 1], color="0.35", linewidth=0.8, linestyle="--")
    panels[1].set_xlim(0, 1)
    panels[1].set_ylim(0, 1)
    panels[1].set_xlabel("sub-plane")
    panels[1].set_ylabel("scanner")
    panels[1].set_title("b  the same frame, both targets", loc="left")
    panels[1].legend(frameon=False, loc="lower right", markerscale=4, handletextpad=0.2)
    panels[1].text(0.04, 0.80, "above the line:\nscanner easier", fontsize=5.5, color="0.3",
                   va="top")

    # (c) against radius
    centres = np.arange(0.125, 2.5, 0.25)
    radius_labels = [label for label in labels if label.startswith("[")]
    record_profile = {}
    for target in TARGETS:
        median = np.array([np.nanmedian(per_ring[target][position])
                           for position in range(len(radius_labels))])
        band = []
        for position in range(len(radius_labels)):
            values = per_ring[target][position]
            good = np.isfinite(values)
            replicate = [np.nanmedian(values[good][keep])
                         for keep in resampler.leave_one_group_out(patient[good])]
            band.append(Resampler.jackknife(float(np.nanmedian(values[good])),
                                            replicate).as_dict())
        half = np.array([(b["ci95"][1] - b["ci95"][0]) / 2.0 if b["ci95"] else np.nan
                         for b in band])
        panels[2].plot(centres[:len(median)], median, color=COLOUR[target], linewidth=1.5,
                       label=SHOWN[target])
        good = np.isfinite(median) & np.isfinite(half)
        panels[2].fill_between(centres[:len(median)][good], (median - half)[good],
                               (median + half)[good], color=COLOUR[target], alpha=0.18,
                               linewidth=0)
        record_profile[target] = {"median": [float(v) for v in median],
                                  "half_width": [None if not np.isfinite(v) else float(v)
                                                 for v in half],
                                  "labels": radius_labels}
    panels[2].axhline(1.0 / CLASSES, color="0.4", linewidth=0.8, linestyle=":")
    panels[2].axvline(1.0, color="0.3", linewidth=0.8, linestyle=":")
    panels[2].set_ylim(0, 1.02)
    panels[2].set_xlabel("normalised radius r (0 = head centre)")
    panels[2].set_ylabel("median probability of the true class")
    panels[2].set_title("c  and where", loc="left")
    panels[2].legend(frameon=False, loc="lower left")

    figure.suptitle(
        "Is the sub-plane harder than the scanner?   "
        "scanner $-$ sub-plane, median %+0.3f (95%% %+0.3f to %+0.3f), "
        "scanner easier on %.1f%% of frames"
        % (point, interval["ci95"][0] if interval["ci95"] else float("nan"),
           interval["ci95"][1] if interval["ci95"] else float("nan"),
           100 * share_harder),
        fontsize=8.5)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".pdf"))
    figure.savefig(out.with_suffix(".png"), dpi=300)

    record = {
        "commit": args.commit, "encoders": sorted(store), "n_frames": int(usable.sum()),
        "n_patients": int(np.unique(patient[usable]).size),
        "difficulty": "mean probability on the true class over rings r < 1, over the encoders",
        "paired_difference_scanner_minus_subplane": interval,
        "share_of_frames_scanner_easier": share_harder,
        "median_inside_head": {t: float(np.median(inside[t][usable])) for t in TARGETS},
        "median_inside_head_chance_corrected": {
            t: float(corrected(np.median(inside[t][usable]))) for t in TARGETS},
        "profile_against_radius": record_profile,
        "caption": (
            "Paired comparison on the same frames: every frame has a difficulty for both targets, "
            "from the same encoders through the same patient-grouped folds, so the question is "
            "the sign of a within-frame difference rather than the gap between two independent "
            "means. Difficulty is the mean probability the probes put on the true class over the "
            "rings inside the head, averaged over the %d clean encoders; both targets have three "
            "classes, so chance is 1/3 for both and the dotted line marks it. (a) the two "
            "distributions; (b) the same frames plotted against each other, points above the "
            "diagonal are frames where the scanner is easier; (c) the median against radius, "
            "which says whether the ordering holds everywhere or only inside the head. Bands and "
            "the interval in the title are delete-a-patient-group jackknives over the same twenty "
            "blocks used elsewhere in this pack, taken on the MEDIAN because the per-frame "
            "difficulty of a near-ceiling target is strongly left-skewed and a mean would follow "
            "the tail rather than the typical frame." % len(store)),
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))

    print("frames %d, patients %d, encoders %d"
          % (usable.sum(), np.unique(patient[usable]).size, len(store)), flush=True)
    for target in TARGETS:
        print("  %-10s median inside head %.3f  (chance-corrected %.3f)"
              % (SHOWN[target], np.median(inside[target][usable]),
                 corrected(np.median(inside[target][usable]))), flush=True)
    print("  scanner - sub-plane: median %+0.3f, 95%% %s, scanner easier on %.1f%% of frames"
          % (point, interval["ci95"], 100 * share_harder), flush=True)
    print("wrote %s.pdf/.png/.json" % out, flush=True)


if __name__ == "__main__":
    main()
