#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R5 panel b: what a probe reads at each distance from the fetal head. Draft from real numbers.

Run::

    PYTHONPATH=src:scripts python scripts/run_radial_figure.py \\
        --reports out/<commit>/reports/radial_decoding \\
        --commit <hash> --out <folder>/r5_panel_b
    ... --delta --out <folder>/r5_panel_b_delta

Panel a is agreement and needs R3. A two-panel figure with one panel invented is worse than one
panel that is real, so this draws b and the combined figure comes later.

**Two stacked sub-panels, not one.** The spec draws panel b as a single axes with solid for the
scanner and dashed for the sub-plane. That encoding is already spent when every arm also needs its
own line style, and the first draft put sixteen lines on one axes where the three untrained arms
were indistinguishable from each other -- which mattered, because they do not agree: an untrained
SAM reads the scanner at ceiling and an untrained DINOv2-B does not. Splitting by target frees
line style to carry the arm, which is the thing a reader has to tell apart here. The two sub-panels
share an x axis and read as one panel.

**Each arm is named.** Three encoders, their three architecture-matched untrained twins, and
pixels, each with its own style and its own legend entry, because "the untrained floor" is not one
thing in these numbers.

**--delta draws each encoder against its OWN twin**, not against the twin average. Averaging the
twins was never defensible here and is actively misleading: the mean of an untrained SAM at 0.99
and an untrained DINOv2-B at 0.2 describes neither, and subtracting it would credit DINOv2-B with
training gains that belong to SAM's architecture and debit SAM for the same reason.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Okabe-Ito, which is colour-blind safe and is the palette Figures 1 and 2 already draw from.
# One colour PER ENCODER, because the previous scheme spent colour on the arm type and left all
# six encoders in the same blue, separable only by dash pattern -- six dash patterns at 1.3 pt
# are not separable on a printed page.
ENCODER_COLOUR = {
    "DINOv2-B": "#0072B2",
    "DINOv2": "#D55E00",
    "MAE-B": "#009E73",
    "Sup-ViT-B": "#CC79A7",
    "RAD-DINO": "#E69F00",
    "ConvNeXt-B": "#56B4E9",
    # The seventh Okabe-Ito hue. The palette has eight entries and black is already the mean, so
    # adding ResNet50 does not force a colour that is indistinguishable from another encoder's.
    "ResNet50": "#F0E442",
}
MEAN_COLOUR = "#000000"
PIXEL_COLOUR = "#6E6E6E"
"""Arm type is carried by line STYLE instead: solid for trained, dashed for its own twin, so an
encoder and its twin share a colour and read as a pair."""

SINGLE, FULL = 3.3, 6.9

# encoder -> (dense-map stem, its own matched twin stems)
PAIRS = {
    "DINOv2-B": ("DINOv2-B_final", ["random_DINOv2-B_s0_final"]),
    "DINOv2": ("DINOv2_final", ["random_DINOv2_s0_final"]),
    "MAE-B": ("MAE-B_final", ["random_MAE-B_s0_final"]),
    "Sup-ViT-B": ("Sup-ViT-B_final", ["random_MAE-B_s0_final"]),
    "RAD-DINO": ("RAD-DINO_final", ["random_RAD-DINO_s0_final"]),
    "ConvNeXt-B": ("ConvNeXt-B_third", ["random_ConvNeXt-B_s0_third"]),
    "ResNet50": ("ResNet50_third", ["random_ResNet50_s0_third"]),
}
"""The seven clean encoders, ResNet50 third stage having rejoined after the uniform V100S
re-extraction. Legend names are the model only: the stage is a detail that belongs
in the caption, not repeated on six lines of a legend. ConvNeXt-B is its THIRD stage, 14 x 14,
because its final stage is 7 x 7 and that is under three cells per radius bin.

ResNet50 third stage is out pending a capture check; SAM and MedSAM are in the supplement."""

WITHDRAWN = {
    "SAM": ("untrained SAM at ceiling, cause under test. An untrained SAM reads the scanner at "
            "0.970 to 0.999 chance-corrected at every radius, ABOVE the trained SAM, so the "
            "trained number cannot be read as a statement about what training encoded and "
            "trained-minus-own-twin runs 0 to -0.34. That observation is settled. The CAUSE is "
            "not. Two explanations have been tested and both failed. (1) Cell selection: SAM's "
            "visible extent after the pad transform is a perfect scanner label on these rows, "
            "2,563 of 2,563 -- but Voluson E6 (706, 1024) and Voluson S10 (709, 1024) yield the "
            "SAME 45 x 64 content cells, so cell selection cannot separate that pair, and the "
            "probe does. (2) Edge propagation through global attention: tested within Voluson E6, "
            "where 959 x 661 and 961 x 663 give an identical visible extent -- untrained SAM "
            "reads frame size there at 0.056 to 0.173 inside the head, near chance and no better "
            "than an untrained DINOv2-B, which has no padding at all. The open candidate is token "
            "grid resolution: SAM's neck is 64 x 64 over a 1024 canvas, so an untrained SAM is a "
            "high-dimensional random projection of fine local texture, and speckle and gain are "
            "machine signatures. The pooling test settles it."),
}
"""Arms withdrawn from the figure with the reason recorded, rather than quietly dropped.

Withdrawn, not deleted: the numbers stay in the R4 reports and in the JSON beside the figure, and
this string is written into both. A reader who wonders where SAM went finds the answer in the
same file as the figure.

The scope of the withdrawal is deliberately narrow now. An earlier version of this string blamed
the pad transform and extended the withdrawal to every model carrying it. That attribution did
not survive its own test and has been corrected; whether MedSAM and UltraSAM are affected is
open, and will be answered by the pooling test rather than assumed from the transform."""

PIXEL_ARM = "pixels"
TARGETS = (("scanner", "scanner", (0.0, 1.05)), ("subplane", "sub-plane", (-0.05, 0.65)))

RADIUS_CENTRES = np.arange(0.125, 2.5, 0.25)
OUTSIDE_X, BEYOND_X = 2.75, 3.05


def paired_delta(store: dict, stem: str, twins: list, target: str, labels: list,
                 suite, resampler):
    """Encoder minus its own twin, with a jackknife taken on the DIFFERENCE.

    The earlier version drew the encoder's own interval beside a difference, which is too narrow:
    it propagates the trained arm's variability and none of the twin's. The honest interval
    differences the two arms replicate by replicate, so the shared patient deletion cancels, which
    is both correct and tighter than adding two independent intervals would be.

    No probe is refitted. The out-of-fold predictions R4 saved are rescored on the rows each
    deletion retains, which is the same procedure the point estimates use.
    """
    import numpy as np_

    from representation_analysis.experiments.maps import radial_decoding

    present = [t for t in twins if t in store]
    if stem not in store or not present:
        return None, None

    def corrected_accuracy(block, keep, position):
        covered = block["%s_covered" % target][position] & keep
        if covered.sum() < 4:
            return float("nan")
        truth = block[target][covered]
        if len(np_.unique(truth)) < 2:
            return float("nan")
        got = suite.balanced_accuracy(truth, block["%s_predicted" % target][position][covered])
        return float(suite.probes.corrected(got, radial_decoding.SCANNER_CLASSES
                                            if target == "scanner"
                                            else radial_decoding.SUBPLANE_CLASSES))

    patient = store[stem]["patient"]
    everything = np_.ones(len(patient), dtype=bool)
    deletions = []
    for keep in resampler.leave_one_group_out(patient):
        mask = np_.zeros(len(patient), dtype=bool)
        mask[keep] = True
        deletions.append(mask)

    points, halves = [], []
    for position in range(len(labels)):
        left = corrected_accuracy(store[stem], everything, position)
        right = float(np_.nanmean([corrected_accuracy(store[t], everything, position)
                                   for t in present]))
        if not (np_.isfinite(left) and np_.isfinite(right)):
            points.append(np_.nan)
            halves.append(np_.nan)
            continue
        left_replicates, right_replicates = [], []
        for mask in deletions:
            a = corrected_accuracy(store[stem], mask, position)
            b = float(np_.nanmean([corrected_accuracy(store[t], mask, position)
                                   for t in present]))
            if np_.isfinite(a) and np_.isfinite(b):
                left_replicates.append(a)
                right_replicates.append(b)
        interval = resampler.paired(left, right, left_replicates, right_replicates).as_dict()
        points.append(interval["point"])
        halves.append((interval["ci95"][1] - interval["ci95"][0]) / 2.0
                      if interval["ci95"] else np_.nan)
    return np_.array(points), np_.array(halves)


def load(folder: Path) -> dict:
    return {path.stem: json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))}


def series(report: dict, target: str, labels: list) -> tuple:
    """Point estimates and jackknife half-widths for one model and one target, per bin."""
    points, errors = [], []
    for label in labels:
        got = report["per_bin"].get(label, {})
        if not got.get("measured"):
            points.append(np.nan)
            errors.append(np.nan)
            continue
        block = got[target]
        points.append(float(block["point"]))
        interval = block.get("ci95")
        errors.append(float(interval[1] - interval[0]) / 2.0 if interval else np.nan)
    return np.array(points), np.array(errors)


def mean_of(reports: dict, stems: list, target: str, labels: list) -> tuple:
    present = [stem for stem in stems if stem in reports]
    if not present:
        return None, None
    got = [series(reports[stem], target, labels) for stem in present]
    return (np.nanmean(np.vstack([p for p, _ in got]), axis=0),
            np.nanmean(np.vstack([e for _, e in got]), axis=0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--oof", default="",
                    help="directory of <arm>_oof.npz; required for --delta, whose "
                         "interval is a jackknife on the DIFFERENCE and cannot be "
                         "rebuilt from the per-arm summaries alone")
    ap.add_argument("--commit", default="")
    ap.add_argument("--delta", action="store_true",
                    help="draw each encoder minus its OWN matched twin")
    ap.add_argument("--with-categories", action="store_true",
                    help="also draw the two NON-RADIUS categories, out-of-cone and beyond 2.5, "
                         "as markers past an axis break. Off by default: they are not radii, "
                         "they stretch the x axis by a quarter for two columns of dots, and the "
                         "out-of-cone point is screen furniture rather than tissue. Their values "
                         "are written to the JSON either way, so nothing is lost by hiding them.")
    ap.add_argument("--keep-withdrawn", action="store_true",
                    help="draw the withdrawn arms too; see WITHDRAWN for why they are not drawn")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pairs = dict(PAIRS)
    withdrawn = {}
    if not args.keep_withdrawn:
        for name, why in WITHDRAWN.items():
            if name in pairs:
                pairs.pop(name)
                withdrawn[name] = why

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        # Computer Modern, the LaTeX face, from matplotlib's own bundled TTFs. text.usetex is
        # NOT used: there is no LaTeX on this host, and a figure that silently depends on one
        # would fail on whichever machine next rebuilds it. mathtext.fontset="cm" matches the
        # maths to the text, so an axis label and an exponent are the same typeface.
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "mathtext.rm": "cmr10",
        # cmr10 has no U+2212 glyph. With unicode_minus left on, every negative tick on the
        # difference colour bars renders as a missing-glyph box and matplotlib only warns.
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
        "legend.fontsize": 6, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5})
    import matplotlib.pyplot as plt

    from representation_analysis.config import Config
    from representation_analysis.probes import ProbeSuite
    from representation_analysis.resampling import Resampler

    config = Config()
    config.apply_threads()
    suite = ProbeSuite(config)
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)

    oof_store = {}
    if args.oof:
        for path in sorted(Path(args.oof).glob("*_oof.npz")):
            with np.load(path, allow_pickle=True) as got:
                oof_store[path.stem[: -len("_oof")]] = {k: got[k] for k in got.files}
    if args.delta and not oof_store:
        raise SystemExit("--delta needs --oof: its interval is a jackknife on the difference")

    reports = load(Path(args.reports))
    if not reports:
        raise SystemExit("no reports in %s" % args.reports)
    any_report = next(iter(reports.values()))
    labels = list(any_report["per_bin"])
    radius_labels = [label for label in labels if label.startswith("[")]
    support = any_report["support"]
    n_radius = len(radius_labels)

    figure, panels = plt.subplots(2, 1, figsize=(SINGLE if args.delta else 4.2,
                                             4.6 if args.delta else 5.4), sharex=True,
                                  constrained_layout=True)
    record: dict = {"commit": args.commit, "panel": "b", "delta": bool(args.delta),
                    "arms": {}, "support": support, "labels": labels,
                    "withdrawn": withdrawn,
                    "non_radius_categories_drawn": bool(args.with_categories),
                    "non_radius_categories_note": (
                        "outside_cone and beyond_2.50 are recorded in every arm's points list "
                        "regardless; --with-categories only controls whether they are drawn")}

    def draw(cell, name, points, errors, colour, style, width, label, band=True):
        xs = RADIUS_CENTRES[:n_radius]
        # linestyle= as a keyword, not the positional fmt string: a dash pattern like
        # (0, (3, 1, 1, 1)) is a valid linestyle but not a valid fmt, and matplotlib's
        # error for that case names neither the argument nor the style.
        cell.plot(xs, points[:n_radius], linestyle=style, color=colour,
                  linewidth=width, label=label)
        if band and errors is not None:
            good = np.isfinite(points[:n_radius]) & np.isfinite(errors[:n_radius])
            if good.any():
                cell.fill_between(xs[good], (points - errors)[:n_radius][good],
                                  (points + errors)[:n_radius][good], color=colour,
                                  alpha=0.13, linewidth=0)
        for position, key, x in ((labels.index("outside_cone"), "outside_cone", OUTSIDE_X),
                                 (labels.index("beyond_2.50"), "beyond_2.50", BEYOND_X)):
            if args.with_categories and np.isfinite(points[position]):
                hollow = support[key]["greyed"]
                cell.plot([x], [points[position]], marker="o", markersize=3, color=colour,
                          markerfacecolor="white" if hollow else colour,
                          markeredgecolor=colour, linestyle="none")
        record["arms"][name] = {
            "points": [None if not np.isfinite(v) else float(v) for v in points],
            "half_width": None if errors is None else
                          [None if not np.isfinite(v) else float(v) for v in errors]}

    for cell, (target, shown, limits) in zip(panels, TARGETS):
        if args.delta:
            for name, (stem, twins) in pairs.items():
                if stem not in reports:
                    continue
                values, half = paired_delta(oof_store, stem, twins, target, labels,
                                            suite, resampler)
                if values is None:
                    encoder, _ = series(reports[stem], target, labels)
                    floor, _ = mean_of(reports, twins, target, labels)
                    if floor is None:
                        continue
                    values, half = encoder - floor, None
                draw(cell, "delta_%s_%s" % (name, target), values, half,
                     ENCODER_COLOUR[name], "-", 1.4, name)
            cell.axhline(0.0, color="0.35", linewidth=0.8)
            cell.set_ylabel("%s: trained - own twin" % shown)
        else:
            stack, spread = [], []
            for name, (stem, twins) in pairs.items():
                if stem in reports:
                    points, errors = series(reports[stem], target, labels)
                    stack.append(points)
                    spread.append(errors)
                    draw(cell, "encoder_%s_%s" % (name, target), points, None,
                         ENCODER_COLOUR[name], "-", 1.0, name, band=False)
                floor, floor_error = mean_of(reports, twins, target, labels)
                if floor is not None:
                    draw(cell, "twin_%s_%s" % (name, target), floor, None,
                         ENCODER_COLOUR[name], "--", 0.8, "untrained %s" % name, band=False)
            if stack:
                mean = np.nanmean(np.vstack(stack), axis=0)
                band = np.nanmean(np.vstack(spread), axis=0)
                draw(cell, "encoders_mean_%s" % target, mean, band, MEAN_COLOUR, "-",
                     2.2, "encoders, mean")
            if PIXEL_ARM in reports:
                points, errors = series(reports[PIXEL_ARM], target, labels)
                draw(cell, "pixels_%s" % target, points, errors, PIXEL_COLOUR, ":", 1.4,
                     "pixels")
            cell.set_ylabel("%s decodability\n(chance-corrected)" % shown)
            cell.set_ylim(*limits)

        cell.axvline(1.0, color="0.3", linewidth=0.8, linestyle=":")
        for label in radius_labels:
            if support[label]["reduced_support"]:
                lower = float(label[1:].split(",")[0])
                cell.axvspan(lower, lower + 0.25, color="0.5", alpha=0.09, linewidth=0)
        if args.with_categories:
            cell.axvline(2.58, color="0.6", linewidth=0.8)
            cell.axvspan(2.58, 3.25, color="0.90", alpha=0.6, linewidth=0)
        cell.set_xlim(-0.08, 3.25 if args.with_categories else 2.52)

    panels[0].set_title("b  Where are the scanner and the anatomy read?", loc="left")
    panels[0].text(1.04, panels[0].get_ylim()[1] * 0.86, "skull\n(r = 1)", fontsize=5.5,
                   color="0.3", va="top")

    ticks = list(np.arange(0, 2.51, 0.5))
    tick_names = ["0", "0.5", "1", "1.5", "2", "2.5"]
    if args.with_categories:
        ticks += [OUTSIDE_X, BEYOND_X]
        tick_names += ["out of\ncone", "beyond\n2.5"]
    panels[1].set_xticks(ticks)
    # "beyond 2.5", not "r > 2.5". Computer Modern's OT1 text encoding maps ">" to an inverted
    # question mark, so the label rendered as "r ¿ 2.5" with no warning of any kind. Mathmode
    # ($r>2.5$) would also fix the glyph, but the words are clearer at 6.5 pt than a relation is.
    panels[1].set_xticklabels(tick_names)
    panels[1].set_xlabel("normalised radius r (0 = head centre)")
    handles, names = panels[0].get_legend_handles_labels()
    panels[1].legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.30),
                     ncol=2 if args.delta else 3, frameon=False, handlelength=2.2,
                     columnspacing=0.9)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".pdf"))
    figure.savefig(out.with_suffix(".png"), dpi=300)

    shared = (
        "Bands are delete-a-patient-group jackknife intervals over 20 blocks; a band on a mean "
        "line is the mean of that group's per-arm half-widths, not a jackknife of the mean, "
        "because the arms were not resampled jointly. Shaded from r = 2.00: the bins pass the "
        "hundred-frames-per-scanner rule but Aloka falls from 469 frames to 173. Hollow markers "
        "are greyed bins, not interpreted (beyond 2.5, Aloka 85). The profile shows where a "
        "signal is expressed in the token map, not where it comes from; patch tokens have "
        "already seen the whole image, and the causal test is the head-only control. The radius "
        "removes head size, not sampling density. The outside-cone point includes the screen "
        "elements, so a high scanner score there is expected and is not a statement about "
        "tissue. SAM's arm excludes the 31.1% of sample points its zero padding leaves without "
        "image content, scanner-correlated at Aloka 37.5%, Voluson E6 29.7%, Voluson S10 29.7%.")
    record["caption"] = (
        ("Each encoder minus its OWN architecture-matched untrained twin, per radius bin. Not "
         "minus the twin average: an untrained SAM reads the scanner at ceiling and an untrained "
         "DINOv2-B does not, so their mean describes neither arm and subtracting it would credit "
         "DINOv2-B with gains belonging to SAM's architecture. " + shared)
        if args.delta else
        ("Chance-corrected decodability of the scanner (top) and the brain sub-plane (bottom) "
         "from the mean feature of each radius bin, one vector per frame per bin, probed with "
         "patient-grouped folds. Encoders in blue, their architecture-matched untrained twins in "
         "orange, pixels in green; line style identifies the architecture and each twin carries "
         "its own entry, because the three twins do not agree. The untrained SAM sits at 0.97 to "
         "0.999 for the scanner at every radius, above the trained SAM, so SAM's floor is at the "
         "ceiling and no mean floor is drawn. " + shared))
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("wrote %s.pdf/.png/.json" % out, flush=True)
    print("arms: %s" % ", ".join(sorted(record["arms"])), flush=True)


if __name__ == "__main__":
    main()
