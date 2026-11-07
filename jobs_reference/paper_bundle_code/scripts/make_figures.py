#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""F2, F3 and F4. Pure plotting: every number comes from `figure_data.json` and none is computed.

**The constraint from the figure plan, enforced in code rather than in review.** No figure quotes a
single k, a single width, or a point estimate without its interval where one exists. `require()`
refuses to draw a series whose interval is missing unless the series carries an explicit reason, so
a dropped interval fails the build instead of shipping silently.

**PDF is primary.** The PNG is byte-reproducible only under conda-forge matplotlib with
freetype 2.14.1; the PDF is environment-independent. Both are written, the PDF is the artefact.

F3 (a) agreement against COMPETENCE -- the variable that makes the two ladders one finding -- with
       the panel as a between-model band that is explicitly NOT a capacity measurement.
   (b) inside-share against EFFECTIVE RANK, not nominal width, with the rank-matched null behind.
F2 (a) sorted principal angles, basis-preserved FIRST on the page, then
   (b) the five targets' decodability as paired bars. Order matters: a reader who meets the bars
       first reads the brightness fall as damage rather than as the intervention working.
F4     span-normalised score per encoder, sorted, coloured by pretraining objective, both mask arms
       as paired markers, floor 0 and ceiling 1 by construction, SAM's negative value marked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OBJECTIVE_COLOUR = {
    "self-distillation": "#1f4e79", "language-image": "#2e7d32",
    "supervised-classification": "#c0504d", "masked-image": "#7b4fa0",
    "segmentation": "#e08214", "denoising": "#555555", None: "0.5"}


def require(label: str, interval, reason: str | None = None):
    """Refuse to draw a point estimate whose interval is missing without a stated reason."""
    if interval is None and not reason:
        raise SystemExit("REFUSING: %s has no interval and no reason recorded. The figure plan "
                         "forbids a point estimate without its interval where one exists." % label)
    return interval


def save(figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("%s.%s" % (name, extension)), bbox_inches="tight")
    print("  wrote %s.pdf and %s.png" % (name, name))


SHORT = {"CLIP-LAION-B": "CLIP-L/B", "supervised-classification": "supervised"}


def label_points(axis, points: list, fontsize: float = 6.0, gap: float = 0.052) -> list:
    """Place labels with repulsion; return the ones that still collide, for numbering.

    Repulsion runs in AXES coordinates so a log x-axis and a linear y-axis are treated alike, and
    the offsets are seeded deterministically from each point's position rather than randomly, so
    the figure is reproducible.
    """
    import numpy as np

    transform = axis.transAxes.inverted().transform
    to_axes = lambda xy: transform(axis.transData.transform(xy))
    base = np.array([to_axes(p["xy"]) for p in points], dtype=float)
    placed = base + np.array([[0.016, 0.016]] * len(base))
    # Each label is pushed away from every other until they are at least `gap` apart. Twenty
    # passes is enough for sixteen points and keeps the result deterministic.
    for _ in range(60):
        moved = False
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                delta = placed[i] - placed[j]
                distance = float(np.hypot(*delta))
                if distance < gap:
                    if distance < 1e-9:
                        delta = np.array([0.01, -0.01])
                        distance = float(np.hypot(*delta))
                    push = (gap - distance) / 2.0 * delta / distance
                    placed[i] += push
                    placed[j] -= push
                    moved = True
        if not moved:
            break
    collided = []
    for index, point in enumerate(points):
        others = [k for k in range(len(placed)) if k != index]
        nearest = min(float(np.hypot(*(placed[index] - placed[k]))) for k in others) \
            if others else 1.0
        if nearest < gap * 0.72:
            collided.append(index)
            continue
        axis.annotate(point["text"], xy=point["xy"], xycoords="data",
                      xytext=placed[index], textcoords="axes fraction",
                      fontsize=fontsize, color=point.get("colour", "0.25"),
                      ha="left", va="center",
                      arrowprops=dict(arrowstyle="-", linewidth=0.4, color="0.6",
                                      shrinkA=0, shrinkB=2))
    return collided


def figure_three(data: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f3a, f3b = data["f3a"], data["f3b"]
    objectives = {name: block.get("objective")
                  for name, block in data["f4"]["encoders"].items()}
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    # ---- (a) MAIN PANEL: two populations only ----
    #
    # Two populations only: the autoencoder ladder and the sixteen pretrained encoders. The
    # parameter ladder is not here at all -- against COMPETENCE it collapses to five overlapping
    # squares in the busiest region, because competence is flat across it too.
    axis = axes[0]
    panel = f3a["panel"]
    series = f3a["latent_ladder"]
    clean = [i for i, note in enumerate(series["note"]) if note is None]
    x = [series["competence"][i] for i in clean]
    y = [series["agreement"][i] for i in clean]
    intervals = [require("latent rung %s" % series["rung_ids"][i],
                         series["competence_interval"][i]) for i in clean]
    errors = np.array([[x[j] - intervals[j][0], intervals[j][1] - x[j]]
                       for j in range(len(x))]).T
    axis.errorbar(x, y, xerr=errors, fmt="o-", color="#1f4e79", markersize=5.5,
                  linewidth=1.6, capsize=2, elinewidth=0.7,
                  label="convolutional autoencoders trained on this cohort,\n"
                        "one dot per bottleneck width d (%d rungs, d = 2 to 256)" % len(clean))
    # Labelled by CAPACITY, which is the variable the series varies. Offsets alternate so the
    # closely spaced wide rungs do not stack on one another.
    for position, index in enumerate(clean):
        offset = (-15, 8) if position % 2 else (10, -4)
        axis.annotate("d=%d" % series["rung_ids"][index],
                      xy=(series["competence"][index], series["agreement"][index]),
                      xytext=offset, textcoords="offset points", fontsize=6.4,
                      color="#1f4e79", ha="center", fontweight="medium")

    points = []
    for name, block in panel["per_encoder"].items():
        colour = OBJECTIVE_COLOUR.get(objectives.get(name), "0.45")
        axis.scatter(block["competence"], block["agreement_mean_vs_others"], s=42,
                     facecolor=colour, edgecolor="white", linewidth=0.6, zorder=3)
        points.append({"xy": (block["competence"], block["agreement_mean_vs_others"]),
                       "text": SHORT.get(name, name), "colour": colour})
    collided = label_points(axis, points)
    if collided:
        # Numbered rather than shrunk: reducing the type to fit is how a figure becomes unreadable
        # at print size.
        keyed = []
        for order, index in enumerate(collided, start=1):
            axis.annotate("%d" % order, xy=points[index]["xy"], xytext=(4, -6),
                          textcoords="offset points", fontsize=6.0,
                          color=points[index]["colour"])
            keyed.append("%d %s" % (order, points[index]["text"]))
        print("    numbered %d colliding labels: %s" % (len(collided), keyed))

    low, high = panel["band_2_5_97_5"]
    axis.axhspan(low, high, color="0.88", alpha=0.7, linewidth=0, zorder=0)
    axis.axhline(panel["band_mean"], color="0.45", linewidth=0.9, linestyle="--", zorder=1,
                 label="panel mean %.3f (band: 2.5-97.5%%)" % panel["band_mean"])
    # The competence GAP between the ladder's top and the panel is left visible -- not broken, not
    # compressed. It is the saturation the caption has to own.
    axis.set_xlabel("competence (plane accuracy, 4,878 analysis frames)")
    axis.set_ylabel("agreement with the panel (mutual k-NN, k=%d)" % panel["k"])
    axis.set_title("(a) agreement tracks COMPETENCE", fontsize=9.5)
    axis.grid(True, linewidth=0.3, alpha=0.35)
    axis.legend(frameon=False, fontsize=6.4, loc="upper left")

    # The parameter ladder is NOT drawn on panel (a) (Tiago, 3 Nov). It was an inset here and was
    # overplotting the encoder cloud; panel (a) now holds two populations only -- the autoencoder
    # ladder and the sixteen pretrained encoders. The parameter-ladder numbers remain in
    # figure_data.json ("parameter_ladder") and in the work order: 172x parameters at a fixed
    # bottleneck of 64 move agreement by 0.0075 and competence by 0.0215, and the 160M rung is
    # flagged there as an optimisation failure.

    # ---- (b) inside-share against effective rank, panel encoders NAMED ----
    axis = axes[1]
    rungs = f3b["rungs"]
    ranks = [p["effective_rank"] for p in rungs]
    axis.fill_between(ranks, [p["null_mean"] for p in rungs], [p["null_max"] for p in rungs],
                      color="#c0504d", alpha=0.18, linewidth=0,
                      label="rank-matched null, mean to max (%d draws)" % f3b["draws"])
    axis.plot(ranks, [p["null_p95"] for p in rungs], color="#c0504d", linewidth=1.0,
              linestyle="--", label="null 95th percentile")
    axis.plot(ranks, [p["observed"] for p in rungs], "o-", color="#1f4e79", markersize=5,
              linewidth=1.6,
              label="autoencoder ladder, labelled by bottleneck width d")
    for position, point in enumerate(rungs):
        offset = (6, 9) if position % 2 else (6, -12)
        axis.annotate("d=%s" % point["label"].replace("AE", ""),
                      xy=(point["effective_rank"], point["observed"]),
                      xytext=offset, textcoords="offset points", fontsize=6.4,
                      color="#1f4e79", ha="left", fontweight="medium")
    panel_points = []
    for point in f3b["panel"]:
        name = point["label"].split(":", 1)[1]
        colour = OBJECTIVE_COLOUR.get(objectives.get(name), "0.45")
        axis.scatter(point["effective_rank"], point["observed"], s=42, facecolor=colour,
                     edgecolor="white", linewidth=0.6, zorder=3)
        panel_points.append({"xy": (point["effective_rank"], point["observed"]),
                             "text": SHORT.get(name, name), "colour": colour})
    label_points(axis, panel_points, gap=0.060)
    loo = f3b["leave_one_out"]
    if loo.get("panel_interval"):
        low, high = loo["panel_interval"]
        axis.axhspan(low, high, color="0.88", alpha=0.7, linewidth=0, zorder=0,
                     label="panel leave-one-out (2.5-97.5%%): %.3f-%.3f" % (low, high))
    narrow = min(rungs, key=lambda p: p["effective_rank"])
    axis.annotate("narrowest rung (d=%s): %.3f\nnull max %.3f, p=%.4f"
                  % (narrow["label"].replace("AE", ""), narrow["observed"], narrow["null_max"],
                     narrow["p_value"]),
                  xy=(narrow["effective_rank"], narrow["observed"]),
                  xytext=(narrow["effective_rank"] * 2.6, narrow["observed"] - 0.30),
                  fontsize=6.0, arrowprops=dict(arrowstyle="-", linewidth=0.6, color="0.3"))
    axis.set_xscale("log")
    axis.set_xlabel("effective rank (participation ratio), log scale")
    axis.set_ylabel("variance share inside the 37-direction shared basis")
    axis.set_title("(b) inside-share against EFFECTIVE RANK", fontsize=9.5)
    axis.grid(True, linewidth=0.3, alpha=0.35, which="both")
    axis.legend(frameon=False, fontsize=6.2, loc="lower left")

    # TWO legends on panel (a), added as separate artists: merging handle lists by hand is how a
    # legend ends up with labels attached to the wrong markers.
    series_legend = axes[0].get_legend()
    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=5.5, color=colour,
                          label=SHORT.get(objective, objective))
               for objective, colour in OBJECTIVE_COLOUR.items() if objective]
    # Placed BELOW the axes so it never competes with the data for space.
    objective_legend = figure.legend(handles=handles, frameon=False, fontsize=6.4,
                                     loc="lower center", bbox_to_anchor=(0.5, -0.085),
                                     title="pretraining objective (shared with F4 and F6)",
                                     title_fontsize=6.6, ncol=6)
    if series_legend is not None:
        axes[0].add_artist(series_legend)
    save(figure, out, "fig_f3_capacity_competence")
    plt.close(figure)


def figure_two(data: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f2a, f2b = data["f2a"], data["f2b"]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)

    # ---- (a) FIRST on the page: the basis is preserved ----
    axis = axes[0]
    angles = np.sort(np.asarray(f2a["angles_deg"], dtype=float))
    reference = np.sort(np.asarray(f2a["random_reference_angles_deg"], dtype=float))
    index = np.arange(1, len(angles) + 1)
    axis.plot(index, angles, "o-", color="#1f4e79", markersize=3.4, linewidth=1.4,
              label="original vs normalised (overlap %.4f)" % f2a["overlap"])
    axis.plot(np.arange(1, len(reference) + 1), reference, "s--", color="#c0504d",
              markersize=3.0, linewidth=1.0,
              label="random subspace reference (overlap %.4f)" % f2a["random_overlap"])
    axis.axhline(float(np.median(angles)), color="0.35", linewidth=0.8, linestyle=":",
                 label="median %.2f deg" % float(np.median(angles)))
    axis.axhline(90.0, color="0.75", linewidth=0.7)
    axis.set_ylim(0, 95)
    axis.set_xlabel("principal angle index (sorted)")
    axis.set_ylabel("principal angle (degrees)")
    axis.set_title("(a) the shared basis SURVIVES intensity normalisation", fontsize=9)
    axis.grid(True, linewidth=0.3, alpha=0.4)
    # Lower right: the random reference runs along the top of this panel, which is where an
    # upper-left legend lands.
    axis.legend(frameon=False, fontsize=6.4, loc="lower right")

    # ---- (b) SECOND: only brightness moves ----
    axis = axes[1]
    order = ["brightness", "scanner", "operator", "plane", "sub_plane"]
    positions = np.arange(len(order))
    bar_width = 0.36
    for offset, arm, colour in ((-bar_width / 2, "original", "#1f4e79"),
                                (bar_width / 2, "znorm", "#e08214")):
        heights, errors = [], [[], []]
        for target in order:
            block = f2b["targets"][target][arm]
            value = block["corrected"]
            interval = require("%s %s" % (target, arm), block["interval"])
            heights.append(value)
            # Clamped at zero, and the clamp is reported rather than hidden. With five folds the
            # 2.5th percentile is essentially the minimum, so a negative arm here would mean the
            # value and its folds are on different scales -- the defect this figure already hit
            # once. The clamp keeps a correct interval drawable while making a wrong one visible.
            lower, upper = value - interval[0], interval[1] - value
            if lower < -1e-9 or upper < -1e-9:
                print("    WARNING %s %s: interval [%.4f, %.4f] does not bracket the value %.4f"
                      % (target, arm, interval[0], interval[1], value))
            errors[0].append(max(lower, 0.0))
            errors[1].append(max(upper, 0.0))
        axis.bar(positions + offset, heights, bar_width, color=colour,
                 label="original" if arm == "original" else "per-image z-scored",
                 yerr=np.array(errors), capsize=2, error_kw={"elinewidth": 0.7})
    for position, target in zip(positions, order):
        delta = f2b["targets"][target]["delta"]
        axis.annotate("%+.3f" % delta, xy=(position, 1.02), ha="center", fontsize=6.2,
                      color="0.25")
    axis.set_xticks(positions)
    axis.set_xticklabels([t.replace("_", "-") for t in order], fontsize=7)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("chance-corrected decodability at width %d" % f2b["width"])
    axis.set_title("(b) ONLY brightness moves; scanner is untouched", fontsize=9)
    axis.grid(True, axis="y", linewidth=0.3, alpha=0.4)
    axis.legend(frameon=False, fontsize=6.4, loc="lower left")
    save(figure, out, "fig_f2_normalisation")
    plt.close(figure)


def figure_four(data: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f4 = data["f4"]
    # The 7x7 arm shares ONE floor and ONE ceiling across all encoders -- that is precisely what
    # pooling to a common grid buys -- so its span denominator is read from the encoders whose
    # NATIVE grid is already 7x7 and asserted to agree.
    sevens = {name: block["ceiling"] for name, block in f4["encoders"].items()
              if block.get("native_grid") == [7, 7]}
    if not sevens or len(set(round(v, 6) for v in sevens.values())) != 1:
        raise SystemExit("REFUSING: the 7x7 ceiling is not single-valued across %s; the common-grid "
                         "arm's span normalisation would use an undefined denominator" % sevens)
    ceiling_7 = list(sevens.values())[0]
    floor_7 = f4["common_floor"]
    span_7 = ceiling_7 - floor_7

    rows = []
    for name, block in f4["encoders"].items():
        native = block.get("native")
        shared = block.get("common_grid_7x7", {}).get("residual", {})
        if native is None or not shared:
            continue
        rows.append({
            "name": name, "objective": block["objective"], "grid": block["native_grid"],
            "native": native["span_normalised"],
            "native_interval": require("%s native" % name, native["interval"]),
            "common": (shared["dice"] - floor_7) / span_7,
            "common_interval": [(v - floor_7) / span_7 for v in
                                require("%s common" % name, shared["interval"])]})
    rows.sort(key=lambda r: -r["native"])

    figure, axis = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    positions = np.arange(len(rows))
    for index, row in enumerate(rows):
        colour = OBJECTIVE_COLOUR.get(row["objective"], "0.5")
        axis.plot([row["common"], row["native"]], [index, index], color=colour, linewidth=0.8,
                  alpha=0.45, zorder=1)
        axis.errorbar([row["native"]], [index],
                      xerr=[[row["native"] - row["native_interval"][0]],
                            [row["native_interval"][1] - row["native"]]],
                      fmt="o", color=colour, markersize=5.5, capsize=2, elinewidth=0.7, zorder=3)
        axis.errorbar([row["common"]], [index],
                      xerr=[[row["common"] - row["common_interval"][0]],
                            [row["common_interval"][1] - row["common"]]],
                      fmt="s", color=colour, markersize=4.2, markerfacecolor="white",
                      capsize=2, elinewidth=0.7, zorder=2)
    axis.axvline(0.0, color="0.2", linewidth=1.0)
    axis.axvline(1.0, color="0.2", linewidth=1.0, linestyle="--")
    axis.text(0.015, -0.75, "floor: the spatial prior alone", fontsize=6.2, color="0.3",
              va="center")
    axis.text(0.985, -0.75, "ceiling: the grid's own limit", fontsize=6.2, color="0.3",
              ha="right", va="center")
    negative = [r for r in rows if r["native"] < 0]
    for row in negative:
        index = rows.index(row)
        # Placed LEFT of the point and one row UP: SAM is the bottom row, so a callout offset
        # downward and to the right leaves the axes and crosses its neighbour.
        axis.annotate("%s %+.4f\nBELOW its own floor\nat its own 64x64 grid"
                      % (row["name"], row["native"]),
                      xy=(row["native"], index), xytext=(-0.52, index - 1.6), fontsize=6.2,
                      color="#8c2d04", ha="left", va="center",
                      arrowprops=dict(arrowstyle="->", linewidth=0.8, color="#8c2d04"))
    axis.set_yticks(positions)
    axis.set_yticklabels(["%s  %dx%d" % (r["name"], r["grid"][0], r["grid"][1]) for r in rows],
                         fontsize=6.8)
    axis.invert_yaxis()
    axis.set_xlabel("span-normalised head localisation:  (Dice - floor) / (ceiling - floor)")
    axis.set_title("Head localisation, both arms. Circles: native grid, whole representation.\n"
                   "Squares: 7x7 common grid, residual component.", fontsize=8.5)
    axis.grid(True, axis="x", linewidth=0.3, alpha=0.4)
    handles = [plt.Line2D([], [], color=colour, marker="o", linestyle="none", markersize=5,
                          label=objective)
               for objective, colour in OBJECTIVE_COLOUR.items() if objective]
    axis.legend(handles=handles, frameon=False, fontsize=6.2, loc="lower right",
                title="pretraining objective", title_fontsize=6.4)
    note = ("Limitation: three of the four segmentation-pretrained encoders are SAM lineage, "
            "i.e. promptable segmentation.\nTheir image encoders feed a prompt-conditioned "
            "decoder, so they have no reason to encode head-against-background linearly.\n"
            "These arms are therefore substantially a statement about one pretraining recipe "
            "rather than about an objective class.")
    save(figure, out, "fig_f4_mask_span")
    plt.close(figure)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", nargs="*", default=["f2", "f3", "f4"])
    args = ap.parse_args()

    data = json.loads(Path(args.data).read_text())
    out = Path(args.out)
    builders = {"f2": figure_two, "f3": figure_three, "f4": figure_four}
    for name in args.figure:
        print("building %s" % name.upper(), flush=True)
        builders[name](data, out)
    print("MAKE_FIGURES_DONE")


if __name__ == "__main__":
    main()
