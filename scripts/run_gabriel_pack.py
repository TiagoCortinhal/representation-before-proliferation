#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The four-figure pack for Gabriel, 29 October, from result files already on disk.

No run is launched here and nothing from Section I appears: every number is read from a finished
result file, and each figure writes a JSON holding exactly the numbers drawn so the figure and the
table can never drift apart.

    1 convergence   share of the reliability ceiling, cross-validated disjoint-patient RSA and
                    partial RSA with the pixel RDM removed
    2 geometry      the acquisition minus plane coefficient, balanced categories, nested jackknife
    3 shift         plane accuracy on an unseen scanner against held-out patients, per encoder
    4 erasure       scanner accuracy after LEACE against random erasure of matched rank, and the
                    plane transfer it buys on the unseen scanner

One palette throughout: encoders, untrained networks and pixels keep the same three colours in
every panel, chosen to survive greyscale and the common colour-vision deficiencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Okabe-Ito, which is colour-blind safe and prints legibly in grey.
COLOUR = {"encoders": "#0072B2", "untrained": "#E69F00", "pixels": "#009E73",
          # Okabe-Ito reddish purple for the same-architecture untrained arm. A second SHADE of
          # the cross-architecture orange would have said "a variant of the same thing"; the two
          # arms are different floors measured on different pairs, so they get different hues.
          "untrained_same": "#CC79A7"}
LABEL = {"encoders": "encoders", "untrained": "untrained networks", "pixels": "pixels",
         "untrained_same": "untrained,\nsame architecture"}

# Figure 1 draws both untrained arms side by side, so "untrained networks" there is ambiguous
# against "untrained, same architecture" standing next to it. Figure 2's floor is also the
# cross-architecture arm, but it draws only one, so it keeps the shorter shared label until
# Tiago rules otherwise.
FIG1_LABEL = dict(LABEL, untrained="untrained,\ncross-architecture")
SINGLE, FULL = 3.3, 6.9

PIXEL_SPACE = "downsampled_images"
UNTRAINED_SPACES = ("random_resnet50_s0", "random_resnet50_s1", "random_resnet50_s2",
                    "random_vitb16_s0", "random_vitb16_s1", "random_vitb16_s2")


def style(plt) -> None:
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})


def save(figure, folder: Path, name: str, payload: dict, plt) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / ("%s.pdf" % name), format="pdf", dpi=600)
    figure.savefig(folder / ("%s.png" % name), dpi=300)
    plt.close(figure)
    (folder / ("%s.json" % name)).write_text(json.dumps(payload, indent=1))
    print("wrote %s.pdf/.png/.json" % (folder / name), flush=True)


def interval_bits(entry: dict) -> tuple:
    point = float(entry["point"])
    low, high = entry["ci95"]
    return point, point - float(low), float(high) - point


def floor_entry(entry: dict) -> dict:
    """One MatchedFloor summary cell, from EITHER schema, saying which interval it carries.

    The 10-pair partial was written at ``3668dea`` and nests everything under
    ``mean_difference``, whose jackknife has ``n_replicates == n_pairs``: that is the interval
    over PAIRS. The full run is written by the current code, which puts ``point`` at the top and
    offers ``quoted_interval`` -- the widest of the pair and encoder jackknives, named in
    ``quote``. Reading the two as if they were one schema would silently relabel a pair interval
    as an encoder interval, so the kind is carried out of here rather than assumed by the caller.
    """
    if entry is None:
        return {}
    if "point" in entry:
        band = entry.get("quoted_interval") or {}
        return {"point": float(entry["point"]), "ci95": band.get("ci95"),
                "n_pairs": entry.get("n_pairs"),
                "n_distinct_floors": entry.get("n_distinct_floors"),
                "interval": entry.get("quote") or "unstated",
                "schema": "current"}
    nested = entry.get("mean_difference") or {}
    if "point" not in nested:
        return {}
    return {"point": float(nested["point"]), "ci95": nested.get("ci95"),
            "n_pairs": entry.get("n_pairs"),
            "n_distinct_floors": None,
            # Not the encoder jackknife. The replicate count equals the pair count, so deleting a
            # replicate deletes a pair and leaves both of its encoders in the mean.
            "interval": "pairs",
            "schema": "pre-a7a7e1b (mean_difference); no encoder jackknife in this file"}


def matched_floor_block(source) -> dict:
    """The MatchedFloor summary, or an empty dict when the run has not landed.

    Returns the coverage as a STRING for the panel title rather than a pair of counts, because
    the figure has to say on its face whether it is the 120-pair run or the 10-pair partial. A
    panel that silently switches between the two is the one way this figure could mislead.
    """
    if source is None:
        return {}
    source = Path(source)
    if not source.exists():
        return {}
    got = json.loads(source.read_text())
    summary = got.get("summary") or {}
    if not summary:
        return {}
    pairs = got.get("pairs") or []
    measured = sum(1 for r in pairs if r.get("status") == "measured")
    total = len(pairs)
    # "patient intervals pending" named the wrong missing thing: this file's interval is over
    # pairs, and what it lacks is the encoder jackknife (schema pre-a7a7e1b, mean_difference).
    coverage = ("%d of %d pairs; interval over pairs, encoder jackknife pending" % (measured, total)
                if measured == total
                else "PARTIAL COVERAGE: %d of %d pairs; interval over pairs, "
                     "encoder jackknife pending" % (measured, total))
    return {"summary": summary, "coverage": coverage, "commit": got.get("commit"),
            "n_measured": measured, "n_pairs": total}


def figure_convergence(source: Path, floor_source, folder: Path, plt, np_) -> None:
    got = json.loads(source.read_text())
    block = got["cohorts"]["fetal_planes"]
    intervals = block["intervals"]
    # Pixels is NOT a group here. `d0_partial_disjoint.json` says so in its own design note: the
    # groups are the 120 pretrained pairs, the 9 cross-architecture and the 6 same-architecture
    # untrained pairs, and the pixel RDM is the REGRESSOR that the partial column removes. The
    # previous version carried a ("pixels", None) entry that drew nothing and a caption box
    # explaining the blank, which is a worse way of saying the same thing than leaving it out and
    # putting it in the caption.
    groups = [("encoders", "pretrained_pairs"),
              ("untrained", "random_cross_architecture"),
              ("untrained_same", "random_same_architecture")]
    kinds = [("raw", "RSA"), ("partial", "partial RSA\n(pixel RDM removed)")]

    payload = {"source": str(source), "n_frames": block["n_frames"],
               "n_categories": block["n_categories"],
               "floor": "both untrained arms drawn: cross-architecture and same-architecture",
               "mask_condition": "no-text (the paper input); no geometry control",
               "statistic": "share of each group's own split-half reliability ceiling",
               "pixels": "not a group in this source; the pixel RDM is the regressor removed in "
                         "the partial column, so it has no share of its own ceiling",
               "values": {}}

    matched = matched_floor_block(floor_source)
    n_panels = 2 + (1 if matched else 0)
    # Wider when the floor panel is present. At FULL the third panel's title and its right-hand
    # label were both clipped: the coverage string has to be legible, since it is the one thing
    # distinguishing the 10-pair partial from the 120-pair run.
    width = FULL if n_panels == 2 else FULL * 1.28
    figure, axes = plt.subplots(1, n_panels, figsize=(width, 2.8), constrained_layout=True)
    axes[1].sharey(axes[0])
    for position, (kind, title) in enumerate(kinds):
        cell = axes[position]
        for index, (name, key) in enumerate(groups):
            entry = intervals.get("%s|%s|share_of_own_ceiling" % (kind, key))
            if entry is None:
                cell.text(index, 0.02, "not in file", ha="center", fontsize=6, color="0.4",
                          rotation=90)
                continue
            point, low, high = interval_bits(entry)
            cell.bar(index, point, width=0.62, color=COLOUR[name], linewidth=0)
            cell.errorbar(index, point, yerr=[[low], [high]], fmt="none", ecolor="0.15",
                          elinewidth=0.9, capsize=2.5)
            payload["values"].setdefault(kind, {})[name] = {
                "point": point, "ci95": entry["ci95"],
                "key": "%s|%s|share_of_own_ceiling" % (kind, key)}
        cell.axhline(1.0, color="0.4", linewidth=0.6, linestyle=":")
        cell.set_xticks(range(len(groups)))
        cell.set_xticklabels([FIG1_LABEL[n] for n, _ in groups], rotation=20, ha="right")
        cell.set_title(title)
        if position == 0:
            cell.set_ylabel("share of own reliability ceiling")

    if matched:
        # The architecture-matched floor, on its OWN axis. It is a DIFFERENCE -- encoder
        # agreement minus the agreement of two untrained networks of the same architectures --
        # and the two panels beside it are a SHARE OF A CEILING. Putting a difference and a share
        # on one axis is the mistake this pack already had to fix in figure 2.
        cell = axes[2]
        bars = [("raw", "cross", "RSA\ncross-arch"), ("raw", "same", "RSA\nsame-arch"),
                ("partial", "cross", "partial\ncross-arch"),
                ("partial", "same", "partial\nsame-arch")]
        shades = {"cross": COLOUR["untrained"], "same": COLOUR["untrained_same"]}
        payload["matched_floor"] = {"source": str(floor_source),
                                    "coverage": matched["coverage"],
                                    "commit": matched.get("commit"),
                                    "statistic": "encoder agreement minus the architecture-"
                                                 "matched untrained floor, per pair",

                                    "values": {}}
        kinds_seen = set()
        for index, (kind, arm, label) in enumerate(bars):
            got_entry = floor_entry(matched["summary"].get("%s|%s" % (kind, arm)))
            if not got_entry:
                cell.text(index, 0.0, "not in file", ha="center", fontsize=6, color="0.4",
                          rotation=90)
                continue
            point = got_entry["point"]
            if got_entry.get("ci95"):
                low = point - float(got_entry["ci95"][0])
                high = float(got_entry["ci95"][1]) - point
                cell.errorbar(index, point, yerr=[[low], [high]], fmt="none", ecolor="0.15",
                              elinewidth=0.9, capsize=2.5)
            cell.bar(index, point, width=0.62, color=shades[arm], linewidth=0)
            kinds_seen.add(got_entry["interval"])
            # n_distinct_floors is how many DIFFERENT floor values enter the mean. Ten pairs from
            # two architecture groups carry two floors between them, so a tight interval over
            # those ten says the pairs agree with each other, not that ten floors were measured.
            payload["matched_floor"]["values"]["%s|%s" % (kind, arm)] = got_entry
        payload["matched_floor"]["interval"] = (
            "over " + "/".join(sorted(kinds_seen)) if kinds_seen else "none drawn")
        cell.axhline(0.0, color="0.3", linewidth=0.7)
        cell.set_xticks(range(len(bars)))
        cell.set_xticklabels([b[2] for b in bars], rotation=20, ha="right", fontsize=6)
        coverage = matched["coverage"].replace("; ", "\n")
        cell.set_title("architecture-matched floor\n%s" % coverage, fontsize=6)
        cell.set_ylabel("encoder agreement − floor")
        cell.yaxis.set_label_position("right")
        cell.yaxis.tick_right()
    save(figure, folder, "fig1_convergence", payload, plt)


def figure_geometry(source: Path, folder: Path, plt, np_) -> None:
    got = json.loads(source.read_text())
    subsets = [("all", "FETAL PLANES\n(all)"),
               ("without_Voluson_S10_and_plane_Other", "FETAL PLANES\nwithout S10 and Other")]
    payload = {
        "source": str(source), "n_draws": got.get("n_draws"),
        "per_category": got.get("per_category"),
        "statistic": "acquisition coefficient minus plane coefficient",
        "axes": "TWO. The African panel is NOT the same statistic as the FETAL PLANES panels "
                "and does not share their axis; see axis_decision",
        "axis_decision": {
            "fetal_planes": "balanced categories at %s per category, %s draws; interval is the "
                            "combined patient and subsampling standard error; the two "
                            "coefficients are stored separately and subtracted here, so the bar "
                            "is a difference while the whisker is the WIDER OF THE TWO "
                            "half-widths and not an interval on the difference"
                            % (got.get("per_category"), got.get("n_draws")),
            "african": "unbalanced -- the source states 'nothing there is subsampled' -- and a "
                       "PLAIN patient jackknife over the same 20 groups, so it carries the "
                       "patient component only. The acquisition-minus-plane difference is stored "
                       "directly with its own jackknife interval, so the whisker here IS an "
                       "interval on the difference",
            "why_separate": "three independent reasons: a different estimand (unbalanced vs "
                            "balanced), a different variance (patient-only vs patient plus "
                            "subsampling), and whiskers that mean different things. The values "
                            "also differ by roughly a factor of five, so a shared axis would "
                            "flatten the FETAL PLANES panels to invisibility",
        },
        "floor": "cross-architecture untrained networks; same-architecture check pending",
        "mask_condition": "no-text (the paper input); no geometry control",
        "values": {}}

    # Panels 1 and 2 share an axis with each other and NOT with panel 3. `sharey` is set
    # pairwise rather than globally: the African numbers run to +0.58 against a FETAL PLANES
    # range of roughly -0.16 to +0.27, and pooling them would both mislead about comparability
    # and squash the two panels that ARE comparable.
    figure, axes = plt.subplots(1, 3, figsize=(FULL, 2.6), constrained_layout=True)
    axes[1].sharey(axes[0])
    panels = [(axes[0], "fetal_planes", subsets[0]),
              (axes[1], "fetal_planes", subsets[1]),
              (axes[2], "african", ("african", "African cohort"))]
    for cell, cohort, (subset, title) in panels:
        for index, name in enumerate(("encoders", "untrained", "pixels")):
            if cohort == "fetal_planes":
                acquisition = got["fetal_planes"].get("%s|%s|acquisition" % (subset, name))
                plane = got["fetal_planes"].get("%s|%s|plane" % (subset, name))
                if acquisition is None or plane is None:
                    cell.text(index, 0.0, "not in file", ha="center", fontsize=6, color="0.4",
                              rotation=90)
                    continue
                # The difference of two jackknifed means; the two share the deleted patients, so
                # the conservative interval is the wider of the two halves carried over.
                point = float(acquisition["point"]) - float(plane["point"])
                spread = max(float(acquisition["ci95"][1]) - float(acquisition["point"]),
                             float(plane["ci95"][1]) - float(plane["point"]))
                low = high = spread
                drawn = {"acquisition": acquisition["point"], "plane": plane["point"],
                         "difference": point, "half_width_used": spread,
                         "whisker": "wider of the two coefficient half-widths, not an interval "
                                    "on the difference"}
            else:
                # The African block stores the DIFFERENCE itself, with no separate acquisition
                # and plane keys. The previous version asked for them, got None for `plane`, and
                # printed "not in file" three times: the shipped panel was empty.
                entry = got["african"].get(name)
                if entry is None or "point" not in entry:
                    cell.text(index, 0.0, "not in file", ha="center", fontsize=6, color="0.4",
                              rotation=90)
                    continue
                point = float(entry["point"])
                low = point - float(entry["ci95"][0])
                high = float(entry["ci95"][1]) - point
                drawn = {"difference": point, "ci95": entry["ci95"],
                         "standard_error": entry.get("standard_error"),
                         "n_replicates": entry.get("n_replicates"),
                         "whisker": "patient jackknife interval on the difference"}
            cell.bar(index, point, width=0.62, color=COLOUR[name], linewidth=0)
            cell.errorbar(index, point, yerr=[[low], [high]], fmt="none", ecolor="0.15",
                          elinewidth=0.9, capsize=2.5)
            payload["values"].setdefault(title.replace("\n", " "), {})[name] = drawn
        cell.axhline(0.0, color="0.3", linewidth=0.7)
        cell.set_xticks([0, 1, 2])
        cell.set_xticklabels([LABEL[n] for n in ("encoders", "untrained", "pixels")],
                             rotation=20, ha="right")
        cell.set_title(title)
    axes[0].set_ylabel("acquisition − plane coefficient\n(balanced, patient + subsampling)")
    # Its own label, because the axis is its own. A reader who takes the third panel for a
    # continuation of the first two would be comparing an unbalanced patient-only estimate
    # against a balanced one and reading the gap as a cohort effect.
    axes[2].set_ylabel("acquisition − plane coefficient\n(unbalanced, patient jackknife only)")
    axes[2].yaxis.set_label_position("right")
    axes[2].yaxis.tick_right()
    save(figure, folder, "fig2_geometry", payload, plt)


def figure_shift(source: Path, folder: Path, plt, np_) -> None:
    got = json.loads(source.read_text())
    spaces = got["spaces"]
    encoders = [s for s in spaces
                if s != PIXEL_SPACE and s not in UNTRAINED_SPACES]
    payload = {"source": str(source), "n_encoders": len(encoders),
               "statistic": "plane balanced accuracy, held-out patients against the unseen "
                            "scanner, mean over the three held-out scanners",
               "probe": "linear, the paper probe",
               "mask_condition": "no-text (the paper input); no geometry control",
               "floor": "untrained networks and pixels shown as the same three colours",
               "values": {}}

    figure, axes = plt.subplots(1, 2, figsize=(FULL, 2.8), constrained_layout=True,
                               gridspec_kw={"width_ratios": [2.1, 1.0]})
    cell, inset = axes
    order, reference_values, unseen_values = [], [], []
    for name in sorted(encoders):
        shift = spaces[name]["e2c_shift"]["none"]
        reference = spaces[name]["e2c_shift"].get("reference_held_out_patients")
        if reference is None or "unseen_scanner_mean" not in shift:
            continue
        held = (reference["linear"] if isinstance(reference, dict) and "linear" in reference
                else reference.get("plane", {}).get("linear"))
        unseen = shift["unseen_scanner_mean"]["linear"]
        if held is None:
            continue
        order.append(name)
        reference_values.append(float(held))
        unseen_values.append(float(unseen))
    position = np.arange(len(order))
    cell.plot([position, position], [reference_values, unseen_values], color="0.75",
              linewidth=0.8, zorder=1)
    cell.scatter(position, reference_values, s=16, color="0.25", zorder=3,
                 label="held-out patients, same scanners")
    cell.scatter(position, unseen_values, s=16, color=COLOUR["encoders"], zorder=3,
                 label="unseen scanner")
    cell.set_xticks(position)
    cell.set_xticklabels(order, rotation=60, ha="right")
    cell.set_ylabel("plane balanced accuracy")
    cell.axhline(1.0 / 6, color="0.4", linewidth=0.6, linestyle=":")
    cell.text(len(order) - 0.5, 1.0 / 6 + 0.01, "chance", fontsize=6, color="0.4", ha="right")
    cell.legend(frameon=False, loc="lower left")
    payload["values"] = {name: {"held_out_patients": r, "unseen_scanner_mean": u,
                                "drop": r - u}
                         for name, r, u in zip(order, reference_values, unseen_values)}

    machines = sorted({m for name in order
                       for m in spaces[name]["e2c_shift"]["none"]["per_unseen_scanner"]})
    per_machine = {m: [float(spaces[n]["e2c_shift"]["none"]["per_unseen_scanner"][m]["linear"])
                       for n in order if m in spaces[n]["e2c_shift"]["none"]["per_unseen_scanner"]]
                   for m in machines}
    for index, machine in enumerate(machines):
        values = np.asarray(per_machine[machine])
        inset.scatter(np.full(values.shape, index)
                      + np.linspace(-0.14, 0.14, values.size), values, s=9,
                      color=COLOUR["encoders"])
        inset.plot([index - 0.24, index + 0.24], [values.mean()] * 2, color="0.15",
                   linewidth=1.2)
    inset.set_xticks(range(len(machines)))
    inset.set_xticklabels(machines, rotation=30, ha="right")
    inset.set_title("by held-out scanner")
    inset.axhline(1.0 / 6, color="0.4", linewidth=0.6, linestyle=":")
    payload["per_unseen_scanner"] = {m: {"mean": float(np.mean(v)), "n": len(v)}
                                     for m, v in per_machine.items()}
    save(figure, folder, "fig3_shift", payload, plt)


def figure_erasure(source: Path, folder: Path, plt, np_) -> None:
    got = json.loads(source.read_text())
    spaces = got["spaces"]
    encoders = sorted(s for s in spaces if s != PIXEL_SPACE and s not in UNTRAINED_SPACES)
    payload = {"source": str(source),
               "statistic": "scanner balanced accuracy after erasure, and the plane transfer on "
                            "the unseen scanner that erasure buys",
               "comparison": "LEACE against random erasure of the same rank",
               "mask_condition": "no-text (the paper input); no geometry control",
               "n_encoders": len(encoders), "values": {}}

    figure, axes = plt.subplots(1, 2, figsize=(FULL, 2.6), constrained_layout=True)
    left, right = axes
    for probe, marker, shade in (("linear", "o", COLOUR["encoders"]),
                                 ("mlp", "s", COLOUR["untrained"])):
        leace, random_erasure = [], []
        for name in encoders:
            block = spaces[name]["e2b_erasure"]
            leace.append(float(block["leace"]["scanner"][probe]))
            random_erasure.append(float(block["random"]["scanner"][probe]))
        left.scatter(random_erasure, leace, s=18, marker=marker, color=shade,
                     label="%s probe" % probe)
        payload["values"].setdefault("scanner_after_erasure", {})[probe] = {
            name: {"leace": l, "random": r}
            for name, l, r in zip(encoders, leace, random_erasure)}
    limit = 1.0
    left.plot([0, limit], [0, limit], color="0.6", linewidth=0.7, linestyle="--")
    left.axhline(1.0 / 3, color="0.4", linewidth=0.6, linestyle=":")
    left.axvline(1.0 / 3, color="0.4", linewidth=0.6, linestyle=":")
    left.set_xlabel("scanner accuracy after random erasure")
    left.set_ylabel("scanner accuracy after LEACE")
    left.set_xlim(0, limit)
    left.set_ylim(0, limit)
    left.legend(frameon=False, loc="upper left")
    left.set_title("erasure of the scanner direction")

    gains_leace, gains_random = [], []
    for name in encoders:
        shift = spaces[name]["e2c_shift"]
        base = float(shift["none"]["unseen_scanner_mean"]["linear"])
        gains_leace.append(float(shift["leace"]["unseen_scanner_mean"]["linear"]) - base)
        gains_random.append(float(shift["random"]["unseen_scanner_mean"]["linear"]) - base)
    right.scatter(gains_random, gains_leace, s=18, color=COLOUR["pixels"])
    span = max(0.02, float(np.max(np.abs(gains_leace + gains_random))) * 1.15)
    right.plot([-span, span], [-span, span], color="0.6", linewidth=0.7, linestyle="--")
    right.axhline(0.0, color="0.4", linewidth=0.6)
    right.axvline(0.0, color="0.4", linewidth=0.6)
    right.set_xlim(-span, span)
    right.set_ylim(-span, span)
    right.set_xlabel("plane gain after random erasure")
    right.set_ylabel("plane gain after LEACE")
    right.set_title("transfer to the unseen scanner")
    payload["values"]["plane_gain_unseen_scanner"] = {
        name: {"leace": l, "random": r}
        for name, l, r in zip(encoders, gains_leace, gains_random)}
    save(figure, folder, "fig4_erasure", payload, plt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--convergence", required=True)
    ap.add_argument("--floor", default=None,
                    help="the MatchedFloor result; the third panel is omitted without it")
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    folder = Path(args.out)
    figure_convergence(Path(args.convergence), args.floor, folder, plt, np)
    figure_geometry(Path(args.geometry), folder, plt, np)
    figure_shift(Path(args.probes), folder, plt, np)
    figure_erasure(Path(args.probes), folder, plt, np)
    print("pack complete in %s" % folder, flush=True)


if __name__ == "__main__":
    main()
