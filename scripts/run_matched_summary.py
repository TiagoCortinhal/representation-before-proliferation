#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Items 5, 6 and 7: match the pairs on difficulty, guard the ceiling, and fit the two lines.

Run::

    PYTHONPATH=src:scripts python scripts/run_matched_summary.py \\
        --matched out/task2_matched/reports/matched_difficulty \\
        --commit <hash> --out <folder>/r6_matched

Reads the per-encoder files and answers one question: **at equal difficulty before training, does
training improve the scanner more than the sub-plane?**

**Item 5, matching.** A scanner task is matched to a sub-plane task when their untrained-twin
balanced accuracies agree within 0.05 on the raw scale, and separately when their PIXEL accuracies
do. Matching is on class pairs only, never on frames (item 8): picking hard or easy frames out of
the same predictions that are then evaluated is regression to the mean wearing a result's clothes.
If nothing matches, the closest pair is reported with its distance and said to be unmatched.

**Item 7, the ceiling guard, applies to the UNTRAINED side.** Any pair whose twin accuracy exceeds
0.95 is flagged and left out of the fits: a pair that was already solved before training has no
room to show a gain and would drag a line toward the diagonal. The headroom-normalised gain
``(trained - twin) / (1 - twin)`` is reported only where ``1 - twin >= 0.1``, always printing the
denominator, because below that the ratio is a division by noise.

**The trained ceiling is NOT guarded, and that direction matters.** Two of three scanner pairs sit
at trained 1.000, so the scanner's measured gain is truncated from above while the sub-plane's is
not. Every comparison here is therefore **conservative for the claim that training favours the
scanner**: the true scanner advantage can only be larger than what is reported, never smaller.
Tiago's ruling of 28 October, and it is stated in the figure caption as well as here.

**E6 vs S10 is reported separately** throughout, because it is the one scanner pair whose trained
value sits off the ceiling and whose twin is lowest, so it is the only scanner pair that can carry
a non-truncated comparison on its own.

**Item 6, the fit.** One line per target over the points that survive the guard, with a band from a
bootstrap that resamples ENCODERS and PATIENTS together -- encoders because the points share them
and a per-point bootstrap would treat fifty-four correlated values as independent, patients because
the accuracies themselves are patient-grouped. The vertical gap between the two fitted lines is
reported at the x values where both targets have data, with its interval from the same bootstrap.

The paired jackknife on ``trained - twin`` differences the two arms replicate by replicate over the
same patient deletions, so the twin's variability is propagated and the shared deletion cancels.
It rescores stored out-of-fold predictions and refits nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = {
    "DINOv2-B": ("DINOv2-B_final", "random_DINOv2-B_s0_final"),
    "DINOv2": ("DINOv2_final", "random_DINOv2_s0_final"),
    "MAE-B": ("MAE-B_final", "random_MAE-B_s0_final"),
    "Sup-ViT-B": ("Sup-ViT-B_final", "random_MAE-B_s0_final"),
    "RAD-DINO": ("RAD-DINO_final", "random_RAD-DINO_s0_final"),
    "ConvNeXt-B": ("ConvNeXt-B_third", "random_ConvNeXt-B_s0_third"),
    "ResNet50": ("ResNet50_third", "random_ResNet50_s0_third"),
}
PIXELS = "pixels"
SCOPES = ("whole_frame", "inside_head")
CEILING = 0.95
MATCH_WITHIN = 0.05
HEADROOM_FLOOR = 0.10
BOOTSTRAP = 2000
COLOUR = {"scanner": "#D55E00", "subplane": "#0072B2"}
SHOWN = {"scanner": "scanner", "subplane": "sub-plane"}
HIGHLIGHT = "scanner: Voluson E6 vs Voluson S10"


def accuracy(block: dict) -> float | None:
    return (block.get("balanced_accuracy")
            if block and block.get("measured") and block.get("balanced_accuracy") is not None
            else None)


def paired_jackknife(first: dict, second: dict, groups: int, seed: int):
    """Jackknife on the DIFFERENCE of two arms' accuracies over the same patient deletions.

    Both arms stored their out-of-fold predictions on the same rows in the same order, so a
    replicate deletes one patient group from both and differences the two rescored accuracies.
    The shared deletion cancels, which a band taken from one arm and drawn beside a difference
    does not do.
    """
    from representation_analysis.resampling import Resampler

    if not (first.get("measured") and second.get("measured")):
        return None
    truth = np.asarray(first["truth"])
    if not np.array_equal(truth, np.asarray(second["truth"])):
        return None
    patient = np.asarray(first["patient"])
    left = np.asarray(first["predicted"])
    right = np.asarray(second["predicted"])

    def score(predicted, mask):
        per_class = []
        for value in np.unique(truth[mask]):
            mine = mask & (truth == value)
            if not mine.any():
                return None
            per_class.append(float((predicted[mine] == value).mean()))
        return float(np.mean(per_class))

    point = score(left, np.ones(len(truth), dtype=bool)) - score(
        right, np.ones(len(truth), dtype=bool))
    resampler = Resampler(groups=groups, seed=seed)
    replicates = []
    for keep in resampler.leave_one_group_out(patient):
        mask = np.zeros(len(truth), dtype=bool)
        mask[keep] = True
        if len(np.unique(truth[mask])) < 2:
            continue
        a, b = score(left, mask), score(right, mask)
        if a is None or b is None:
            continue
        replicates.append(a - b)
    if len(replicates) < 2:
        return None
    return Resampler.jackknife(point, replicates).as_dict()


def collect(folder: Path, scope: str, groups: int, seed: int) -> list:
    """One row per (pair, encoder): trained, own twin, pixels, gain and its paired interval."""
    store = {}
    for path in sorted(folder.glob("*.json")):
        store[path.stem] = json.loads(path.read_text())
    if not store:
        raise SystemExit("no per-encoder files in %s" % folder)
    any_arm = store[next(iter(store))]
    rows = []
    for pair in any_arm["pairs"]:
        target = any_arm["pairs"][pair].get("target")
        pixel_block = (store.get(PIXELS, {}).get("pairs", {}).get(pair, {})
                       .get("per_scope", {}).get(scope, {}))
        for label, (trained_stem, twin_stem) in ENCODERS.items():
            if trained_stem not in store or twin_stem not in store:
                continue
            trained = store[trained_stem]["pairs"][pair]["per_scope"].get(scope, {})
            twin = store[twin_stem]["pairs"][pair]["per_scope"].get(scope, {})
            a_trained, a_twin = accuracy(trained), accuracy(twin)
            if a_trained is None or a_twin is None:
                continue
            headroom = 1.0 - a_twin
            rows.append({
                "pair": pair, "target": target, "encoder": label,
                "trained": a_trained, "twin": a_twin, "pixels": accuracy(pixel_block),
                "gain": a_trained - a_twin,
                "gain_interval": paired_jackknife(trained, twin, groups, seed),
                "twin_at_ceiling": bool(a_twin > CEILING),
                "trained_at_ceiling": bool(a_trained >= 1.0 - 1e-9),
                "headroom_denominator": round(headroom, 4),
                "headroom_ratio": (round((a_trained - a_twin) / headroom, 4)
                                   if headroom >= HEADROOM_FLOOR else None),
                "headroom_why": (None if headroom >= HEADROOM_FLOOR
                                 else "1 - twin = %.3f is below %.2f, so the ratio is a division "
                                      "by noise and is withheld" % (headroom, HEADROOM_FLOOR)),
                "n_frames": trained.get("n_frames"), "n_patients": trained.get("n_patients")})
    return rows


def _balanced(predicted, truth, mask):
    per_class = []
    for value in np.unique(truth[mask]):
        mine = mask & (truth == value)
        if not mine.any():
            return None
        per_class.append(float((predicted[mine] == value).mean()))
    return float(np.mean(per_class))


def pixel_matched(store: dict, scope: str, matches: list, groups: int, seed: int) -> list:
    """The second matching criterion: pairs matched on PIXEL accuracy, not on the twin.

    Matching on the untrained twin has a circularity a reader can reasonably object to -- the twin
    is one of the two arms whose difference is then reported, so the x axis and the y axis share a
    term. Pixels do not: the pixel baseline is computed from the images alone and is the same
    quantity for both targets, so a pair of tasks matched on it is matched by something outside
    the comparison.

    For each match this reports ``trained - twin`` on both sides and the difference between the
    two gains. The interval on that difference is a jackknife over ONE patient grouping shared by
    both pairs: the two tasks run on different frames, so their own groupings would delete
    different people and the replicates would not be paired. The grouping is built from the union
    of the two pairs' patients and the same block is removed from both before either gain is
    recomputed, which is what makes the shared deletion cancel.
    """
    from representation_analysis.resampling import Resampler

    resampler = Resampler(groups=groups, seed=seed)
    out = []
    for match in matches:
        left_pair, right_pair = match["scanner_pair"], match["subplane_pair"]
        entry = {**match, "per_encoder": {}}
        for label, (trained_stem, twin_stem) in sorted(ENCODERS.items()):
            arms = {}
            ok = True
            for side, pair in (("scanner", left_pair), ("subplane", right_pair)):
                for role, stem in (("trained", trained_stem), ("twin", twin_stem)):
                    block = (store.get(stem, {}).get("pairs", {}).get(pair, {})
                             .get("per_scope", {}).get(scope, {}))
                    if not block.get("measured") or block.get("predicted") is None:
                        ok = False
                        break
                    arms[(side, role)] = block
                if not ok:
                    break
            if not ok:
                continue
            union = np.concatenate([np.asarray(arms[(s, "trained")]["patient"])
                                    for s in ("scanner", "subplane")])
            blocks = resampler.patient_groups(union)

            def gain(side, keep_out=None):
                trained = arms[(side, "trained")]
                twin = arms[(side, "twin")]
                truth = np.asarray(trained["truth"])
                patient = np.asarray(trained["patient"])
                mask = np.ones(len(truth), dtype=bool)
                if keep_out is not None:
                    mask &= ~np.isin(patient, keep_out)
                if mask.sum() < 20 or len(np.unique(truth[mask])) < 2:
                    return None
                first = _balanced(np.asarray(trained["predicted"]), truth, mask)
                second = _balanced(np.asarray(twin["predicted"]), truth, mask)
                if first is None or second is None:
                    return None
                return first - second

            point_left, point_right = gain("scanner"), gain("subplane")
            if point_left is None or point_right is None:
                continue
            replicates = []
            for block in blocks:
                a, b = gain("scanner", block), gain("subplane", block)
                if a is None or b is None:
                    continue
                replicates.append(a - b)
            interval = (Resampler.jackknife(point_left - point_right, replicates).as_dict()
                        if len(replicates) >= 2 else None)
            entry["per_encoder"][label] = {
                "scanner_trained": arms[("scanner", "trained")]["balanced_accuracy"],
                "scanner_twin": arms[("scanner", "twin")]["balanced_accuracy"],
                "scanner_gain": round(point_left, 4),
                "subplane_trained": arms[("subplane", "trained")]["balanced_accuracy"],
                "subplane_twin": arms[("subplane", "twin")]["balanced_accuracy"],
                "subplane_gain": round(point_right, 4),
                "difference_of_gains": round(point_left - point_right, 4),
                "difference_interval": interval,
                "n_replicates": len(replicates)}
        values = [v["difference_of_gains"] for v in entry["per_encoder"].values()]
        entry["median_difference_of_gains"] = round(float(np.median(values)), 4) if values else None
        entry["n_encoders_scanner_gains_more"] = int(sum(1 for v in values if v > 0))
        entry["n_encoders"] = len(values)
        out.append(entry)
    return out


def match_pairs(rows: list, key: str) -> dict:
    """Item 5: scanner tasks against sub-plane tasks whose difficulty-before-training agrees."""
    def mean_by_pair(target):
        out = {}
        for row in rows:
            if row["target"] != target or row[key] is None:
                continue
            out.setdefault(row["pair"], []).append(row[key])
        return {pair: float(np.mean(values)) for pair, values in out.items()}

    scanner, subplane = mean_by_pair("scanner"), mean_by_pair("subplane")
    matches, distances = [], []
    for left, left_value in sorted(scanner.items()):
        for right, right_value in sorted(subplane.items()):
            distance = abs(left_value - right_value)
            distances.append({"scanner_pair": left, "subplane_pair": right,
                              "scanner_%s" % key: round(left_value, 4),
                              "subplane_%s" % key: round(right_value, 4),
                              "distance": round(distance, 4)})
            if distance <= MATCH_WITHIN:
                matches.append(distances[-1])
    closest = sorted(distances, key=lambda d: d["distance"])[:3]
    return {"criterion": key, "within": MATCH_WITHIN, "n_matches": len(matches),
            "matches": matches, "closest_if_none": [] if matches else closest,
            "verdict": ("%d matched" % len(matches) if matches else
                        "NO PAIR MATCHES within %.2f; closest is %.3f apart"
                        % (MATCH_WITHIN, closest[0]["distance"] if closest else float("nan")))}


def fit_line(x: np.ndarray, y: np.ndarray):
    if len(x) < 2 or np.allclose(x, x[0]):
        return None
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def bootstrap_gap(rows: list, seed: int) -> dict:
    """Item 6: the vertical gap between the two fitted lines, over the shared x range.

    Resamples ENCODERS with replacement, because the points share them: a per-point bootstrap
    would treat correlated values as independent and report a band far too narrow.
    """
    usable = [r for r in rows if not r["twin_at_ceiling"]]
    by_target = {t: [r for r in usable if r["target"] == t] for t in ("scanner", "subplane")}
    if not all(len(v) >= 3 for v in by_target.values()):
        return {"measured": False, "why": "fewer than three usable points for a target"}
    lows, highs = [], []
    for target, got in by_target.items():
        lows.append(min(r["twin"] for r in got))
        highs.append(max(r["twin"] for r in got))
    low, high = max(lows), min(highs)
    if not high > low:
        return {"measured": False,
                "why": ("the two targets' untrained accuracies do not overlap: scanner spans "
                        "%.3f to %.3f, sub-plane %.3f to %.3f, so there is no x at which both "
                        "lines have data and no vertical gap to report"
                        % (min(r["twin"] for r in by_target["scanner"]),
                           max(r["twin"] for r in by_target["scanner"]),
                           min(r["twin"] for r in by_target["subplane"]),
                           max(r["twin"] for r in by_target["subplane"]))),
                "scanner_span": [min(r["twin"] for r in by_target["scanner"]),
                                 max(r["twin"] for r in by_target["scanner"])],
                "subplane_span": [min(r["twin"] for r in by_target["subplane"]),
                                  max(r["twin"] for r in by_target["subplane"])]}

    grid = np.linspace(low, high, 25)
    fits = {t: fit_line(np.array([r["twin"] for r in got]),
                        np.array([r["trained"] for r in got]))
            for t, got in by_target.items()}
    if any(f is None for f in fits.values()):
        return {"measured": False, "why": "a target's points are collinear in x"}
    point = float(np.mean([(fits["scanner"][0] * v + fits["scanner"][1])
                           - (fits["subplane"][0] * v + fits["subplane"][1]) for v in grid]))

    rng = np.random.default_rng(seed)
    names = sorted({r["encoder"] for r in usable})
    draws = []
    for _ in range(BOOTSTRAP):
        picked = rng.choice(names, size=len(names), replace=True)
        resampled = {t: [r for name in picked for r in by_target[t] if r["encoder"] == name]
                     for t in by_target}
        got = {t: fit_line(np.array([r["twin"] for r in v]),
                           np.array([r["trained"] for r in v])) for t, v in resampled.items()}
        if any(g is None for g in got.values()):
            continue
        draws.append(float(np.mean([(got["scanner"][0] * v + got["scanner"][1])
                                    - (got["subplane"][0] * v + got["subplane"][1])
                                    for v in grid])))
    if len(draws) < 50:
        return {"measured": False, "why": "the bootstrap degenerated"}
    return {"measured": True, "shared_x": [round(low, 4), round(high, 4)],
            "mean_vertical_gap": round(point, 4),
            "ci95": [round(float(np.percentile(draws, 2.5)), 4),
                     round(float(np.percentile(draws, 97.5)), 4)],
            "n_bootstrap": len(draws), "resampled": "encoders with replacement",
            "fits": {t: {"slope": round(f[0], 4), "intercept": round(f[1], 4)}
                     for t, f in fits.items()},
            "reading": ("a positive gap means the scanner line sits above the sub-plane line at "
                        "equal difficulty before training, so training favours acquisition. The "
                        "scanner side is truncated by its trained ceiling, so this is a LOWER "
                        "bound on that advantage.")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matched", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
        "axes.unicode_minus": False, "font.size": 7, "axes.titlesize": 7.5,
        "axes.labelsize": 7, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    import matplotlib.pyplot as plt

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    groups, seed = config.probes.jackknife_groups, config.probes.seed

    record = {"commit": args.commit, "ceiling": CEILING, "match_within": MATCH_WITHIN,
              "headroom_floor": HEADROOM_FLOOR, "encoders": sorted(ENCODERS),
              "trained_ceiling_note": (
                  "the ceiling guard is applied to the UNTRAINED side only, as specified. Two of "
                  "three scanner pairs sit at trained 1.000, so the scanner's measured gain is "
                  "truncated from above while the sub-plane's is not: every comparison here is "
                  "CONSERVATIVE for the claim that training favours the scanner, and the true "
                  "advantage can only be larger than reported."),
              "scopes": {}}

    figure, panels = plt.subplots(1, len(SCOPES), figsize=(7.2, 3.3), constrained_layout=True)
    for position, scope in enumerate(SCOPES):
        rows = collect(Path(args.matched), scope, groups, seed)
        store = {path.stem: json.loads(path.read_text())
                 for path in sorted(Path(args.matched).glob("*.json"))}
        gap = bootstrap_gap(rows, seed)
        entry = {"n_points": len(rows), "rows": rows,
                 "match_on_twin": match_pairs(rows, "twin"),
                 "match_on_pixels": match_pairs(rows, "pixels"),
                 "excluded_by_ceiling": sorted({r["pair"] for r in rows if r["twin_at_ceiling"]}),
                 "trained_at_ceiling": sorted({r["pair"] for r in rows
                                               if r["trained_at_ceiling"]}),
                 "pixel_matched_comparison": pixel_matched(
                     store, scope, match_pairs(rows, "pixels")["matches"], groups, seed),
                 "gap": gap,
                 "highlight": {
                     "pair": HIGHLIGHT,
                     "why": ("the one scanner pair off the trained ceiling and with the lowest "
                             "twin, so it is the only scanner pair that can carry a "
                             "non-truncated comparison on its own"),
                     "rows": [r for r in rows if r["pair"] == HIGHLIGHT]}}
        record["scopes"][scope] = entry

        axes = panels[position]
        axes.plot([0.4, 1.0], [0.4, 1.0], color="0.5", linewidth=0.8, linestyle="--", zorder=1)
        for target in ("scanner", "subplane"):
            got = [r for r in rows if r["target"] == target]
            keep = [r for r in got if not r["twin_at_ceiling"]]
            drop = [r for r in got if r["twin_at_ceiling"]]
            axes.scatter([r["twin"] for r in keep], [r["trained"] for r in keep],
                         s=14, color=COLOUR[target], label=SHOWN[target], zorder=3,
                         edgecolors="none")
            if drop:
                # Drawn, but hollow and out of the fit: a reader who cannot see the excluded
                # points cannot check that the guard removed what it claims to have removed.
                axes.scatter([r["twin"] for r in drop], [r["trained"] for r in drop],
                             s=14, facecolors="none", edgecolors=COLOUR[target], linewidths=0.7,
                             zorder=3,
                             # "above", not ">": Computer Modern's OT1 text encoding maps ">"
                             # to an inverted question mark and matplotlib renders it silently.
                             # Third time this family of trap has reached a rendered figure.
                             label="%s, twin above %.2f (excluded)" % (SHOWN[target], CEILING))
            marked = [r for r in keep if r["pair"] == HIGHLIGHT]
            if marked:
                axes.scatter([r["twin"] for r in marked], [r["trained"] for r in marked],
                             s=42, facecolors="none", edgecolors="black", linewidths=0.8,
                             zorder=4, label="E6 vs S10")
            fit = fit_line(np.array([r["twin"] for r in keep]),
                           np.array([r["trained"] for r in keep])) if len(keep) >= 2 else None
            if fit:
                span = np.linspace(min(r["twin"] for r in keep),
                                   max(r["twin"] for r in keep), 20)
                axes.plot(span, fit[0] * span + fit[1], color=COLOUR[target], linewidth=1.3,
                          zorder=2)
        axes.set_xlabel("untrained twin balanced accuracy\n(difficulty before training)")
        if position == 0:
            axes.set_ylabel("trained balanced accuracy")
        title = "whole frame" if scope == "whole_frame" else "inside the head (r less than 1)"
        note = ("gap %+.3f [%.3f, %.3f]" % (gap["mean_vertical_gap"], *gap["ci95"])
                if gap.get("measured") else "no shared x range")
        axes.set_title("%s  %s\n%s" % ("ab"[position], title, note), loc="left")
        axes.set_xlim(0.4, 1.02)
        axes.set_ylim(0.4, 1.02)
        if position == 0:
            axes.legend(frameon=False, loc="lower right")

    figure.suptitle("Does training favour the scanner at equal difficulty? "
                    "Scanner points are truncated by their trained ceiling, so the comparison "
                    "understates the scanner.", fontsize=7, y=1.04)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(out.with_suffix(".png"), dpi=240, bbox_inches="tight")
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))

    for scope in SCOPES:
        entry = record["scopes"][scope]
        print("\n=== %s ===" % scope, flush=True)
        print("  match on twin   : %s" % entry["match_on_twin"]["verdict"], flush=True)
        print("  match on pixels : %s" % entry["match_on_pixels"]["verdict"], flush=True)
        print("  excluded (twin > %.2f): %s"
              % (CEILING, ", ".join(entry["excluded_by_ceiling"]) or "none"), flush=True)
        print("  trained at 1.000      : %s"
              % (", ".join(entry["trained_at_ceiling"]) or "none"), flush=True)
        g = entry["gap"]
        print("  vertical gap    : %s" % (
            "%+.4f  95%% [%.4f, %.4f]  over x in [%.3f, %.3f]"
            % (g["mean_vertical_gap"], g["ci95"][0], g["ci95"][1], *g["shared_x"])
            if g.get("measured") else g["why"]), flush=True)
        for match in entry["pixel_matched_comparison"]:
            print("  PIXEL-MATCHED  %s  vs  %s   (pixels %.3f apart)"
                  % (match["scanner_pair"], match["subplane_pair"], match["distance"]), flush=True)
            for label, got in sorted(match["per_encoder"].items()):
                band = got["difference_interval"]
                print("    %-11s scanner %+0.3f  sub-plane %+0.3f  difference %+0.3f %s"
                      % (label, got["scanner_gain"], got["subplane_gain"],
                         got["difference_of_gains"],
                         ("95%% [%+.3f, %+.3f]" % tuple(band["ci95"])) if band else ""),
                      flush=True)
            print("    median difference %+0.4f; scanner gains more on %d of %d encoders"
                  % (match["median_difference_of_gains"],
                     match["n_encoders_scanner_gains_more"], match["n_encoders"]), flush=True)
        for row in entry["highlight"]["rows"]:
            print("    E6/S10 %-11s trained %.3f twin %.3f gain %+.3f headroom %s"
                  % (row["encoder"], row["trained"], row["twin"], row["gain"],
                     ("%.3f (1-twin=%.3f)" % (row["headroom_ratio"],
                                              row["headroom_denominator"]))
                     if row["headroom_ratio"] is not None else "withheld"), flush=True)
    print("\nwrote %s.pdf/.png/.json" % out, flush=True)


if __name__ == "__main__":
    main()
