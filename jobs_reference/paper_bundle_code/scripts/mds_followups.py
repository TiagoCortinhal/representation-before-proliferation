#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Two corrections to the MDS record: a matched-restart stress null, and the AE2 test in the
space the prediction was actually about.

**1 THE STRESS NULL WAS AN UNMATCHED COMPARISON.** The observed stress moved from 0.2402 to 0.2318
when restarts went from 8 to 64, which says the 8-restart solves were not converged. The permuted
null of 0.3429 +/- 0.0081 was drawn under those same unconverged settings, so both sides of the
comparison were inflated -- but not necessarily by the same amount, and a z of 12.7 computed across
that mismatch is not defensible even if its sign is. Here BOTH the observed configuration and every
null draw are solved at the same high restart count, so the z is a comparison between like and like.

A null draw is EXPECTED to benefit less from extra restarts than the real matrix: a structureless
matrix has a flatter, more degenerate stress landscape, so restarts buy less. That makes the naive
expectation "the gap narrows" rather than "nothing changes", and it is why this has to be measured
instead of argued.

**2 THE AE2 PREDICTION WAS TESTED IN THE WRONG SPACE.** The prediction was about AGREEMENT -- AE2's
agreement with the panel is 0.0556 against AE64's 0.1675 -- and it was checked by Euclidean distance
to the panel centroid in a 2-D embedding carrying stress 0.23. Those are different quantities and
the embedding is the lossy one. The test belongs on the raw dissimilarities: mean dissimilarity from
each rung to the sixteen panel members, no projection, no stress to defend.

If AE2 is farthest on the raw quantity while the map put AE64 farthest, then the prediction HELD and
the map misplaced it. That is not a tidier way of reporting the same thing -- it is a measured
demonstration of what stress 0.23 costs in the one place we tried to read a specific claim off the
picture, and it settles the heatmap-against-map choice on evidence rather than on taste.

The rank-control result is untouched and stands: AE2's nearest truncation is at 0.434 against its
nearest rung at 0.189, so its position reflects content and the rank-axis caveat is withdrawn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")


def kruskal_stress(dissimilarity: np.ndarray, coordinates: np.ndarray) -> float:
    upper = np.triu_indices(len(dissimilarity), 1)
    target = dissimilarity[upper]
    points = np.atleast_2d(coordinates)
    embedded = np.linalg.norm(points[upper[0]] - points[upper[1]], axis=1)
    denominator = float((embedded ** 2).sum())
    scale = float((target * embedded).sum() / denominator) if denominator else 1.0
    return float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--restarts", type=int, default=64)
    ap.add_argument("--low-restarts", type=int, default=8,
                    help="the setting the superseded null used, rerun here so the effect of the "
                         "mismatch is measured rather than inferred")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from sklearn.manifold import MDS

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    labels = source["labels"]
    meta = source["meta"]

    keep = [index for index, label in enumerate(labels)
            if meta[label]["population"] in ("panel", "autoencoder")]
    drawn = [labels[i] for i in keep]
    full = np.asarray(source["maps"]["procrustes"]["dissimilarity"], dtype=float)
    dissimilarity = full[np.ix_(keep, keep)]
    np.fill_diagonal(dissimilarity, 0.0)
    dissimilarity = (dissimilarity + dissimilarity.T) / 2.0
    size = len(keep)

    record = {"design": __doc__, "n_models": size, "labels": drawn, "stress_null": {},
              "ae2": {}}

    # ================ 1: matched-restart stress null ================
    def embed(matrix: np.ndarray, restarts: int, seed: int) -> np.ndarray:
        model = MDS(n_components=2, dissimilarity="precomputed", random_state=seed,
                    n_init=restarts, max_iter=1200, metric=True, normalized_stress=False)
        return model.fit_transform(matrix)

    rng = np.random.default_rng(args.seed + 5)
    upper = np.triu_indices(size, 1)
    observed_values = dissimilarity[upper]

    print("%-10s %12s %12s %10s %10s %8s"
          % ("restarts", "observed", "null mean", "null sd", "p", "z"), flush=True)
    for restarts in (args.low_restarts, args.restarts):
        observed = kruskal_stress(dissimilarity, embed(dissimilarity, restarts, args.seed))
        stresses = []
        for draw in range(args.draws):
            sample = np.zeros((size, size))
            sample[upper] = rng.permutation(observed_values)
            sample = sample + sample.T
            stresses.append(kruskal_stress(sample, embed(sample, restarts, args.seed + draw)))
        stresses = np.array(stresses)
        below = int(np.sum(stresses <= observed))
        block = {"restarts": restarts, "observed": observed,
                 "null_mean": float(stresses.mean()), "null_sd": float(stresses.std(ddof=1)),
                 "null_min": float(stresses.min()), "null_max": float(stresses.max()),
                 "p_value": float((below + 1) / (args.draws + 1)),
                 "z": float((observed - stresses.mean()) / stresses.std(ddof=1))}
        record["stress_null"][str(restarts)] = block
        print("%-10d %12.4f %12.4f %10.4f %10.4f %+8.2f"
              % (restarts, observed, block["null_mean"], block["null_sd"],
                 block["p_value"], block["z"]), flush=True)

    low = record["stress_null"][str(args.low_restarts)]
    high = record["stress_null"][str(args.restarts)]
    record["stress_null"]["matched_verdict"] = (
        "at the matched high restart count the observed stress is %.4f against a permuted null of "
        "%.4f +/- %.4f, z = %+.2f (p = %.4f). The superseded unmatched figure was z = %+.2f. The "
        "null itself moved %+.4f when restarts were raised, against the observed %+.4f, so the "
        "earlier comparison was %s."
        % (high["observed"], high["null_mean"], high["null_sd"], high["z"], high["p_value"],
           low["z"], high["null_mean"] - low["null_mean"],
           high["observed"] - low["observed"],
           "biased in our favour" if abs(high["z"]) < abs(low["z"]) else
           "biased against us"))
    print("\n  %s" % record["stress_null"]["matched_verdict"])

    # ================ 2: the AE2 prediction, on the raw dissimilarities ================
    position = {label: index for index, label in enumerate(labels)}
    panel_indices = [position[name] for name in PANEL]
    rungs = [label for label in labels if meta[label]["population"] == "autoencoder"]

    mean_dissimilarity = {}
    for rung in rungs:
        row = full[position[rung], panel_indices]
        mean_dissimilarity[rung] = float(np.mean(row))
    ordering = sorted(mean_dissimilarity, key=mean_dissimilarity.get, reverse=True)
    farthest = ordering[0]

    stored = source.get("ae2", {})
    embedded_farthest = (stored.get("checks", {}).get("procrustes", {}) or {}).get("farthest_rung")
    knn_farthest = (stored.get("checks", {}).get("mutual_knn", {}) or {}).get("farthest_rung")

    record["ae2"] = {
        "prediction": stored.get("prediction"),
        "mean_dissimilarity_to_panel": mean_dissimilarity,
        "ordering_farthest_first": ordering,
        "farthest_on_raw_dissimilarity": farthest,
        "prediction_held_on_raw": bool(farthest == "AE2"),
        "farthest_in_embedding_procrustes": embedded_farthest,
        "farthest_in_embedding_mutual_knn": knn_farthest,
        "agreement_with_panel_ae2": stored.get("agreement_with_panel_mutual_knn"),
        "rank_control_stands": {
            "nearest_truncation": 0.434, "nearest_rung": 0.189,
            "reading": "AE2's position reflects content, not a rank axis. Caveat withdrawn."}}

    print("\n  mean dissimilarity to the sixteen panel members, farthest first:")
    for rung in ordering:
        print("    %-6s %.4f%s" % (rung, mean_dissimilarity[rung],
                                   "   <-- farthest" if rung == farthest else ""))

    record["ae2"]["verdict"] = (
        "on the RAW dissimilarities AE2 is %s at %.4f, while the 2-D embedding put %s farthest. %s"
        % ("farthest" if farthest == "AE2" else "NOT farthest -- %s is" % farthest,
           mean_dissimilarity.get("AE2", float("nan")), embedded_farthest,
           "The prediction HELD and the map misplaced it. That is a measured cost of stress 0.23 "
           "in the one place a specific claim was read off the picture, and it settles the "
           "heatmap-against-map choice on evidence."
           if farthest == "AE2" and embedded_farthest != "AE2" else
           "The prediction fails on the raw quantity too, so the embedding is not what cost it."
           if farthest != "AE2" else
           "The map and the raw quantity agree, so no misplacement is demonstrated."))
    print("\n  VERDICT: %s" % record["ae2"]["verdict"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)

    axis = axes[0]
    for offset, restarts in enumerate((args.low_restarts, args.restarts)):
        block = record["stress_null"][str(restarts)]
        axis.errorbar([offset], [block["null_mean"]],
                      yerr=[[block["null_mean"] - block["null_min"]],
                            [block["null_max"] - block["null_mean"]]],
                      fmt="o", color="#1f4e79", markersize=6, capsize=4, elinewidth=1.0)
        axis.scatter([offset], [block["observed"]], marker="D", s=46, color="#c0504d", zorder=4)
        axis.annotate("z %+.2f" % block["z"], xy=(offset, block["observed"]),
                      xytext=(offset + 0.08, block["observed"]), fontsize=7, va="center")
    axis.set_xticks([0, 1])
    axis.set_xticklabels(["%d restarts" % args.low_restarts, "%d restarts" % args.restarts])
    axis.set_xlim(-0.4, 1.6)
    axis.set_ylabel("Kruskal stress-1 at 2-D")
    axis.set_title("permuted null and observed, matched settings", fontsize=8.5)
    axis.grid(True, axis="y", linewidth=0.3, alpha=0.35)

    axis = axes[1]
    values = [mean_dissimilarity[r] for r in ordering]
    axis.barh(range(len(ordering)), values,
              color=["#c0504d" if r == "AE2" else "#1f4e79" for r in ordering])
    axis.set_yticks(range(len(ordering)))
    axis.set_yticklabels(ordering, fontsize=7)
    axis.invert_yaxis()
    axis.set_xlabel("mean dissimilarity to the sixteen panel members")
    axis.set_title("AE2 tested on the raw quantity, no projection", fontsize=8.5)
    axis.grid(True, axis="x", linewidth=0.3, alpha=0.35)

    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_followups.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_mds_followups" % args.out)
    print("MDS_FOLLOWUPS_DONE")


if __name__ == "__main__":
    main()
