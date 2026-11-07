#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Three things the MDS figure owes: a 16-only solve, a per-point stress decomposition, and a
separation test that does not live in the projection.

**1 THE JOINT SOLVE ACCOMMODATES THE RUNGS, and that is not a hypothetical.** The 24-point
configuration minimises error over all 276 pairs, so the sixteen encoders' positions are partly a
compromise with eight autoencoder rungs that are illustrative. The 40-model solve did exactly this
to AE2 and we withdrew a finding over it. So: solve the sixteen encoders alone, report that stress
with its own matched permuted null, and measure how far the encoder positions actually move between
the two configurations after Procrustes alignment. If they barely move, the joint solve costs
nothing and the figure stands; if they move, the 24-point layout is partly an artefact of including
the rungs.

**2 PER-POINT STRESS, because one number implies the encoder layout is uniformly 0.232-poor.** The
block decomposition already showed the panel-panel block carries 0.567 of the squared error on 0.304
of the squared dissimilarity while the rungs carry 0.055 on 0.071. Per point is finer: for each
model, the share of total squared error contributed by the pairs involving it. That locates the
misfit rather than averaging over it.

**3 THE SEPARATION CLAIM BELONGS IN THE DISSIMILARITY MATRIX, NOT THE PLANE.** Hull area and hull
disjointness are both statistics about a plane holding 0.41 of the structure -- they can only ever
be evidence about the drawing. The claim we actually want is "no autoencoder at any bottleneck is
as close to the foundation models as they are to each other", and that is directly testable:
compare each rung's distance to its NEAREST encoder against the distribution of
encoder-to-nearest-encoder distances, with population labels permuted for the null. Two forms are
reported -- the strict one (does the closest rung still sit beyond the most isolated encoder?) and
the mean difference, which has more power and less rhetoric.

Same discipline as the ladder's consecutive-rung dissimilarities: if a claim can be made in the
dissimilarity space, it should not be made in the projection.

**The hull definition, for the figure.** Population hull area as a fraction of the convex hull of
ALL 24 points; the null draws a random subset of the same size and recomputes that fraction, which
is label permutation for that population; the p-value is ONE-SIDED for "tighter than chance". The
hull stays as a drawing device with that definition stated, not as evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
RESTARTS = 64


def kruskal(d: np.ndarray, coordinates: np.ndarray) -> tuple:
    upper = np.triu_indices(len(d), 1)
    target = d[upper]
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    scale = float((target * embedded).sum() / (embedded ** 2).sum())
    error = (target - scale * embedded) ** 2
    return (float(np.sqrt(error.sum() / (target ** 2).sum())), error, target, upper)


def align(moving: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    a = moving - moving.mean(0, keepdims=True)
    b = fixed - fixed.mean(0, keepdims=True)
    u, _, vt = np.linalg.svd(a.T @ b)
    return a @ (u @ vt) + fixed.mean(0, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sklearn.manifold import MDS

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    meta = source["meta"]
    keep = [i for i, l in enumerate(source["labels"])
            if meta[l]["population"] in ("panel", "autoencoder")]
    labels = [source["labels"][i] for i in keep]
    matrix = np.asarray(source["maps"]["procrustes"]["dissimilarity"], float)[np.ix_(keep, keep)]
    np.fill_diagonal(matrix, 0.0)
    matrix = (matrix + matrix.T) / 2.0
    is_rung = np.array([meta[l]["population"] == "autoencoder" for l in labels])
    panel_rows = np.flatnonzero(~is_rung)
    rung_rows = np.flatnonzero(is_rung)

    def embed(d: np.ndarray, seed: int, restarts: int = RESTARTS) -> np.ndarray:
        return MDS(n_components=2, dissimilarity="precomputed", random_state=seed,
                   n_init=restarts, max_iter=1200, metric=True,
                   normalized_stress=False).fit_transform(d)

    record = {"design": __doc__, "n_models": len(labels), "labels": labels}

    # ================ 1: joint solve against 16-only ================
    joint = embed(matrix, args.seed)
    joint_stress, joint_error, joint_target, joint_upper = kruskal(matrix, joint)

    panel_matrix = matrix[np.ix_(panel_rows, panel_rows)]
    solo = embed(panel_matrix, args.seed)
    solo_stress, _, _, _ = kruskal(panel_matrix, solo)

    rng = np.random.default_rng(args.seed + 5)
    pairs = np.triu_indices(len(panel_rows), 1)
    values = panel_matrix[pairs]
    null = []
    for draw in range(args.draws):
        sample = np.zeros_like(panel_matrix)
        sample[pairs] = rng.permutation(values)
        sample = sample + sample.T
        null.append(kruskal(sample, embed(sample, args.seed + draw))[0])
    null = np.array(null)

    # How far do the encoders move? Aligned, and expressed against the spread of the layout.
    moved = align(joint[panel_rows], solo)
    displacement = np.linalg.norm(moved - solo, axis=1)
    extent = float(np.linalg.norm(solo - solo.mean(0), axis=1).mean())
    record["solo_solve"] = {
        "n": len(panel_rows), "stress_1": solo_stress,
        "joint_stress_1": joint_stress,
        "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
        "z": float((solo_stress - null.mean()) / null.std(ddof=1)),
        "p_value": float((int(np.sum(null <= solo_stress)) + 1) / (args.draws + 1)),
        "displacement_mean": float(displacement.mean()),
        "displacement_max": float(displacement.max()),
        "displacement_relative_to_extent": float(displacement.mean() / extent),
        "per_encoder_displacement": {labels[panel_rows[i]]: float(displacement[i])
                                     for i in range(len(panel_rows))}}
    block = record["solo_solve"]
    print("16-only stress %.4f (joint %.4f); null %.4f +/- %.4f, z %+.2f"
          % (solo_stress, joint_stress, block["null_mean"], block["null_sd"], block["z"]))
    print("encoder displacement after alignment: mean %.4f, max %.4f, %.1f%% of layout extent"
          % (block["displacement_mean"], block["displacement_max"],
             100 * block["displacement_relative_to_extent"]), flush=True)
    worst = sorted(block["per_encoder_displacement"],
                   key=block["per_encoder_displacement"].get, reverse=True)[:4]
    print("  largest movers: %s"
          % {n: round(block["per_encoder_displacement"][n], 4) for n in worst})

    # ================ 2: per-point stress ================
    contribution = np.zeros(len(labels))
    for index in range(len(labels)):
        touching = (joint_upper[0] == index) | (joint_upper[1] == index)
        contribution[index] = joint_error[touching].sum()
    # Each pair touches two points, so the shares sum to 2; normalised to sum to 1.
    share = contribution / contribution.sum()
    record["per_point_stress"] = {
        "note": "share of the 24-point solve's squared error contributed by pairs touching each "
                "model; each pair touches two models so shares are normalised to sum to one",
        "share": {labels[i]: float(share[i]) for i in range(len(labels))},
        "panel_total": float(share[panel_rows].sum()),
        "rung_total": float(share[rung_rows].sum()),
        "even_share_per_model": 1.0 / len(labels)}
    ranked = sorted(range(len(labels)), key=lambda i: -share[i])
    print("\nper-point error share (even would be %.4f):" % (1.0 / len(labels)))
    for i in ranked[:6]:
        print("  %-12s %.4f  (%.1fx even)" % (labels[i], share[i], share[i] * len(labels)))
    print("  ... panel total %.3f over %d models, rungs %.3f over %d"
          % (share[panel_rows].sum(), len(panel_rows), share[rung_rows].sum(), len(rung_rows)))

    # ================ 3: separation IN THE DISSIMILARITY MATRIX ================
    def nearest_encoder_distances(labels_are_rung: np.ndarray) -> tuple:
        encoders = np.flatnonzero(~labels_are_rung)
        rungs = np.flatnonzero(labels_are_rung)
        to_encoder = np.array([matrix[r, encoders].min() for r in rungs])
        within = np.array([np.min([matrix[e, o] for o in encoders if o != e])
                           for e in encoders])
        return to_encoder, within

    observed_rung, observed_encoder = nearest_encoder_distances(is_rung)
    strict = float(observed_rung.min() - observed_encoder.max())
    mean_gap = float(observed_rung.mean() - observed_encoder.mean())

    rng = np.random.default_rng(args.seed + 9)
    strict_null, mean_null = [], []
    for _ in range(args.permutations):
        shuffled = np.zeros(len(labels), dtype=bool)
        shuffled[rng.choice(len(labels), len(rung_rows), replace=False)] = True
        a, b = nearest_encoder_distances(shuffled)
        strict_null.append(float(a.min() - b.max()))
        mean_null.append(float(a.mean() - b.mean()))
    strict_null = np.array(strict_null)
    mean_null = np.array(mean_null)

    record["separation_in_dissimilarity"] = {
        "claim": "no autoencoder at any bottleneck is as close to the foundation models as they "
                 "are to each other",
        "rung_to_nearest_encoder": {labels[rung_rows[i]]: float(observed_rung[i])
                                    for i in range(len(rung_rows))},
        "encoder_to_nearest_encoder": {labels[panel_rows[i]]: float(observed_encoder[i])
                                       for i in range(len(panel_rows))},
        "closest_rung": float(observed_rung.min()),
        "most_isolated_encoder": float(observed_encoder.max()),
        "strict_margin": strict,
        "strict_holds": bool(strict > 0),
        "strict_p": float((int(np.sum(strict_null >= strict)) + 1) / (args.permutations + 1)),
        "mean_gap": mean_gap,
        "mean_gap_p": float((int(np.sum(mean_null >= mean_gap)) + 1) / (args.permutations + 1)),
        "n_permutations": args.permutations}
    sep = record["separation_in_dissimilarity"]
    print("\nseparation in the DISSIMILARITY MATRIX, %d label permutations:" % args.permutations)
    print("  closest rung to any encoder   %.4f" % sep["closest_rung"])
    print("  most isolated encoder          %.4f" % sep["most_isolated_encoder"])
    print("  strict margin %+.4f (%s), p = %.4f"
          % (strict, "claim HOLDS" if strict > 0 else "claim FAILS", sep["strict_p"]))
    print("  mean gap      %+.4f, p = %.4f" % (mean_gap, sep["mean_gap_p"]))

    record["hull_definition"] = (
        "population hull area as a fraction of the convex hull of ALL 24 points; the null draws a "
        "random subset of the same size and recomputes that fraction, which is label permutation "
        "for that population; the p-value is ONE-SIDED for tighter-than-chance. CONFIRMED as "
        "assumed. The hull is a drawing device and its definition goes on the figure; the "
        "separation evidence is the dissimilarity-space test above.")
    record["verdict"] = (
        "the sixteen encoders alone fit at stress %.4f against the joint solve's %.4f, and their "
        "positions move %.1f%% of the layout extent when the rungs are removed. %s Separation is "
        "reported in the dissimilarity matrix: %s (strict p = %.4f, mean-gap p = %.4f), which does "
        "not depend on a plane holding 0.41 of the structure."
        % (solo_stress, joint_stress, 100 * block["displacement_relative_to_extent"],
           "The joint solve costs the encoder layout little."
           if block["displacement_relative_to_extent"] < 0.1 else
           "That is a material rearrangement and the joint layout must be described as a "
           "compromise.",
           "the claim holds" if strict > 0 else "the strict claim FAILS",
           sep["strict_p"], sep["mean_gap_p"]))
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("MDS_HONEST_DONE")


if __name__ == "__main__":
    main()
