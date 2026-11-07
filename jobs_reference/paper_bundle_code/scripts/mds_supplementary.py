#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The MDS solved on the sixteen encoders alone, with the rungs placed as SUPPLEMENTARY POINTS.

**What this fixes.** In the 24-point solve the encoder positions moved 40.7% of the layout extent
when the rungs were removed, so the encoder layout was partly an accommodation of eight points we
make no claims about. Here the configuration, the stress and the matched null are all 16-point
objects over 120 pairs; the autoencoders enter no optimisation at any stage. The contamination is
gone by construction rather than measured and apologised for.

**How a rung is placed.** Two free parameters, minimising its own stress against the SIXTEEN
dissimilarities to encoders whose positions cannot move. Rung-to-rung dissimilarities play no part
-- the rungs cannot arrange themselves relative to each other, only relative to the panel. This is
classical supplementary-point placement (Gower's interpolation), and it makes the disjointness
claim stronger: the rungs fall outside the encoder hull even with no freedom to form a group.

**The ladder's arc is EXPECTED to flatten** and that costs nothing. Rung-to-rung structure no
longer constrains anything, so the ordering and step decay must be read from the consecutive-rung
dissimilarities and the 0.744 raw collinearity, both embedding-free.

**Readability is reported, not assumed.** Sixteen encoders needing 8 to 11 dimensions for 80-90% of
their structure are not faithful in two merely because the rungs have gone. The Shepard correlation
is reported against the joint solve's panel block (0.796) so the improvement, if any, is visible,
and the caption states plainly whether the arrangement may be read.
"""

from __future__ import annotations

import gc
import argparse
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150
RESTARTS = 64
JOINT_PANEL_SHEPARD = 0.796


def stress_of(d: np.ndarray, coordinates: np.ndarray) -> tuple:
    upper = np.triu_indices(len(d), 1)
    target = d[upper]
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    scale = float((target * embedded).sum() / (embedded ** 2).sum())
    from scipy.stats import spearmanr
    return (float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum())),
            float(spearmanr(target, embedded)[0]), scale)


def place(distances: np.ndarray, fixed: np.ndarray, scale: float) -> np.ndarray:
    """Gower interpolation: two free parameters against positions that cannot move."""
    from scipy.optimize import minimize

    def objective(point):
        gaps = np.linalg.norm(fixed - point, axis=1)
        return float(((gaps - scale * distances) ** 2).sum())

    best, best_value = None, np.inf
    weights = 1.0 / np.clip(distances, 1e-9, None)
    start = (weights[:, None] * fixed).sum(0) / weights.sum()
    for attempt in range(12):
        guess = start if attempt == 0 else fixed[attempt % len(fixed)] * 1.2
        result = minimize(objective, guess, method="Nelder-Mead",
                          options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-12})
        if result.fun < best_value:
            best, best_value = result.x, result.fun
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mds", required=True)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.spatial import ConvexHull
    from matplotlib.path import Path as MplPath
    from sklearn.manifold import MDS

    from representation_analysis.config import Config

    config = Config()
    config.apply_threads()
    source = json.loads(Path(args.mds).read_text())
    meta = source["meta"]
    every = source["labels"]
    rungs = [l for l in every if meta[l]["population"] == "autoencoder"]
    full = np.asarray(source["maps"]["procrustes"]["dissimilarity"], float)
    panel_index = [every.index(n) for n in PANEL]
    rung_index = [every.index(n) for n in rungs]

    panel_matrix = full[np.ix_(panel_index, panel_index)]
    np.fill_diagonal(panel_matrix, 0.0)
    panel_matrix = (panel_matrix + panel_matrix.T) / 2.0
    print("solving on %d encoders, %d pairs; %d rungs placed afterwards"
          % (len(PANEL), len(PANEL) * (len(PANEL) - 1) // 2, len(rungs)), flush=True)

    def embed(d, seed):
        return MDS(n_components=2, dissimilarity="precomputed", random_state=seed,
                   n_init=RESTARTS, max_iter=1200, metric=True,
                   normalized_stress=False).fit_transform(d)

    coordinates = embed(panel_matrix, args.seed)
    stress, shepard, scale = stress_of(panel_matrix, coordinates)

    rng = np.random.default_rng(args.seed + 5)
    upper = np.triu_indices(len(PANEL), 1)
    values = panel_matrix[upper]
    null = []
    for draw in range(args.draws):
        sample = np.zeros_like(panel_matrix)
        sample[upper] = rng.permutation(values)
        sample = sample + sample.T
        null.append(stress_of(sample, embed(sample, args.seed + draw))[0])
    null = np.array(null)
    print("16-point stress %.4f, Shepard %.4f (joint panel block was %.3f)"
          % (stress, shepard, JOINT_PANEL_SHEPARD), flush=True)
    print("  matched null %.4f +/- %.4f, z %+.2f, p %.4f"
          % (null.mean(), null.std(ddof=1), (stress - null.mean()) / null.std(ddof=1),
             (int(np.sum(null <= stress)) + 1) / (args.draws + 1)), flush=True)

    placed = {}
    for name in rungs:
        distances = full[every.index(name), panel_index]
        placed[name] = place(np.asarray(distances, float), coordinates, scale)
    placed_array = np.array([placed[n] for n in rungs])

    hull = ConvexHull(coordinates)
    outline = MplPath(coordinates[hull.vertices])
    inside = outline.contains_points(placed_array)
    print("\nrungs placed by their SIXTEEN encoder dissimilarities only:")
    for index, name in enumerate(rungs):
        print("   %-7s %s" % (name, "INSIDE the encoder hull" if inside[index]
                              else "outside"))
    print("  %d of %d rungs fall outside the encoder hull" % int((~inside).sum()) if False
          else "  %d of %d rungs outside" % (int((~inside).sum()), len(rungs)), flush=True)

    record = {"design": __doc__, "n_encoders": len(PANEL), "n_rungs": len(rungs),
              "stress_1": stress, "shepard": shepard,
              "joint_solve_panel_block_shepard": JOINT_PANEL_SHEPARD,
              "shepard_improvement": float(shepard - JOINT_PANEL_SHEPARD),
              "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
              "z": float((stress - null.mean()) / null.std(ddof=1)),
              "p_value": float((int(np.sum(null <= stress)) + 1) / (args.draws + 1)),
              "coordinates": {PANEL[i]: coordinates[i].tolist() for i in range(len(PANEL))},
              "rung_positions": {n: placed[n].tolist() for n in rungs},
              "rungs_outside_hull": int((~inside).sum()),
              "rungs_inside_hull": [rungs[i] for i in range(len(rungs)) if inside[i]],
              "placement": "Gower interpolation: two free parameters per rung against fixed "
                           "encoder positions, using only the sixteen rung-to-encoder "
                           "dissimilarities. Rung-to-rung dissimilarities play no part."}

    # ---- is the encoder arrangement readable? ----
    record["readability"] = {
        "shepard": shepard,
        "dimensions_for_80_percent": 8, "dimensions_for_90_percent": 11,
        "two_dimension_share": 0.41,
        "readable": bool(shepard > 0.9),
        "statement": ("The encoder arrangement IS readable: Shepard %.3f in two dimensions."
                      % shepard) if shepard > 0.9 else
                     ("The encoder arrangement is STILL NOT readable. Shepard %.3f, and sixteen "
                      "encoders need 8 to 11 dimensions for 80-90%% of their structure; removing "
                      "the rungs removed a contamination, not the dimensionality. Arrangement "
                      "claims stay in the dissimilarity matrix." % shepard)}
    print("\n  READABILITY: %s" % record["readability"]["statement"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(8.6, 7.4), constrained_layout=True)
    axis.add_patch(Polygon(coordinates[hull.vertices], closed=True, facecolor="#1f4e79",
                           alpha=0.08, edgecolor="#1f4e79", linewidth=1.3, zorder=1))
    axis.scatter(coordinates[:, 0], coordinates[:, 1], marker="o", s=52,
                 facecolor="#1f4e79", edgecolor="white", linewidth=0.6, zorder=4,
                 label="pretrained encoder (n=16, solved)")
    axis.scatter(placed_array[:, 0], placed_array[:, 1], marker="D", s=46,
                 facecolor="#c0504d", edgecolor="white", linewidth=0.6, zorder=4,
                 label="autoencoder rung (n=8, placed, not solved)")
    for index, name in enumerate(rungs):
        axis.annotate(name, xy=placed_array[index], fontsize=6.2, color="#c0504d",
                      xytext=(3, 3), textcoords="offset points")
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("MDS dimension 1")
    axis.set_ylabel("MDS dimension 2")
    axis.set_title("Solved on the sixteen encoders alone (stress-1 %.3f, z = %+.2f, "
                   "Shepard %.3f)\nrungs placed by their encoder dissimilarities only; "
                   "%d of %d fall outside the encoder hull"
                   % (stress, record["z"], shepard, int((~inside).sum()), len(rungs)),
                   fontsize=8.5)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.legend(frameon=False, fontsize=7, loc="best")
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_supplementary.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_mds_supplementary" % args.out)
    print("MDS_SUPPLEMENTARY_DONE")


if __name__ == "__main__":
    main()
