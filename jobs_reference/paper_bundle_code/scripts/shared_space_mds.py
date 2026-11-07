#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Procrustes MDS INSIDE the shared subspace and in its residual. The paper's claim as a picture.

The claim is a shared subspace where agreement concentrates and a residual that carries nothing.
That is two maps: project every representation onto the 37 shared directions and ask how the models
relate THERE, then do the same in the complement. If the claim holds, the inside map is a tight
cloud and the residual map is unstructured.

**THE CIRCULARITY, and the construction that removes it.** The shared basis is built FROM the panel.
Measuring agreement between two panel encoders inside a basis they both helped define guarantees
they agree there -- the directions were chosen to maximise exactly that. So for every PAIR of panel
encoders the basis is rebuilt from the other FOURTEEN: **leave-two-out**, one basis per pair. The
full-sixteen basis is computed alongside as a CONTROL, and the gap between the two is the size of
the circularity rather than an argument about it.

Autoencoder rungs and untrained twins never contribute to the basis, so a pair involving one needs
only the contributing panel members removed.

**DIMENSION MATCHING, or the comparison is about width.** Inside is 37 directions. The residual is
the complement reduced to its top 37 principal directions, so both arms are 37 wide and Procrustes
-- which is width-sensitive -- compares content rather than size. The full-width residual is
reported as a secondary number.

**No per-pair basis for the residual control either:** the residual is taken against the same
leave-two-out basis, so inside and residual partition the same space for the same pair.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
SHARED_RANK = 37
OBJECTIVE_COLOUR = {
    "self-distillation": "#1f4e79", "language-image": "#2e7d32",
    "supervised-classification": "#c0504d", "masked-image": "#7b4fa0",
    "segmentation": "#e08214", "denoising": "#555555", "pixel-reconstruction": "#1f4e79"}
MARKER = {"panel": "o", "autoencoder": "D", "twin": "v"}


def procrustes(left: np.ndarray, right: np.ndarray) -> float:
    a = left - left.mean(0, keepdims=True)
    b = right - right.mean(0, keepdims=True)
    width = max(a.shape[1], b.shape[1])
    if a.shape[1] < width:
        a = np.hstack([a, np.zeros((len(a), width - a.shape[1]))])
    if b.shape[1] < width:
        b = np.hstack([b, np.zeros((len(b), width - b.shape[1]))])
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 0:
        return float("nan")
    return float(np.linalg.svd(a.T @ b, compute_uv=False).sum() / denominator)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pooled", required=True, help="pooled40.npz from rsa_mds.py")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.matched_floor import MatchedFloor

    config = Config()
    config.apply_threads()
    with np.load(args.pooled, allow_pickle=True) as store:
        models = {key[6:]: np.asarray(store[key], dtype=np.float64)
                  for key in store.files if key.startswith("model/")}
        meta = json.loads(str(store["meta"]))
        rows = np.asarray(store["analysis_rows"])
    labels = [label for label in models if meta[label]["population"] != "truncated"]
    print("%d representations on %d rows" % (len(labels), len(rows)), flush=True)

    floor = MatchedFloor(config)
    contributors = [name for name in ENCODERS if name in models]
    if len(contributors) != len(ENCODERS):
        raise SystemExit("REFUSING: %d of %d panel encoders present; the shared basis would be "
                         "built from a short panel" % (len(contributors), len(ENCODERS)))

    centred = {label: models[label] - models[label].mean(0, keepdims=True) for label in labels}

    def basis_excluding(excluded: set) -> np.ndarray:
        members = [name for name in contributors if name not in excluded]
        block = np.concatenate([centred[name] for name in members], axis=1)
        left, _, _ = np.linalg.svd(block - block.mean(0, keepdims=True), full_matrices=False)
        del block
        return np.ascontiguousarray(left[:, :SHARED_RANK])

    full_basis = basis_excluding(set())

    def top_components(matrix: np.ndarray, rank: int) -> np.ndarray:
        left, singular, _ = np.linalg.svd(matrix - matrix.mean(0, keepdims=True),
                                          full_matrices=False)
        keep = min(rank, singular.size)
        return left[:, :keep] * singular[:keep]

    def split(matrix: np.ndarray, basis: np.ndarray) -> tuple:
        """Projection onto the shared subspace and its complement, BOTH in the n-row space.

        `basis` holds 37 orthonormal directions in SAMPLE space, so `basis.T @ matrix` is a
        37-by-width loading table, not a per-row representation -- using it as one is what raised
        `matmul: size 2 is different from 150` when a width-2 rung met a width-150 encoder. The
        projection `basis @ (basis.T @ matrix)` stays n-by-width and is the object Procrustes
        should compare. Both arms are then reduced to their top 37 principal directions so the
        comparison is content rather than width.
        """
        projected = basis @ (basis.T @ matrix)
        residual = matrix - projected
        return (top_components(projected, SHARED_RANK),
                top_components(residual, SHARED_RANK),
                residual)

    pairs = list(itertools.combinations(labels, 2))
    cross = [p for p in pairs
             if not (p[0] in floor.table and p[1] in floor.table
                     and floor.table[p[0]] == floor.table[p[1]])]
    print("  %d pairs, %d cross-architecture" % (len(pairs), len(cross)), flush=True)

    results = {"inside": {}, "residual": {}, "residual_full": {},
               "inside_full_basis": {}, "residual_full_basis": {}}
    for position, (first, second) in enumerate(pairs):
        excluded = {name for name in (first, second) if name in contributors}
        basis = basis_excluding(excluded) if excluded else full_basis
        a_inside, a_residual, a_full = split(centred[first], basis)
        b_inside, b_residual, b_full = split(centred[second], basis)
        results["inside"][(first, second)] = procrustes(a_inside, b_inside)
        results["residual"][(first, second)] = procrustes(a_residual, b_residual)
        results["residual_full"][(first, second)] = procrustes(a_full, b_full)
        # CONTROL: the same two models inside the basis they helped define.
        ca_inside, ca_residual, _ = split(centred[first], full_basis)
        cb_inside, cb_residual, _ = split(centred[second], full_basis)
        results["inside_full_basis"][(first, second)] = procrustes(ca_inside, cb_inside)
        results["residual_full_basis"][(first, second)] = procrustes(ca_residual, cb_residual)
        del basis, a_inside, a_residual, a_full, b_inside, b_residual, b_full
        gc.collect()
        if (position + 1) % 100 == 0:
            print("    %d/%d pairs" % (position + 1, len(pairs)), flush=True)

    record = {"design": __doc__, "n_models": len(labels), "labels": labels, "meta": meta,
              "shared_rank": SHARED_RANK, "n_pairs": len(pairs), "n_cross": len(cross),
              "n_rows": int(len(rows)), "arms": {}}
    rng = np.random.default_rng(args.seed)
    for arm, store in results.items():
        values = np.array([store[p] for p in cross])
        picks = rng.integers(0, values.size, size=(args.draws, values.size))
        low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
        record["arms"][arm] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                               "ci95": [float(low), float(high)],
                               "range": [float(values.min()), float(values.max())]}
        print("  %-20s mean %.6f  sd %.6f  [%.4f, %.4f]"
              % (arm, values.mean(), values.std(ddof=1), values.min(), values.max()), flush=True)

    inside = np.array([results["inside"][p] for p in cross])
    residual = np.array([results["residual"][p] for p in cross])
    difference = inside - residual
    picks = rng.integers(0, difference.size, size=(args.draws, difference.size))
    low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
    record["inside_minus_residual"] = {
        "mean": float(difference.mean()), "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "pairs_inside_higher": int((difference > 0).sum()), "n_pairs": int(difference.size)}
    print("\n  inside minus residual: %+.6f [%+.6f, %+.6f], inside higher in %d of %d pairs"
          % (difference.mean(), low, high, int((difference > 0).sum()), difference.size))

    record["circularity"] = {
        "inside_leave_two_out": record["arms"]["inside"]["mean"],
        "inside_full_basis": record["arms"]["inside_full_basis"]["mean"],
        "inflation": (record["arms"]["inside_full_basis"]["mean"]
                      - record["arms"]["inside"]["mean"]),
        "reading": "the full-basis value is what a panel encoder scores inside a subspace it "
                   "helped define; the difference is the size of the circularity, measured rather "
                   "than argued"}
    print("  circularity: leave-two-out %.6f against full-basis %.6f, inflation %+.6f"
          % (record["circularity"]["inside_leave_two_out"],
             record["circularity"]["inside_full_basis"], record["circularity"]["inflation"]))

    # ---- two maps ----
    from sklearn.manifold import MDS
    from scipy.stats import spearmanr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = {label: position for position, label in enumerate(labels)}
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(13.0, 6.6), constrained_layout=True)
    for axis, arm, title in ((axes[0], "inside", "inside the 37 shared directions"),
                             (axes[1], "residual", "residual, top 37 of the complement")):
        size = len(labels)
        dissimilarity = np.zeros((size, size))
        for first, second in pairs:
            value = 1.0 - results[arm][(first, second)]
            dissimilarity[index[first], index[second]] = value
            dissimilarity[index[second], index[first]] = value
        model = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed,
                    n_init=8, max_iter=600, metric=True)
        coordinates = model.fit_transform(dissimilarity)
        upper = np.triu_indices(size, 1)
        embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
        target = dissimilarity[upper]
        scale = float((target * embedded).sum() / (embedded ** 2).sum())
        stress = float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))
        rho = float(spearmanr(target, embedded)[0])
        record.setdefault("embeddings", {})[arm] = {
            "coordinates": coordinates.tolist(), "stress_1": stress, "shepard": rho,
            "spread": float(np.std(coordinates))}
        # Drawn: pretrained encoders and autoencoder rungs only. Twins and rank-truncated
        # references are excluded from the picture; every statistic above is unchanged.
        for label in [l for l in labels
                      if meta[l]["population"] not in ("twin", "truncated")]:
            info = meta[label]
            colour = OBJECTIVE_COLOUR.get(info.get("objective"), "0.45")
            filled = True
            axis.scatter(coordinates[index[label], 0], coordinates[index[label], 1],
                         marker=MARKER[info["population"]], s=58 if filled else 44,
                         facecolor=colour if filled else "white", edgecolor=colour,
                         linewidth=1.0, zorder=3)
            text = label
            axis.annotate(text, xy=coordinates[index[label]], xytext=(4, 4),
                          textcoords="offset points", fontsize=5.4, color=colour)
        axis.set_title("%s\nProcrustes %.3f, stress-1 %.3f, Shepard rho %.3f"
                       % (title, record["arms"][arm]["mean"], stress, rho), fontsize=8.5)
        axis.set_xticks([])
        axis.set_yticks([])
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_mds_shared_space.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_mds_shared_space" % args.out)
    print("SHARED_SPACE_MDS_DONE")


if __name__ == "__main__":
    main()
