#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Second-order RSA on the NATIVE pooled caches -- the representations the paper's numbers use.

**Why this is a different arm from the forty-model RSA.** That one mean-pools the dense maps so the
untrained twins can be included under one pooling rule. This one uses `fp_emb_notext/E_*.npy`:
each model's OWN pooling, a CLS token for the ViT families. Those are the representations behind
every headline agreement number -- debiased CKA 0.479001 and mutual k-NN 0.124138 -- so an RSA
value computed here is directly comparable with them and an RSA value computed there is not.

The cost is that no pooled twins exist, so this arm covers the sixteen trained encoders only.

**Construction.** Per encoder an RDM over sampled stimuli, `1 - Pearson correlation` between
stimulus representation vectors; the encoder-by-encoder similarity is the SPEARMAN correlation
between RDM upper triangles. Second-order RSA, Kriegeskorte et al. 2008.

**Reported against the measures already in the paper**, on the SAME rows and the same pair set, so
the question "does RSA see structure the others miss" is answered by a direct comparison rather
than by eye.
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
K = 49
OBJECTIVE_COLOUR = {
    "self-distillation": "#1f4e79", "language-image": "#2e7d32",
    "supervised-classification": "#c0504d", "masked-image": "#7b4fa0",
    "segmentation": "#e08214", "denoising": "#555555"}


def rdm_upper(matrix: np.ndarray) -> np.ndarray:
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    unit = centred / np.clip(np.linalg.norm(centred, axis=1, keepdims=True), 1e-12, None)
    return (1.0 - unit @ unit.T)[np.triu_indices(len(matrix), k=1)].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--stimuli", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.stats import rankdata, spearmanr
    from sklearn.manifold import MDS

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import registry
    from representation_analysis.similarity import Similarity
    from representation_analysis.space import ReleaseSpace
    from representation_analysis.experiments.matched_floor import MatchedFloor
    from knn_measures import mutual_knn_sparse, top_k_indices

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = stored["patient"][keep]
    ladder = json.loads(Path(args.ladder).read_text())

    rng_split = np.random.default_rng(0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))

    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    similarity_tool = Similarity(config)
    floor = MatchedFloor(config)
    pairs = [p for p in itertools.combinations(ENCODERS, 2)
             if floor.table[p[0]] != floor.table[p[1]]]

    views, grams = {}, {}
    for name in ENCODERS:
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))
        rows = block[keep] if len(block) == len(keep) else block
        views[name] = builder.build(name, rows[analysis]).unwhitened
        gram = similarity_tool.linear_gram(views[name])
        grams[name] = (gram, top_k_indices(gram, K),
                       similarity_tool.debiased_hsic(gram, gram))
        del block, rows
        gc.collect()
    print("%d encoders on %d analysis rows, %d cross-architecture pairs"
          % (len(views), len(analysis), len(pairs)), flush=True)

    rng = np.random.default_rng(args.seed)
    sample = np.sort(rng.choice(len(analysis), size=min(args.stimuli, len(analysis)),
                                replace=False))
    ranked = {}
    for name in ENCODERS:
        values = rankdata(rdm_upper(views[name][sample])).astype(np.float32)
        values -= values.mean()
        ranked[name] = values / np.clip(np.linalg.norm(values), 1e-12, None)
        gc.collect()
    print("  RDMs over %d stimuli = %d entries each"
          % (len(sample), len(sample) * (len(sample) - 1) // 2), flush=True)

    index = {name: position for position, name in enumerate(ENCODERS)}
    rsa = np.eye(len(ENCODERS))
    measures = {"rsa": [], "cka": [], "mutual_knn": []}
    for first, second in pairs:
        value = float(np.dot(ranked[first], ranked[second]))
        rsa[index[first], index[second]] = rsa[index[second], index[first]] = value
        measures["rsa"].append(value)
        a, b = grams[first], grams[second]
        scale = np.sqrt(a[2] * b[2])
        measures["cka"].append(float(similarity_tool.debiased_hsic(a[0], b[0]) / scale))
        measures["mutual_knn"].append(mutual_knn_sparse(a[1], b[1], K))

    record = {"design": __doc__, "n_encoders": len(ENCODERS),
              "n_analysis_rows": int(len(analysis)), "n_stimuli": int(len(sample)),
              "n_cross_architecture_pairs": len(pairs),
              "representations": "NATIVE pooled caches, each model's own pooling -- the same "
                                 "representations behind CKA 0.479001 and mutual k-NN 0.124138",
              "similarity_matrix": rsa.tolist(),
              "measure_means": {k: float(np.mean(v)) for k, v in measures.items()},
              "measure_ranges": {k: [float(np.min(v)), float(np.max(v))]
                                 for k, v in measures.items()}}
    print("\n  %-12s %10s %18s" % ("measure", "mean", "range"))
    for name, values in measures.items():
        print("  %-12s %10.6f   [%.4f, %.4f]"
              % (name, np.mean(values), np.min(values), np.max(values)))

    # Does RSA order the pairs the same way the other two do?
    record["agreement_between_measures"] = {}
    for first, second in itertools.combinations(measures, 2):
        rho, pvalue = spearmanr(measures[first], measures[second])
        record["agreement_between_measures"]["%s_vs_%s" % (first, second)] = \
            [float(rho), float(pvalue)]
        print("  %-12s vs %-12s Spearman %+.4f (p %.3g)" % (first, second, rho, pvalue))

    # ---- objective structure: does RSA separate pretraining objectives? ----
    objective = {}
    for name in ENCODERS:
        try:
            objective[name] = str(registry.get(name).objective)
        except Exception:  # noqa: BLE001
            objective[name] = "unrecorded"
    within, between = [], []
    for first, second in pairs:
        (within if objective[first] == objective[second] else between).append(
            rsa[index[first], index[second]])
    record["objective_structure"] = {
        "within_objective_mean": float(np.mean(within)) if within else float("nan"),
        "between_objective_mean": float(np.mean(between)),
        "separation": (float(np.mean(within)) - float(np.mean(between))) if within
        else float("nan"),
        "n_within": len(within), "n_between": len(between)}
    print("\n  objective structure in RSA: within %.4f  between %.4f  separation %+.4f "
          "(%d within, %d between pairs)"
          % (record["objective_structure"]["within_objective_mean"],
             record["objective_structure"]["between_objective_mean"],
             record["objective_structure"]["separation"],
             len(within), len(between)))

    # ---- the map, metric MDS as measured to be the right method ----
    dissimilarity = 1.0 - rsa
    np.fill_diagonal(dissimilarity, 0.0)
    model = MDS(n_components=2, dissimilarity="precomputed", random_state=args.seed,
                n_init=8, max_iter=600, metric=True)
    coordinates = model.fit_transform(dissimilarity)
    upper = np.triu_indices(len(ENCODERS), 1)
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    target = dissimilarity[upper]
    scale = float((target * embedded).sum() / (embedded ** 2).sum())
    stress = float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))
    shepard = float(spearmanr(target, embedded)[0])
    record["embedding"] = {"coordinates": coordinates.tolist(), "stress_1": stress,
                           "shepard": shepard, "method": "metric SMACOF"}
    print("\n  metric MDS: stress-1 %.4f, Shepard rho %+.4f" % (stress, shepard))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(6.2, 5.4), constrained_layout=True)
    for name in ENCODERS:
        position = coordinates[index[name]]
        colour = OBJECTIVE_COLOUR.get(objective[name], "0.45")
        axis.scatter(position[0], position[1], s=58, facecolor=colour, edgecolor="white",
                     linewidth=0.7, zorder=3)
        axis.annotate(name, xy=position, xytext=(5, 4), textcoords="offset points",
                      fontsize=6.4, color="0.2")
    axis.set_title("second-order RSA, native pooled representations\n"
                   "stress-1 %.3f, Shepard rho %.3f" % (stress, shepard), fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=5.5, color=colour,
                          label=label)
               for label, colour in OBJECTIVE_COLOUR.items()]
    axis.legend(handles=handles, frameon=False, fontsize=6.0, loc="best")
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_rsa_native.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_rsa_native" % args.out)
    print("RSA_NATIVE_DONE")


if __name__ == "__main__":
    main()
