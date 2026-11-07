#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""RSA that SHOWS the categories, and RSA on the full grid x channel representation.

**What the first RSA did not do.** It sampled stimuli at random and correlated RDM upper triangles.
That is a valid second-order RSA, but nothing in it is organised by category, so a reader cannot
see whether an encoder's RDM has plane structure at all -- only how two encoders' RDMs correlate.
The canonical RSA figure is the RDM ITSELF, with stimuli ordered by category so block structure is
visible, and that is added here.

**Stimuli are ordered, not averaged.** A category-centroid RDM over six planes gives fifteen
entries, which is far too few to compare sixteen encoders against each other. So the RDM stays at
stimulus level and the stimuli are SORTED by plane, with an equal number drawn per plane. Block
structure then appears as a visible diagonal if the representation separates planes, and the same
thing is quantified as a `category index`: mean between-plane distance minus mean within-plane
distance, so a number accompanies the picture.

**TWO REPRESENTATIONS, which is the second question.**

``pooled``  each encoder's NATIVE pooled vector -- the representation behind every headline number.
``dense``   the full spatial map pooled to a common 7x7 grid and FLATTENED to grid x channel, so
            the RDM is built from where things are as well as what they are. Reduced to the same
            150 components afterwards, so the two arms differ in what they encode rather than in
            how wide they are.

If the dense arm shows category structure the pooled arm does not, the plane information is
spatially arranged and pooling destroys it. If both show the same thing, pooling is not what is
hiding the categories.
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
GRID = 7


def rdm(matrix: np.ndarray) -> np.ndarray:
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    unit = centred / np.clip(np.linalg.norm(centred, axis=1, keepdims=True), 1e-12, None)
    return 1.0 - unit @ unit.T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--per-class", type=int, default=90,
                    help="stimuli drawn PER PLANE, equally, so no class dominates the RDM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.stats import rankdata, spearmanr

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import registry
    from representation_analysis.space import ReleaseSpace
    from representation_analysis.experiments.matched_floor import MatchedFloor
    from dense_mask_probe import pool_feature_grid

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    plane = stored["plane"][keep].astype(int)
    patient = stored["patient"][keep]
    plane_names = [str(x) for x in stored["plane_names"]]
    n = int(keep.sum())
    ladder = json.loads(Path(args.ladder).read_text())

    rng_split = np.random.default_rng(0)
    patients = np.unique(patient)
    shuffled = rng_split.permutation(patients)
    cut = int(round(ladder.get("train_share", 0.6) * len(shuffled)))
    train_patients = set(shuffled[:cut].tolist())
    analysis = np.flatnonzero(np.array([p not in train_patients for p in patient]))

    # ---- an EQUAL draw per plane, then SORTED by plane so blocks are visible ----
    rng = np.random.default_rng(args.seed)
    classes = sorted(np.unique(plane[analysis]).tolist())
    chosen = []
    for label in classes:
        members = analysis[plane[analysis] == label]
        if len(members) < args.per_class:
            raise SystemExit("REFUSING: plane %s has %d analysis frames, %d requested"
                             % (plane_names[label], len(members), args.per_class))
        chosen.append(rng.choice(members, size=args.per_class, replace=False))
    selected = np.concatenate(chosen)
    labels_sorted = plane[selected]
    boundaries = np.cumsum([args.per_class] * len(classes))[:-1]
    print("%d stimuli, %d planes x %d each, sorted by plane"
          % (len(selected), len(classes), args.per_class), flush=True)

    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    floor = MatchedFloor(config)
    pairs = [p for p in itertools.combinations(ENCODERS, 2)
             if floor.table[p[0]] != floor.table[p[1]]]
    dense = Path(args.dense)
    dense_rows = np.load(args.rows)
    position_in_dense = {int(row): index for index, row in enumerate(dense_rows.tolist())}
    dense_positions = np.array([position_in_dense[int(r)] for r in selected])

    same = labels_sorted[:, None] == labels_sorted[None, :]
    upper = np.triu_indices(len(selected), 1)
    within_mask = same[upper]

    record = {"design": __doc__, "n_stimuli": int(len(selected)),
              "per_class": args.per_class, "planes": [plane_names[c] for c in classes],
              "n_cross_architecture_pairs": len(pairs), "arms": {}}
    arm_rdms: dict = {}

    for arm in ("pooled", "dense"):
        print("\n================ %s arm" % arm, flush=True)
        matrices = {}
        for name in ENCODERS:
            if arm == "pooled":
                block = np.load(Path(args.cache) / ("E_%s.npy" % name))
                rows = block[keep] if len(block) == len(keep) else block
                features = rows[selected].astype(np.float64)
                del block, rows
            else:
                block = np.load(dense / ("%s_final.npy" % name), mmap_mode="r")
                chunk = np.asarray(block[dense_positions], dtype=np.float32)
                del block
                chunk = pool_feature_grid(chunk, GRID, GRID)
                # FLATTENED grid x channel: the RDM then depends on WHERE a feature is, not only
                # on how much of it there is. That is the whole difference from the pooled arm.
                features = chunk.reshape(len(selected), -1).astype(np.float64)
                del chunk
            matrices[name] = builder.build(name, features).unwhitened
            del features
            gc.collect()
        print("  built %d representations at %d components"
              % (len(matrices), matrices[ENCODERS[0]].shape[1]), flush=True)

        per_encoder, ranked = {}, {}
        for name in ENCODERS:
            matrix = rdm(matrices[name])
            values = matrix[upper]
            within = float(values[within_mask].mean())
            between = float(values[~within_mask].mean())
            per_encoder[name] = {
                "within_plane_mean": within, "between_plane_mean": between,
                "category_index": between - within,
                "category_index_normalised": (between - within) / values.std()}
            arm_rdms.setdefault(arm, {})[name] = matrix.astype(np.float32)
            scores = rankdata(values).astype(np.float32)
            scores -= scores.mean()
            ranked[name] = scores / np.clip(np.linalg.norm(scores), 1e-12, None)
            del matrix, values
            gc.collect()

        second_order = [float(np.dot(ranked[a], ranked[b])) for a, b in pairs]
        indices = [per_encoder[name]["category_index"] for name in ENCODERS]
        record["arms"][arm] = {
            "per_encoder": per_encoder,
            "second_order_rsa_mean": float(np.mean(second_order)),
            "second_order_rsa_range": [float(np.min(second_order)),
                                       float(np.max(second_order))],
            "category_index_mean": float(np.mean(indices)),
            "category_index_range": [float(np.min(indices)), float(np.max(indices))]}
        print("  second-order RSA mean %.6f  [%.4f, %.4f]"
              % (record["arms"][arm]["second_order_rsa_mean"],
                 record["arms"][arm]["second_order_rsa_range"][0],
                 record["arms"][arm]["second_order_rsa_range"][1]))
        print("  %-14s %12s %12s %12s" % ("encoder", "within", "between", "cat. index"))
        for name in sorted(ENCODERS, key=lambda e: -per_encoder[e]["category_index"]):
            entry = per_encoder[name]
            print("  %-14s %12.4f %12.4f %12.4f"
                  % (name, entry["within_plane_mean"], entry["between_plane_mean"],
                     entry["category_index"]))
        del matrices, ranked
        gc.collect()

    # ---- does the dense arm see categories the pooled arm does not? ----
    pooled_index = [record["arms"]["pooled"]["per_encoder"][n]["category_index"]
                    for n in ENCODERS]
    dense_index = [record["arms"]["dense"]["per_encoder"][n]["category_index"] for n in ENCODERS]
    rho, pvalue = spearmanr(pooled_index, dense_index)
    record["pooled_vs_dense"] = {
        "category_index_spearman": [float(rho), float(pvalue)],
        "mean_pooled": float(np.mean(pooled_index)),
        "mean_dense": float(np.mean(dense_index)),
        "dense_higher": bool(np.mean(dense_index) > np.mean(pooled_index)),
        "reading": "if the dense arm's category index is materially higher, plane information is "
                   "spatially arranged and pooling destroys it; if the two match, pooling is not "
                   "what hides the categories"}
    print("\n  category index: pooled mean %.4f, dense mean %.4f, Spearman between them %+.4f"
          % (np.mean(pooled_index), np.mean(dense_index), rho))

    # ---- the figure: RDMs with plane boundaries, both arms ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = ["DINOv2", "FetalCLIP", "SAM", "SD-DIFT"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, len(show), figsize=(3.0 * len(show), 6.4),
                                constrained_layout=True)
    for row, arm in enumerate(("pooled", "dense")):
        for column, name in enumerate(show):
            axis = axes[row, column]
            matrix = arm_rdms[arm][name]
            axis.imshow(matrix, cmap="viridis", interpolation="nearest")
            for edge in boundaries:
                axis.axhline(edge - 0.5, color="white", linewidth=0.6)
                axis.axvline(edge - 0.5, color="white", linewidth=0.6)
            entry = record["arms"][arm]["per_encoder"][name]
            axis.set_title("%s  %s\ncategory index %.3f" % (name, arm, entry["category_index"]),
                           fontsize=7)
            axis.set_xticks([])
            axis.set_yticks([])
    out = Path(args.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out / ("fig_rsa_rdm_categories.%s" % extension), bbox_inches="tight")
    plt.close(figure)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and fig_rsa_rdm_categories" % args.out)
    print("RSA_CATEGORIES_DONE")


if __name__ == "__main__":
    main()
