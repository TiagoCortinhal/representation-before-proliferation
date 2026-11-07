#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Erase acquisition from the shared subspace. Does cross-encoder agreement survive?

The subspace ranking put brightness first (+0.2347 corrected margin), scanner and operator next
(+0.1654), plane fourth (+0.1000) and anatomy last (+0.0486). If what the sixteen encoders share is
largely acquisition, removing acquisition should remove the agreement. This measures that.

**Each encoder has its own representation INSIDE the shared basis**, `S_i = view_i @ loadings_i`,
n x 50. So the 111 cross-architecture pairs are comparable in the shared space, and "erase from the
50-dimensional shared subspace" means erasing directions of that 50-dimensional space and
recomputing agreement between the sixteen projections through it.

**Two erasure methods, so the result is not an artefact of one.**

``inlp``   Iterative null-space projection: fit a linear probe for the target, project out the span
           of its weights, refit, repeat until the probe reaches chance or `--max-inlp` rounds.
           Classifier form for scanner and operator; **regression form (ridge) for brightness**,
           because brightness is continuous and a classifier form would require binning it, which
           chooses a threshold and erases only the directions that separate those bins.
``leace``  Closed-form LEACE (Belrose et al.): removes ALL linearly decodable information about Z
           in one affine map, with Z the concatenation of one-hot scanner, one-hot operator and
           standardised brightness. No iteration and no probe fitting, so it cannot stop early.

**Every number carries a matched-rank random-direction control.** Erasure removes rank; so does
projecting out the same number of RANDOM directions. Any degradation the random control also
produces is rank loss, not erasure, and the report puts them side by side rather than inviting the
reader to assume.

**The erasure is fitted on labels, so probe honesty and agreement are handled differently and the
difference is stated.** For PROBES the erasure is refitted on each fold's training rows and applied
to that fold's held-out rows, so no probe is scored on a projection fitted with its own labels. For
AGREEMENT the erasure is fitted once on all rows: agreement is unsupervised, has no held-out
notion, and refitting per fold would multiply the expensive part -- sixteen 12,058 x 12,058
neighbour sorts per arm -- by five for no gain in honesty.

**A nonlinear probe check, because linear erasure removes only linear information.** An MLP probe
for scanner is run after erasure. If it recovers what the linear probe cannot, the acquisition
signal is still present in nonlinear form and the erasure claim is weaker than it looks. The
brain-MRI audit found its fingerprint fully linearly accessible; ours may not be, and the MLP is
what distinguishes the two.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.matched_floor import MatchedFloor
from representation_analysis.similarity import Similarity
from representation_analysis.space import ReleaseSpace

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH, SHARED_WIDTH, FOLDS = 150, 50, 5
PROBE = {"C": 0.1, "max_iter": 2000, "random_state": 0}


def orthonormal(matrix: np.ndarray) -> np.ndarray:
    basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if not len(singular):
        return np.zeros((matrix.shape[0], 0))
    rank = int((singular > 1e-10 * singular.max()).sum())
    return basis[:, :rank]


def project_out(space: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Remove the span of `directions` (columns) from the rows of `space`."""
    if directions.shape[1] == 0:
        return space
    basis = orthonormal(directions)
    return space - (space @ basis) @ basis.T


def inlp_directions(space: np.ndarray, targets: dict, rows: np.ndarray, max_rounds: int,
                    seed: int) -> tuple:
    """Directions INLP removes, with a per-target round count. Classifier or ridge per target."""
    working = space.copy()
    collected, rounds = [], {}
    for name, spec in targets.items():
        mask = rows & spec["rows"]
        used = 0
        for _ in range(max_rounds):
            scaler = StandardScaler().fit(working[mask])
            scaled = scaler.transform(working[mask])
            if spec["kind"] == "continuous":
                model = Ridge(alpha=1.0, random_state=seed).fit(scaled, spec["y"][mask])
                weights = np.atleast_2d(model.coef_)
                score = float(r2_score(spec["y"][mask], model.predict(scaled)))
                exhausted = score < 0.01
            else:
                model = LogisticRegression(**PROBE).fit(scaled, spec["y"][mask])
                weights = np.atleast_2d(model.coef_)
                score = float(balanced_accuracy_score(spec["y"][mask], model.predict(scaled)))
                exhausted = score < spec["chance"] + 0.01
            if exhausted:
                break
            direction = (weights / scaler.scale_).T
            collected.append(direction)
            working = project_out(working, direction)
            used += 1
        rounds[name] = used
    if not collected:
        return np.zeros((space.shape[1], 0)), rounds
    return np.concatenate(collected, axis=1), rounds


def leace_projection(space: np.ndarray, concept: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """LEACE: the affine map removing all linearly decodable information about `concept`.

    Whitened cross-covariance route: with X centred and W the inverse square root of its
    covariance, the directions to remove are `W^-1 @ orth(W @ Sigma_XZ)`. Implemented via the
    whitening so the removed subspace is the one LEACE specifies, not merely the regression span --
    the two differ whenever the features are correlated, which they always are here.
    """
    centred = space - space[rows].mean(0, keepdims=True)
    covariance = np.cov(centred[rows], rowvar=False) + 1e-10 * np.eye(space.shape[1])
    values, vectors = np.linalg.eigh(covariance)
    values = np.clip(values, 1e-12, None)
    whiten = vectors @ np.diag(values ** -0.5) @ vectors.T
    unwhiten = vectors @ np.diag(values ** 0.5) @ vectors.T
    concept_centred = concept[rows] - concept[rows].mean(0, keepdims=True)
    cross = centred[rows].T @ concept_centred / max(int(rows.sum()) - 1, 1)
    removed = unwhiten @ orthonormal(whiten @ cross)
    return removed


def block_stats(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(len(array)), "mean": float(array.mean()),
            "median": float(np.median(array)), "sd": float(array.std(ddof=1)),
            "min": float(array.min()), "max": float(array.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--brightness", required=True)
    ap.add_argument("--k", type=int, default=49)
    ap.add_argument("--max-inlp", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mlp-hidden", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from knn_measures import top_k_indices, mutual_knn_sparse

    config = Config()
    config.apply_threads()
    similarity = Similarity(config)
    source = FrameSource(config, condition="no-text")
    labels_path = config.paths.data / "fp_emb" / "fp_labels.npz"
    cohort = source.cohort("FETAL_PLANES", labels_path=labels_path)
    keep = np.asarray(cohort.keep)
    stored = np.load(labels_path, allow_pickle=True)
    floor = MatchedFloor(config)
    cache = Path(args.cache)
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    n = int(keep.sum())

    plane = stored["plane"][keep].astype(int)
    machine = stored["machine"][keep].astype(int)
    operator = stored["operator"][keep].astype(int)
    brain = stored["brain"][keep].astype(int)
    patient = stored["patient"][keep]
    operator_names = [str(x) for x in stored["op_names"]]
    named = operator != operator_names.index("Other")
    brightness = np.load(args.brightness)
    if len(brightness) != n:
        raise SystemExit("REFUSING: brightness has %d rows, cohort has %d"
                         % (len(brightness), n))

    everything = np.ones(n, bool)
    erase_targets = {
        "scanner": {"kind": "class", "y": machine, "rows": everything,
                    "chance": 1.0 / len(np.unique(machine))},
        "operator": {"kind": "class", "y": operator, "rows": named,
                     "chance": 1.0 / len(np.unique(operator[named]))},
        "brightness": {"kind": "continuous", "y": brightness, "rows": everything, "chance": 0.0},
    }
    read_targets = dict(erase_targets)
    read_targets["plane"] = {"kind": "class", "y": plane, "rows": everything,
                             "chance": 1.0 / len(np.unique(plane))}
    read_targets["sub_plane"] = {"kind": "class", "y": np.where(brain < 0, 0, brain),
                                 "rows": brain >= 0,
                                 "chance": 1.0 / len(np.unique(brain[brain >= 0]))}

    # Concept matrix for LEACE: one-hot scanner, one-hot operator, standardised brightness.
    def one_hot(values, mask):
        levels = np.unique(values[mask])
        out = np.zeros((len(values), len(levels)))
        for index, level in enumerate(levels):
            out[(values == level) & mask, index] = 1.0
        return out

    concept = np.concatenate([
        one_hot(machine, everything), one_hot(operator, named),
        ((brightness - brightness.mean()) / brightness.std())[:, None]], axis=1)
    print("n=%d, concept matrix %s (one-hot scanner + one-hot operator + brightness)"
          % (n, concept.shape), flush=True)

    # ---- the shared subspace, fitted on all rows (unsupervised) ----
    views = {}
    for name in ENCODERS:
        block = np.load(cache / ("E_%s.npy" % name))
        built = builder.build(name, block[keep] if len(block) == len(keep) else block)
        views[name] = np.ascontiguousarray(built.unwhitened, dtype=np.float64)
        del block, built
    concatenated = np.concatenate([views[name] for name in ENCODERS], axis=1)
    left, _, _ = np.linalg.svd(concatenated, full_matrices=False)
    basis = left[:, :SHARED_WIDTH]
    del concatenated, left
    gc.collect()
    shared = {name: views[name] @ np.linalg.lstsq(views[name], basis, rcond=None)[0]
              for name in ENCODERS}
    print("shared subspace built: %d encoders x (%d, %d)"
          % (len(shared), n, SHARED_WIDTH), flush=True)

    rng = np.random.default_rng(args.seed)
    # The acquisition directions are properties of the SHARED SUBSPACE, so they are found on its
    # own representation of the data -- the consensus, the mean of the sixteen projections -- and
    # not on any one encoder. Using `shared[ENCODERS[0]]` would make the erased subspace depend on
    # which encoder happens to be first in the tuple, and the directions are coordinates of the
    # same 50-dimensional space either way, so they apply unchanged to every encoder.
    consensus = np.mean([shared[name] for name in ENCODERS], axis=0)
    reference = consensus
    inlp_dirs, inlp_rounds = inlp_directions(reference, erase_targets, everything,
                                             args.max_inlp, args.seed)
    leace_dirs = leace_projection(reference, concept, everything)
    ranks = {"inlp": int(orthonormal(inlp_dirs).shape[1]),
             "leace": int(leace_dirs.shape[1])}
    print("rank removed: INLP %d (rounds %s), LEACE %d, of %d"
          % (ranks["inlp"], inlp_rounds, ranks["leace"], SHARED_WIDTH), flush=True)

    arms = {"before": None, "inlp": inlp_dirs, "leace": leace_dirs}
    for method, rank in ranks.items():
        arms["random_%d" % rank] = rng.normal(size=(SHARED_WIDTH, rank))

    record = {"design": __doc__, "n_rows": n, "shared_width": SHARED_WIDTH, "k": args.k,
              "rank_removed": ranks, "inlp_rounds": inlp_rounds,
              "brightness_form": "ridge regression (continuous), not a binned classifier",
              "erasure_fit": "agreement: once on all rows; probes: refitted per fold on training "
                             "rows only",
              "erasure_basis": "directions found on the CONSENSUS (mean of the 16 shared "
                               "projections), not on any single encoder",
              "arms": {}}

    pairs = list(itertools.combinations(ENCODERS, 2))
    same_arch = {p for p in pairs if floor.table[p[0]] == floor.table[p[1]]}
    folds = list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))

    for arm, directions in arms.items():
        print("\n================ arm %s" % arm, flush=True)
        projected = {name: (shared[name] if directions is None
                            else project_out(shared[name], directions)) for name in ENCODERS}

        # ---- 1. agreement ----
        grams, knn, selfterm = {}, {}, {}
        for name in ENCODERS:
            grams[name] = similarity.linear_gram(projected[name])
            knn[name] = top_k_indices(grams[name], args.k)
            selfterm[name] = similarity.debiased_hsic(grams[name], grams[name])
        mk_cross, cka_cross, mk_same, cka_same = [], [], [], []
        for leftn, rightn in pairs:
            mk = mutual_knn_sparse(knn[leftn], knn[rightn], args.k)
            scale = np.sqrt(selfterm[leftn] * selfterm[rightn])
            cka = float(similarity.debiased_hsic(grams[leftn], grams[rightn]) / scale) \
                if scale > 0 else float("nan")
            if (leftn, rightn) in same_arch:
                mk_same.append(mk)
                cka_same.append(cka)
            else:
                mk_cross.append(mk)
                cka_cross.append(cka)
        entry = {"mutual_knn_cross": block_stats(mk_cross),
                 "mutual_knn_same": block_stats(mk_same),
                 "linear_cka_cross": block_stats(cka_cross),
                 "linear_cka_same": block_stats(cka_same),
                 "chance_mutual_knn": args.k / (n - 1),
                 "mutual_knn_cross_enrichment": float(np.mean(mk_cross) / (args.k / (n - 1)))}
        print("  agreement: mutual k-NN cross %.6f (%.1fx chance) | linear CKA cross %.6f"
              % (entry["mutual_knn_cross"]["mean"], entry["mutual_knn_cross_enrichment"],
                 entry["linear_cka_cross"]["mean"]), flush=True)
        del grams, knn, selfterm
        gc.collect()

        # ---- 2 and 3. decodability, erasure refitted per fold on TRAIN rows only ----
        probes = {}
        for target, spec in read_targets.items():
            scores, mlp_scores = [], []
            for train_idx, test_idx in folds:
                train = np.zeros(n, bool)
                train[train_idx] = True
                # Probes read the CONSENSUS, which is what "decodability of the shared subspace"
                # means and what the GCCA job probed, so the two are comparable.
                if directions is None:
                    fitted = consensus
                elif arm == "inlp":
                    local, _ = inlp_directions(consensus, erase_targets, train,
                                               args.max_inlp, args.seed)
                    fitted = project_out(consensus, local)
                elif arm == "leace":
                    fitted = project_out(consensus,
                                         leace_projection(consensus, concept, train))
                else:
                    fitted = project_out(consensus, directions)
                mask_train = train & spec["rows"]
                mask_test = (~train) & spec["rows"]
                if mask_train.sum() < 10 or mask_test.sum() < 10:
                    continue
                scaler = StandardScaler().fit(fitted[mask_train])
                x_train = scaler.transform(fitted[mask_train])
                x_test = scaler.transform(fitted[mask_test])
                if spec["kind"] == "continuous":
                    model = Ridge(alpha=1.0, random_state=0).fit(x_train, spec["y"][mask_train])
                    scores.append(float(r2_score(spec["y"][mask_test], model.predict(x_test))))
                else:
                    model = LogisticRegression(**PROBE).fit(x_train, spec["y"][mask_train])
                    scores.append(float(balanced_accuracy_score(
                        spec["y"][mask_test], model.predict(x_test))))
                    if target == "scanner" and arm != "before":
                        mlp = MLPClassifier(hidden_layer_sizes=(args.mlp_hidden,),
                                            max_iter=400, random_state=0).fit(
                            x_train, spec["y"][mask_train])
                        mlp_scores.append(float(balanced_accuracy_score(
                            spec["y"][mask_test], mlp.predict(x_test))))
            if not scores:
                continue
            chance = spec["chance"]
            probes[target] = {
                "raw_mean": float(np.mean(scores)), "raw_sd": float(np.std(scores, ddof=1)),
                "chance": chance,
                "corrected_mean": float((np.mean(scores) - chance) / (1 - chance))
                if chance < 1 else float("nan"),
                "n_folds": len(scores)}
            if mlp_scores:
                probes[target]["mlp_raw_mean"] = float(np.mean(mlp_scores))
                probes[target]["mlp_corrected_mean"] = float(
                    (np.mean(mlp_scores) - chance) / (1 - chance))
            print("  probe %-11s raw %.4f corr %.4f%s"
                  % (target, probes[target]["raw_mean"], probes[target]["corrected_mean"],
                     "   MLP raw %.4f corr %.4f" % (probes[target]["mlp_raw_mean"],
                                                    probes[target]["mlp_corrected_mean"])
                     if mlp_scores else ""), flush=True)
        entry["probes"] = probes
        record["arms"][arm] = entry
        del projected
        gc.collect()

    print("\n================ does agreement survive erasure?")
    print("  %-14s %6s %14s %12s %14s %12s"
          % ("arm", "rank", "mknn cross", "x chance", "linear CKA", "plane corr"))
    for arm, entry in record["arms"].items():
        rank = (0 if arm == "before" else
                ranks.get(arm, int(arm.rsplit("_", 1)[-1]) if arm.startswith("random") else 0))
        plane_corr = entry["probes"].get("plane", {}).get("corrected_mean", float("nan"))
        print("  %-14s %6d %14.6f %12.1fx %14.6f %12.4f"
              % (arm, rank, entry["mutual_knn_cross"]["mean"],
                 entry["mutual_knn_cross_enrichment"], entry["linear_cka_cross"]["mean"],
                 plane_corr))
    print("\n  any degradation the matched-rank RANDOM arm also produces is rank loss, not erasure")

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("ERASE_ACQUISITION_DONE")


if __name__ == "__main__":
    main()
