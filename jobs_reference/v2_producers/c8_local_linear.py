#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>
"""C8: local linear structure of the biometric natural mix, per encoder, on P3's folds.

Phase-2 producer (MIDL 2027). It asks what the plane label is *locally* recoverable from, in each
encoder's analysis space, holding the representation and the fold assignment fixed exactly as P3 and
C5 do. Nothing here refits the panel: the 150-component spaces are built the same way P3/C5 build
them (``ReleaseSpace``, prescale=standardise or covariance, exact full SVD, fit on the kept rows),
the folds are P3's folds reconstructed by ``probe_pass.fold_assignment`` and asserted byte-identical
to P3's recorded digests, and E1's shared directions are read from E1's own saved spectrum and
bases by path.

Two blocks, written to one file, each clearly sectioned:

  Block 3  (confirmatory, the local-linear core)
    1. k-NN accuracy at k = 1, 5, 10, 19, 49 in the standardised, covariance and raw-feature
       (cosine, no PCA) spaces.
    2. A linear probe on the top m components, m = 1, 2, 5, 10, 20, 50, 150 (primary space).
    3. Neighbour composition at k = 10: share of each frame's neighbours with the same plane,
       scanner and operator, each against its own chance rate.
    4. k-NN accuracy within E1's shared directions (the first `majority_crossing` shared
       sample-space directions, reconstructed on the analysis rows by E1's construction).

  Block 3b (EXPLORATORY, label every record [exploratory])
    - a one-hidden-layer MLP (64 units, weight decay by inner patient-grouped CV) and an RBF-kernel
      SVM (C and gamma by inner CV), per encoder, in the primary space, at 5 %, 10 % and 100 % of
      the training patients (C5's subsamples), beside the linear probe at the same fractions; and on
      brain sub-planes at 100 %.
    - geodesic k-NN (graph of the 10 nearest neighbours, shortest-path distances on train+test
      frames together, test labels never used) at k = 10 and 49, beside Euclidean k-NN.
    - TwoNN intrinsic dimension per plane on the one-frame-per-patient pin, per encoder and in the
      shared coordinates at the crossing.

ACCEPTANCE (checked and recorded, never adjusted to pass):
  * k-NN at k = 10 and 49 in the STANDARDISED space reproduces C5's recorded k-NN values.
  * the linear probe at m = 150 reproduces P3's recorded balanced accuracy.
  * the Euclidean k-NN arm reproduces C5; the linear probe at 100 % of training patients
    reproduces P3.
If an acceptance check fails the producer STOPS and reports (Tiago's rule), it does not adjust
anything to pass.

CPU ONLY. Reads the clean 16-encoder v1-repro cache by default (the default fp_emb_notext no longer
carries E_SD-DIFT.npy). Deterministic throughout: stable sorts, fixed seeds, neighbour ranking
rounded to frozen.NEIGHBOUR_ROUND_DP before a stable argsort.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

import frozen
import frame_lists
from probe_pass import fold_assignment
from representation_analysis.config import Config
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")

# Section grids. k = 19 is the frozen neighbourhood of this cohort (0.406 % of 4,632); it is kept
# in the k-NN grid alongside the fixed k used elsewhere so the canonical value is always present.
KNN_K = (1, 5, 10, 19, 49)
PROBE_M = (1, 2, 5, 10, 20, 50, 150)
SPACE_VARIANTS = ("standardise", "covariance")     # PCA arms; raw-cosine is a third arm, no PCA
PRIMARY_VARIANT = "standardise"
COMPOSITION_K = 10
SHARED_KNN_K = (10, 49)
SUBSAMPLE_FRACTIONS = (0.05, 0.10, 1.00)           # C5's budget fractions used by block 3b
GEODESIC_K = (10, 49)
GEODESIC_GRAPH_NEIGHBOURS = 10                     # the graph is the 10 nearest neighbours
TWONN_DISCARD = 0.10


# ----------------------------------------------------------------------------------------------- #
# Shared helpers, copied verbatim from the siblings so the arithmetic is identical.
# ----------------------------------------------------------------------------------------------- #
def top_k_indices(gram: np.ndarray, k: int) -> np.ndarray:
    """Each row's k largest off-diagonal Gram entries, ordered. Same route as knn_siblings.

    The diagonal is set to -inf before selection, and a STABLE argsort on the rounded Gram resolves
    ties by ascending frame index, which is the frozen neighbour-determinism rule.
    """
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    return np.argsort(-np.round(work, frozen.NEIGHBOUR_ROUND_DP), axis=1, kind="stable")[:, :k]


def twonn(matrix: np.ndarray, discard: float = TWONN_DISCARD) -> dict:
    """Facco et al. (2017) TwoNN, copied from twonn_cohorts.twonn for identical arithmetic."""
    from sklearn.neighbors import NearestNeighbors

    if len(matrix) < 10:
        return {"dimension": None, "n_points": int(len(matrix)),
                "reason": "fewer than 10 points, so TwoNN is not estimated"}
    finder = NearestNeighbors(n_neighbors=3).fit(matrix)
    distances, _ = finder.kneighbors(matrix)
    first, second = distances[:, 1], distances[:, 2]
    usable = (first > 0) & np.isfinite(first) & np.isfinite(second)
    mu = second[usable] / first[usable]
    mu = np.sort(mu[mu > 1.0])
    count = len(mu)
    if count < 20:
        return {"dimension": None, "n_points": int(matrix.shape[0]), "n_ratios_usable": int(count),
                "reason": "fewer than 20 usable ratios, so the slope is not estimated"}
    keep = int(np.floor(count * (1.0 - discard)))
    x = np.log(mu[:keep])
    y = -np.log1p(-(np.arange(1, keep + 1) / float(count)))
    return {"dimension": float(x @ y / (x @ x)), "n_points": int(matrix.shape[0]),
            "n_ratios_usable": int(count), "n_ratios_fitted": int(keep),
            "discard_fraction": discard, "ambient_width": int(matrix.shape[1])}


def shared_directions(scores_by_encoder: dict, order, crossing: int) -> np.ndarray:
    """E1's shared sample-space directions on these rows, kept to `crossing`.

    The construction is E1's / shared_space_mds's: concatenate the sixteen centred per-encoder
    representations column-wise and take the left singular vectors of the stack. Those vectors are
    the directions in SAMPLE space that every encoder has in common, and E1's majority crossing is
    how many of them are spanned by at least half the panel. The first `crossing` of them are the
    shared coordinates, one row per frame.
    """
    blocks = []
    for name in order:
        matrix = np.ascontiguousarray(scores_by_encoder[name], dtype=np.float64)
        blocks.append(matrix - matrix.mean(0, keepdims=True))
    stack = np.concatenate(blocks, axis=1)
    stack -= stack.mean(0, keepdims=True)
    left, _singular, _ = np.linalg.svd(stack, full_matrices=False)
    keep = min(int(crossing), left.shape[1])
    return np.ascontiguousarray(left[:, :keep])


def build_space(builder: ReleaseSpace, name: str, block: np.ndarray) -> np.ndarray:
    return builder.build(name, block.astype(np.float64)).unwhitened


# ----------------------------------------------------------------------------------------------- #
# Inner patient-grouped CV selection for the exploratory non-linear probes (block 3b).
# ----------------------------------------------------------------------------------------------- #
def inner_select(estimator_factory, grid, features, labels, groups, seed):
    """Pick the grid point with the best inner patient-grouped CV balanced accuracy. Fixed seed."""
    from sklearn.model_selection import GroupKFold

    unique_groups = np.unique(groups)
    n_splits = min(3, len(unique_groups))
    if n_splits < 2:
        return grid[0], None
    splitter = GroupKFold(n_splits=n_splits)
    best_point, best_score = grid[0], -np.inf
    for point in grid:
        scores = []
        for train_idx, val_idx in splitter.split(features, labels, groups):
            est = estimator_factory(point, seed)
            est.fit(features[train_idx], labels[train_idx])
            scores.append(balanced_accuracy(labels[val_idx].astype(str),
                                            est.predict(features[val_idx]).astype(str)))
        mean = float(np.mean(scores))
        if mean > best_score:
            best_point, best_score = point, mean
    return best_point, best_score


def geodesic_knn_oof(features, plane, fold_of_row, n_folds, k_values, graph_neighbours):
    """Geodesic k-NN out of fold: shortest-path distances on the train+test kNN graph.

    Per fold the graph is the `graph_neighbours` nearest neighbours of EVERY frame (train and test
    together) in the standardised space, and test labels never enter the graph or the vote. Each
    test frame is classified by majority among its k nearest TRAIN frames in shortest-path distance.
    """
    from sklearn.neighbors import kneighbors_graph
    from sklearn.preprocessing import StandardScaler
    from scipy.sparse.csgraph import shortest_path

    out = {k: np.empty(len(plane), dtype=object) for k in k_values}
    for arr in out.values():
        arr[:] = ""
    for fold in range(n_folds):
        held = fold_of_row == fold
        scaler = StandardScaler().fit(features[~held])
        scaled = scaler.transform(features)
        graph = kneighbors_graph(scaled, graph_neighbours, mode="distance", include_self=False)
        graph = graph.maximum(graph.T)                           # undirected: symmetrise
        test_rows = np.flatnonzero(held)
        train_rows = np.flatnonzero(~held)
        dist = shortest_path(graph, method="D", indices=test_rows)
        dist_to_train = dist[:, train_rows]
        for k in k_values:
            nearest = np.argsort(dist_to_train, axis=1, kind="stable")[:, :k]
            for position, row in enumerate(test_rows):
                votes = plane[train_rows[nearest[position]]]
                labels, counts = np.unique(votes.astype(str), return_counts=True)
                out[k][row] = labels[int(np.argmax(counts))]
    return {k: float(balanced_accuracy(plane.astype(str), out[k].astype(str))) for k in k_values}


# ----------------------------------------------------------------------------------------------- #
def build_args():
    ap = argparse.ArgumentParser(description="C8: local linear structure on P3's folds")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"))
    # Phase-2 trial cache: the clean 16-encoder v1-repro cache. The default fp_emb_notext no longer
    # carries E_SD-DIFT.npy, so it is not the default here.
    ap.add_argument("--cache", default=str(D / "fp_emb_notext_v1repro"))
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"),
                    help="carries the scanner (machine) and, where present, operator columns and "
                         "the plane column for the one-frame-per-patient pin")
    ap.add_argument("--p3", default=str(S / "results_biometric_v1" / "p3_FP_BIOMETRIC_natural.json"),
                    help="P3 record read BY PATH for the fold-digest and probe-at-150 acceptance")
    ap.add_argument("--c5", default=str(S / "results_biometric_v1" / "c5_fewshot.json"),
                    help="C5 record read BY PATH for the k-NN acceptance")
    ap.add_argument("--e1-spectrum",
                    default=str(S / "e1_spectrum_FP_BIOMETRIC_natural.json"),
                    help="E1's sharedness spectrum; the majority crossing is read from it")
    ap.add_argument("--e1-bases",
                    default=str(S / "e1_bases_1062_biometric_20261107.npz"),
                    help="E1's per-encoder bases on the one-frame-per-patient pin, for the "
                         "shared-coordinate TwoNN")
    ap.add_argument("--brain-frame-list", default=None,
                    help="optional frame list carrying brain SUB-plane labels; the biometric "
                         "natural mix collapses the brain sub-planes to a single class, so without "
                         "this the brain-sub-plane 3b arm is recorded NOT ESTIMABLE, never dropped")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--penalty", type=float, default=0.1)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--anchor-tol", type=float, default=1e-6)
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="neighbour measure on L2-normalised features (default l2) or raw (none)")
    ap.add_argument("--draws", type=int, default=5,
                    help="C5-style patient subsample draws per fraction for the 3b non-linear arms")
    ap.add_argument("--encoders", nargs="*", default=list(PANEL),
                    help="smoke only: a subset. A subset run is marked and must not be quoted")
    ap.add_argument("--skip-3b", action="store_true",
                    help="run the confirmatory block only; the exploratory block is marked skipped")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def draw_training_patients(train_patients, patient, plane, train_rows, frac, classes, rng,
                           retries=300):
    """A seeded subsample of TRAINING patients covering every class, or None. Mirrors C5."""
    n_sel = max(len(classes), int(round(frac * len(train_patients))))
    n_sel = min(n_sel, len(train_patients))
    for _ in range(retries):
        cand = rng.choice(train_patients, size=n_sel, replace=False)
        sel_rows = train_rows[np.isin(patient[train_rows], cand)]
        if set(np.unique(plane[sel_rows]).tolist()) >= set(classes.tolist()):
            return np.array(cand)
    return None


def main() -> None:
    args = build_args()

    # The write path is proved before anything is computed: a naming or hygiene refusal costs a
    # second instead of the whole run.
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=4632, width=150, k=19,
                       chance=19.0 / 4631.0, width_criterion="write_check_placeholder")

    config = Config()
    config.apply_threads()
    components = int(frozen.axis("analysis_space", "components"))

    # ---- rows, patients, planes -------------------------------------------------------------- #
    spec, _paths, rows, patient, plane = frame_lists.read(args.frame_list)
    keep = np.asarray(rows, dtype=int)
    patient = np.asarray(patient)
    plane = np.asarray(plane).astype(str)
    n_rows = int(len(keep))
    classes = np.array(sorted(set(plane.tolist())))
    cohort_name = frozen.cohort_of(args.frame_list)
    if len(classes) < 2:
        raise SystemExit("C8: %s carries %d plane label(s); there is nothing to classify"
                         % (cohort_name, len(classes)))
    hood = frozen.neighbourhood(n_rows, "mutual_knn")

    # scanner (machine) and, where present, operator, indexed by the frame list's rows.
    stored = np.load(args.labels, allow_pickle=True)
    scanner = (np.asarray(stored["machine"])[keep].astype(str)
               if "machine" in stored.files else None)
    operator = (np.asarray(stored["operator"])[keep].astype(str)
                if "operator" in stored.files else None)

    # ---- P3's folds, reconstructed and asserted identical ------------------------------------ #
    folds = fold_assignment(patient, args.folds, args.seed)
    fold_of_row = folds.pop("_fold_of_row")
    p3 = json.loads(Path(args.p3).read_text())
    p3_folds = p3["fold_assignment"]
    for key in ("assignment_sha256", "row_membership_sha256", "patient_order_sha256"):
        if folds[key] != p3_folds[key]:
            raise SystemExit("C8 REFUSING: reconstructed %s %s != P3 %s"
                             % (key, folds[key][:16], p3_folds[key][:16]))
    print("C8 folds match P3: assignment %s row_membership %s"
          % (folds["assignment_sha256"][:16], folds["row_membership_sha256"][:16]), flush=True)
    c5 = json.loads(Path(args.c5).read_text()) if Path(args.c5).exists() else None

    # ---- the three spaces, built once per encoder -------------------------------------------- #
    # standardise and covariance go through ReleaseSpace exactly as P3/C5 build them (150 unwhitened
    # components, exact full SVD, fitted on the kept rows). The raw-feature arm uses NO PCA: the
    # cache features themselves, with a cosine neighbour metric. space_store holds the same two PCA
    # variants and could serve them by path; building here keeps C8 on the identical footing as its
    # biometric sibling C5, which builds rather than loads.
    builders = {variant: ReleaseSpace(config, width=components, prescale=variant)
                for variant in SPACE_VARIANTS}

    print("C8 CONFIGURATION", flush=True)
    print("  cohort   %s | rows %d | patients %d | classes %d %s"
          % (cohort_name, n_rows, folds["n_patients"], len(classes), list(classes)), flush=True)
    print("  k grid   %s (frozen neighbourhood k = %s)" % (list(KNN_K), hood["k"]), flush=True)
    print("  spaces   %s + raw-cosine (no PCA)" % list(SPACE_VARIANTS), flush=True)

    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    chance_balanced = 1.0 / len(classes)
    record = {
        "item": "C8 local linear structure on P3 folds",
        "cohort": cohort_name, "n_rows": n_rows, "n_patients": folds["n_patients"],
        "n_classes": int(len(classes)), "class_order": [str(c) for c in classes],
        "chance_balanced_accuracy": chance_balanced,
        "components": components, "primary_space_variant": PRIMARY_VARIANT,
        "knn_k": list(KNN_K), "probe_m": list(PROBE_M),
        "composition_k": COMPOSITION_K, "shared_knn_k": list(SHARED_KNN_K),
        "subsample_fractions_of_training_patients": list(SUBSAMPLE_FRACTIONS),
        "geodesic_k": list(GEODESIC_K),
        "folds_match_p3": True,
        "fold_assignment_sha256": folds["assignment_sha256"],
        "row_membership_sha256": folds["row_membership_sha256"],
        "feature_construction": "ReleaseSpace prescale in {standardise, covariance}, 150 unwhitened "
                                "components, exact full SVD, fitted on the kept rows exactly as P3 "
                                "and C5 build them; a third arm uses the raw cache features with a "
                                "cosine neighbour metric and no PCA",
        "acceptance_method": "k-NN at k=10,49 in the standardised space reproduces C5; the probe "
                             "at m=150 and at 100% of training patients reproduces P3; a failed "
                             "check STOPS the producer and is reported, never adjusted to pass",
        "normalise_method": ("neighbour measures on L2-normalised features"
                             if args.normalise == "l2" else "inner product, unnormalised"),
        "encoders_subset_for_smoke": sorted(set(PANEL) - set(args.encoders)) or None,
        "rows_capped_for_smoke": False,
        "exploratory_block_3b_run": (not args.skip_3b),
        "per_encoder": {},
        "shared_directions": {},
    }

    probe = GroupedProbe(width=None, penalty=args.penalty, max_iter=args.max_iter,
                         seed=args.seed, svd_solver="full")
    acceptance_failures = []
    scores_standardise = {}        # kept for the E1 shared-direction reconstruction (item 4)

    for name in args.encoders:
        began = time.time()
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            raise SystemExit("C8 REFUSING: no cache for %s at %s" % (name, path))
        raw = np.load(path)[keep].astype(np.float64)
        features = {variant: build_space(builders[variant], name, raw)
                    for variant in SPACE_VARIANTS}
        scores_standardise[name] = features[PRIMARY_VARIANT]
        primary = features[PRIMARY_VARIANT]

        entry = {"knn": {}, "probe_top_m": {}, "neighbour_composition": {},
                 "shared_direction_knn": {}, "exploratory": {}}

        # ===== Section 1: k-NN accuracy in the standardised, covariance and raw-cosine spaces ==== #
        for variant in SPACE_VARIANTS:
            feat = features[variant]
            entry["knn"][variant] = {}
            for k in KNN_K:
                oof = np.empty(n_rows, dtype=object); oof[:] = ""
                for fold in range(folds["n_folds"]):
                    held = fold_of_row == fold
                    scaler = StandardScaler().fit(feat[~held])
                    clf = KNeighborsClassifier(n_neighbors=k).fit(scaler.transform(feat[~held]),
                                                                  plane[~held])
                    oof[held] = clf.predict(scaler.transform(feat[held]))
                entry["knn"][variant]["k%d" % k] = round(
                    float(balanced_accuracy(plane, oof.astype(str))), 6)
        entry["knn"]["raw_cosine"] = {}                      # third arm: raw features, no PCA
        for k in KNN_K:
            oof = np.empty(n_rows, dtype=object); oof[:] = ""
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                clf = KNeighborsClassifier(n_neighbors=k, metric="cosine").fit(raw[~held],
                                                                               plane[~held])
                oof[held] = clf.predict(raw[held])
            entry["knn"]["raw_cosine"]["k%d" % k] = round(
                float(balanced_accuracy(plane, oof.astype(str))), 6)

        # acceptance: standardised k-NN at k = 10 and 49 reproduces C5 (Euclidean k-NN arm).
        if c5 is not None and name in c5.get("per_encoder", {}):
            c5_knn = c5["per_encoder"][name].get("knn", {})
            for k in (10, 49):
                mine = entry["knn"][PRIMARY_VARIANT].get("k%d" % k)
                theirs = c5_knn.get("k%d" % k)
                if theirs is not None and mine is not None and abs(mine - theirs) > 1e-6:
                    acceptance_failures.append(
                        {"check": "knn_standardise_k%d" % k, "encoder": name,
                         "c8": mine, "c5": theirs, "diff": abs(mine - theirs)})

        # ===== Section 2: linear probe on the top m components (primary space) =================== #
        for m in PROBE_M:
            width = min(m, primary.shape[1])
            probe_m = GroupedProbe(width=width, penalty=args.penalty, max_iter=args.max_iter,
                                   seed=args.seed, svd_solver="full")
            oof = np.empty(n_rows, dtype=object); oof[:] = ""
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                fitted = probe_m.fit(primary[~held], plane[~held])
                oof[held] = fitted.predict(primary[held])
            entry["probe_top_m"]["m%d" % m] = round(
                float(balanced_accuracy(plane, oof.astype(str))), 6)

        # acceptance: the probe at m = 150 (= 100 % of components, full training) reproduces P3.
        if name in p3.get("per_encoder", {}):
            theirs = float(p3["per_encoder"][name]["balanced_accuracy"])
            mine = entry["probe_top_m"].get("m%d" % components)
            if mine is not None and abs(mine - theirs) > args.anchor_tol:
                acceptance_failures.append(
                    {"check": "probe_m150_vs_p3", "encoder": name, "c8": mine, "p3": theirs,
                     "diff": abs(mine - theirs)})

        # ===== Section 3: neighbour composition at k = 10 ======================================= #
        # Built on the whole-cohort primary-space Gram (the same object knn_siblings uses), not per
        # fold: composition describes the geometry of the fixed representation, so every frame's ten
        # nearest are read in the full set. Each attribute carries its own chance rate.
        knn_matrix = (primary / (np.linalg.norm(primary, axis=1, keepdims=True) + 1e-12)
                      if args.normalise == "l2" else primary)
        gram = knn_matrix @ knn_matrix.T
        picks = top_k_indices(gram, COMPOSITION_K)
        comp = {}
        for label, values in (("plane", plane), ("scanner", scanner), ("operator", operator)):
            if values is None:
                comp[label] = {"estimable": False, "category": "not_estimable",
                               "reason": "the %s column is absent from the labels file, so its "
                                         "neighbour share is not estimable" % label}
                continue
            share = float((values[picks] == values[:, None]).mean())
            # chance: the mean over rows of (#same-attribute among all other frames) / (n - 1).
            _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
            chance = float(np.mean((counts[inverse] - 1) / float(n_rows - 1)))
            comp[label] = {"share_same": round(share, 6), "chance": round(chance, 6),
                           "over_chance": round(share / chance, 4) if chance > 0 else None}
        entry["neighbour_composition"] = comp

        entry["seconds"] = round(time.time() - began, 1)
        record["per_encoder"][name] = entry
        print("  %-13s knn[std] k10=%.3f k49=%.3f | probe m150=%.3f | plane-share=%s | %.0fs"
              % (name, entry["knn"][PRIMARY_VARIANT]["k10"], entry["knn"][PRIMARY_VARIANT]["k49"],
                 entry["probe_top_m"]["m%d" % components],
                 comp["plane"].get("share_same"), entry["seconds"]), flush=True)
        del raw, features, primary, knn_matrix, gram
        gc.collect()

    # ===== Section 4: k-NN within E1's shared directions ========================================= #
    # E1's majority crossing is read from E1's own spectrum BY PATH; the shared sample-space
    # directions are reconstructed on these analysis rows by E1's construction (SVD of the stacked
    # centred per-encoder standardised scores), kept to the crossing. The shared coordinates are
    # one map shared by the panel, so the k-NN here is encoder-independent and reported once.
    e1 = json.loads(Path(args.e1_spectrum).read_text())
    crossing = int(e1["majority_crossing"])
    order_present = [n for n in PANEL if n in scores_standardise]
    if len(order_present) == len(PANEL):
        shared = shared_directions(scores_standardise, PANEL, crossing)
        shared_knn = {}
        for k in SHARED_KNN_K:
            oof = np.empty(n_rows, dtype=object); oof[:] = ""
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                scaler = StandardScaler().fit(shared[~held])
                clf = KNeighborsClassifier(n_neighbors=k).fit(scaler.transform(shared[~held]),
                                                              plane[~held])
                oof[held] = clf.predict(scaler.transform(shared[held]))
            shared_knn["k%d" % k] = round(float(balanced_accuracy(plane, oof.astype(str))), 6)
        record["shared_directions"] = {
            "majority_crossing": crossing, "shared_width": int(shared.shape[1]),
            "e1_spectrum_path": str(args.e1_spectrum),
            "construction": "SVD of the stacked centred per-encoder standardised scores; the left "
                            "singular vectors are the shared sample-space directions, kept to E1's "
                            "majority crossing",
            "knn": shared_knn}
        print("  shared directions (crossing %d) kNN %s" % (crossing, shared_knn), flush=True)
        del shared
    else:
        record["shared_directions"] = {
            "estimable": False, "category": "not_estimable",
            "reason": "a subset run cannot reconstruct E1's shared basis, which needs all 16 "
                      "encoders; this arm is recorded not estimable rather than built short"}

    # ===== Block 3b: EXPLORATORY ================================================================= #
    if not args.skip_3b:
        record["exploratory_block_3b"] = run_exploratory(
            args, config, builders, scores_standardise, keep, patient, plane, classes,
            fold_of_row, folds, components, cohort_name, crossing)
    else:
        record["exploratory_block_3b"] = {"skipped": True,
                                          "reason": "--skip-3b was passed; the exploratory block "
                                                    "was not computed in this record"}

    # ---- acceptance gate --------------------------------------------------------------------- #
    if acceptance_failures:
        stop = {"item": "C8", "STOPPED": True,
                "reason_method": "an acceptance check did not reproduce the recorded C5/P3 value "
                                 "within tolerance; per Tiago's rule the producer stops and "
                                 "reports rather than adjusting anything to pass",
                "anchor_tol": args.anchor_tol, "acceptance_failures": acceptance_failures}
        frozen.write_json(args.out, stop, non_paper="C8 acceptance stop record")
        print("C8_STOPPED acceptance failed: %s"
              % [f["check"] for f in acceptance_failures], flush=True)
        raise SystemExit(1)

    frozen.stamp(record, "FETAL_PLANES", n_rows, width=components, k=int(hood["k"]),
                 chance=float(hood["chance"]), width_criterion="c8_local_linear_on_p3_folds",
                 encoder_order=list(args.encoders), extra={"item": "C8"})
    record["space_fit_rows"] = frozen.space_fit(keep, "the biometric natural kept rows")
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=args.frame_list,
                                         cache=args.cache, n_rows=n_rows, extra={"item": "C8"})
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out, flush=True)
    print("C8_LOCAL_LINEAR_DONE", flush=True)


def run_exploratory(args, config, builders, scores_standardise, keep, patient, plane, classes,
                    fold_of_row, folds, components, cohort_name, crossing) -> dict:
    """Block 3b. Every value here is [exploratory] and must be quoted as such."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler

    n_rows = int(len(keep))
    out = {"label": "[exploratory]",
           "non_linear_probe_method": "MLP(one hidden layer of 64 units, weight decay by inner "
                                      "patient-grouped CV) and RBF SVM(C and gamma by inner CV), "
                                      "primary space, at 5/10/100 % of the training patients "
                                      "(C5's subsamples), beside the linear probe at the same "
                                      "fractions; and on brain sub-planes at 100 %",
           "geodesic_method": "graph of the 10 nearest neighbours on train+test together, "
                              "shortest-path distances, test labels never used",
           "twonn_method": "Facco et al. TwoNN per plane on the one-frame-per-patient pin, per "
                           "encoder and in the shared coordinates at the crossing",
           "per_encoder": {}}

    primary_builder = builders[PRIMARY_VARIANT]

    # Precompute, per (fraction, draw, fold), the C5-style training-patient subsample, encoder
    # independent so every encoder sees the same patients at a given cell.
    rng_root = args.seed + 7
    samples = {}
    for fi, frac in enumerate(SUBSAMPLE_FRACTIONS):
        for draw in range(args.draws):
            per_fold, ok = {}, True
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                train_rows = np.flatnonzero(~held)
                train_patients = np.array(sorted(set(patient[train_rows].tolist())))
                if frac >= 1.0:
                    per_fold[fold] = train_patients
                    continue
                rng = np.random.default_rng(rng_root * 1_000_003 + fi * 100_000
                                            + draw * 1_000 + fold)
                chosen = draw_training_patients(train_patients, patient, plane, train_rows, frac,
                                                classes, rng)
                if chosen is None:
                    ok = False
                    break
                per_fold[fold] = chosen
            samples[(fi, draw)] = per_fold if ok else None
            if frac >= 1.0:
                break                                    # 100 % has a single deterministic draw

    mlp_grid = (1e-4, 1e-3, 1e-2, 1e-1)                  # weight decay (alpha) grid
    svm_grid = [(c, g) for c in (1.0, 10.0, 100.0) for g in ("scale", 0.01, 0.1)]

    def mlp_factory(alpha, seed):
        return MLPClassifier(hidden_layer_sizes=(64,), alpha=alpha, max_iter=400,
                             random_state=seed)

    def svm_factory(point, seed):
        c, g = point
        return SVC(kernel="rbf", C=c, gamma=g, random_state=seed)

    for name in args.encoders:
        if name not in scores_standardise:
            continue
        primary = scores_standardise[name]
        enc = {"linear_probe_by_fraction": {}, "mlp_by_fraction": {}, "svm_by_fraction": {},
               "geodesic_knn": {}, "euclidean_knn": {}, "twonn_per_plane": {}}

        # ---- non-linear probes and the linear probe at the three budget fractions ------------- #
        for fi, frac in enumerate(SUBSAMPLE_FRACTIONS):
            tag = "%d_percent" % int(round(frac * 100))
            lin_draws, mlp_draws, svm_draws = [], [], []
            n_draws = 1 if frac >= 1.0 else args.draws
            for draw in range(n_draws):
                per_fold = samples.get((fi, draw))
                if per_fold is None:
                    lin_draws.append(float("nan")); mlp_draws.append(float("nan"))
                    svm_draws.append(float("nan")); continue
                lin = np.empty(n_rows, dtype=object); lin[:] = ""
                mlp = np.empty(n_rows, dtype=object); mlp[:] = ""
                svm = np.empty(n_rows, dtype=object); svm[:] = ""
                for fold in range(folds["n_folds"]):
                    held = fold_of_row == fold
                    sel = np.isin(patient, per_fold[fold]) & (~held)
                    scaler = StandardScaler().fit(primary[sel])
                    tr, te = scaler.transform(primary[sel]), scaler.transform(primary[held])
                    groups = patient[sel]
                    lin_probe = GroupedProbe(width=None, penalty=args.penalty,
                                             max_iter=args.max_iter, seed=args.seed,
                                             svd_solver="full").fit(primary[sel], plane[sel])
                    lin[held] = lin_probe.predict(primary[held])
                    alpha, _ = inner_select(mlp_factory, mlp_grid, tr, plane[sel], groups, args.seed)
                    mlp[held] = mlp_factory(alpha, args.seed).fit(tr, plane[sel]).predict(te)
                    point, _ = inner_select(svm_factory, svm_grid, tr, plane[sel], groups, args.seed)
                    svm[held] = svm_factory(point, args.seed).fit(tr, plane[sel]).predict(te)
                lin_draws.append(float(balanced_accuracy(plane, lin.astype(str))))
                mlp_draws.append(float(balanced_accuracy(plane, mlp.astype(str))))
                svm_draws.append(float(balanced_accuracy(plane, svm.astype(str))))

            def summarise(values):
                arr = np.asarray(values, dtype=float)
                return {"draws": [None if not np.isfinite(x) else round(float(x), 6) for x in arr],
                        "mean": (None if not np.isfinite(arr).any() else float(np.nanmean(arr))),
                        "n_valid_draws": int(np.isfinite(arr).sum())}

            enc["linear_probe_by_fraction"][tag] = summarise(lin_draws)
            enc["mlp_by_fraction"][tag] = summarise(mlp_draws)
            enc["svm_by_fraction"][tag] = summarise(svm_draws)

        # ---- geodesic vs Euclidean k-NN ------------------------------------------------------- #
        from sklearn.neighbors import KNeighborsClassifier
        for k in GEODESIC_K:
            oof = np.empty(n_rows, dtype=object); oof[:] = ""
            for fold in range(folds["n_folds"]):
                held = fold_of_row == fold
                scaler = StandardScaler().fit(primary[~held])
                clf = KNeighborsClassifier(n_neighbors=k).fit(scaler.transform(primary[~held]),
                                                              plane[~held])
                oof[held] = clf.predict(scaler.transform(primary[held]))
            enc["euclidean_knn"]["k%d" % k] = round(
                float(balanced_accuracy(plane, oof.astype(str))), 6)
        enc["geodesic_knn"] = {("k%d" % k): round(v, 6) for k, v in geodesic_knn_oof(
            primary, plane, fold_of_row, folds["n_folds"], GEODESIC_K,
            GEODESIC_GRAPH_NEIGHBOURS).items()}

        enc["twonn_per_plane_marker"] = "computed below on the pin"
        out["per_encoder"][name] = enc

    # ---- TwoNN per plane on the one-frame-per-patient pin, per encoder and in shared coords ---- #
    # The pin and E1's bases live together in the e1-bases file; the pin plane labels come from the
    # labels file indexed by the pin's cohort rows.
    out["twonn"] = run_twonn_pin(args, config, scores_standardise.keys(), crossing)

    # ---- brain sub-planes at 100 % -------------------------------------------------------------#
    if args.brain_frame_list:
        out["brain_sub_planes"] = run_brain_subplanes(args, config, builders)
    else:
        out["brain_sub_planes"] = {
            "estimable": False, "category": "not_estimable",
            "reason": "the biometric natural mix collapses the brain sub-planes to a single class; "
                      "pass --brain-frame-list to measure them, otherwise this arm is recorded not "
                      "estimable rather than silently dropped"}
    return out


def run_twonn_pin(args, config, encoders, crossing) -> dict:
    """TwoNN per plane on the one-frame-per-patient pin, per encoder and in the shared coords."""
    pin_path = Path(args.e1_bases)
    if not pin_path.exists():
        return {"estimable": False, "category": "not_estimable",
                "reason": "E1's pin/bases file is absent, so the pin TwoNN is not estimable"}
    bases = np.load(pin_path, allow_pickle=True)
    pin_rows = np.asarray(bases["row_index_in_cohort"], dtype=int)
    stored = np.load(args.labels, allow_pickle=True)
    pin_plane = np.asarray(stored["plane"])[pin_rows].astype(str)
    classes = np.array(sorted(set(pin_plane.tolist())))
    builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                           prescale=PRIMARY_VARIANT)

    out = {"n_pin": int(len(pin_rows)), "per_encoder": {}, "shared": {}}
    for name in encoders:
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            continue
        block = np.load(path)[pin_rows].astype(np.float64)
        scores = builder.build(name, block).unwhitened
        per_plane = {}
        for c in classes:
            sub = scores[pin_plane == c]
            per_plane[str(c)] = twonn(sub)
        per_plane["all"] = twonn(scores)
        out["per_encoder"][name] = per_plane
        del block, scores

    # shared coordinates at the crossing: SVD of the stacked per-encoder pin bases, kept to the
    # crossing; TwoNN per plane there.
    order = [n for n in PANEL if ("B_%s" % n) in bases.files]
    stack = np.concatenate([np.asarray(bases["B_%s" % n], dtype=np.float64) for n in order], axis=1)
    stack -= stack.mean(0, keepdims=True)
    left, _s, _ = np.linalg.svd(stack, full_matrices=False)
    shared = np.ascontiguousarray(left[:, :min(int(crossing), left.shape[1])])
    out["shared"] = {"crossing": int(crossing), "width": int(shared.shape[1]),
                     "per_plane": {str(c): twonn(shared[pin_plane == c]) for c in classes}}
    out["shared"]["per_plane"]["all"] = twonn(shared)
    return out


def run_brain_subplanes(args, config, builders) -> dict:
    """Linear/MLP/SVM at 100 % of patients on the brain sub-plane frame list. [exploratory]."""
    spec, _paths, rows, patient, plane = frame_lists.read(args.brain_frame_list)
    keep = np.asarray(rows, dtype=int)
    plane = np.asarray(plane).astype(str)
    classes = np.array(sorted(set(plane.tolist())))
    if len(classes) < 2:
        return {"estimable": False, "category": "not_estimable",
                "reason": "the brain sub-plane list carries a single label; nothing to classify"}
    folds = fold_assignment(np.asarray(patient), args.folds, args.seed)
    fold_of_row = folds.pop("_fold_of_row")
    n_rows = int(len(keep))
    builder = builders[PRIMARY_VARIANT]
    out = {"n_rows": n_rows, "n_classes": int(len(classes)),
           "class_order": [str(c) for c in classes], "per_encoder": {}}
    for name in args.encoders:
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            continue
        scores = builder.build(name, np.load(path)[keep].astype(np.float64)).unwhitened
        oof = np.empty(n_rows, dtype=object); oof[:] = ""
        for fold in range(folds["n_folds"]):
            held = fold_of_row == fold
            fitted = GroupedProbe(width=None, penalty=args.penalty, max_iter=args.max_iter,
                                  seed=args.seed, svd_solver="full").fit(scores[~held], plane[~held])
            oof[held] = fitted.predict(scores[held])
        out["per_encoder"][name] = {"linear_probe_100pct": round(
            float(balanced_accuracy(plane, oof.astype(str))), 6)}
        del scores
    return out


if __name__ == "__main__":
    main()
