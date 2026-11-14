#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""space_study: an INTERNAL representation-similarity study across three spaces (NOT a paper table).

Phase-2 producer for the MIDL 2027 representation-similarity work, on the biometric natural mix
(FP_BIOMETRIC_natural, 4,632 frames). It compares the panel's agreement across THREE spaces and
assembles one internal table. It reads records that already hold a quantity (E2 for the
standardise 120-pair means, C5/C8 for the per-encoder k-NN accuracy, E1 for the direction-1 excess
and the crossing-with-margin) and computes ONLY what is missing.

The three spaces, read through `space_store` where a PCA fit exists and built from the cache block
where it does not:

  standardise  primary: centre, scale by the per-feature std, 150 PCA components, unwhitened.
  covariance   centre only, 150 PCA components, unwhitened.
  raw-feature  no PCA at all; the neighbour measures use the COSINE geometry (L2-normalise then
               inner product), and CKA and Procrustes run on the raw block directly.

What the table carries, per space:
  * the 120-pair mean of debiased CKA, Procrustes, mutual k-NN and CKNNA, each with a
    frozen.encoder_bootstrap 95% interval;
  * the Spearman rho of the 120 pair values between each TWO spaces, per measure;
  * the change in each measure between spaces, flagged global (CKA, Procrustes) vs local
    (mutual k-NN, CKNNA);
  * k-NN accuracy at k = 10 and 49 per encoder, read from C5/C8;
  * E1's direction-1 excess and crossing-with-margin, read from the E1 records;
  * the top-component variance share and the participation ratio per encoder;
  * each encoder's mean agreement with the other 15, per space, and its rank change vs standardise.
And, for four scatter panels (one measure each): the per-pair standardise-vs-covariance values, one
point per pair, with the MOFO pairs flagged.

ACCEPTANCE (wiring-only trial does not run it): in the standardise space the 120-pair means
reproduce E2's means and the per-encoder k-NN accuracies reproduce C5's EXACTLY. CKA is computed
through cka_fast.debiased_cka_features, which verify_cka_fast.py pins to the library estimator to
float64, so the standardise CKA mean reproduces E2's to the route tolerance (< 1e-9) rather than
bit-for-bit; Procrustes, mutual k-NN and CKNNA reproduce E2 exactly because the callables and the
default --normalise l2 are the same; the k-NN accuracies are READ from C5, so they are exact by
construction.

CPU only, offline, deterministic: stable argsort everywhere, fixed seeds, no randomised solver.
Mirrors space_compare.py, e2_agreement.py (measure callables and the l2 decision) and space_store.py.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import frozen
import cka_fast
import pair_sets
import space_store
from reference_metrics import AlignmentMetrics
from procrustes_calibrated import procrustes_similarity
from scipy.stats import spearmanr

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

MEASURES = ("debiased_cka", "procrustes", "mutual_knn", "cknna")
NEIGHBOUR_MEASURES = ("mutual_knn", "cknna")
GLOBAL_MEASURES = ("debiased_cka", "procrustes")
LOCAL_MEASURES = ("mutual_knn", "cknna")
SPACES = ("standardise", "covariance", "raw_feature")
PCA_VARIANTS = {"standardise": "standardise", "covariance": "covariance"}


def _l2(matrix: np.ndarray, normalise: str) -> np.ndarray:
    """L2-normalise each row, the cosine preprocessing E2 uses for the neighbour measures."""
    if normalise != "l2":
        return matrix
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)


def measures(left: np.ndarray, right: np.ndarray, k: int, normalise: str) -> dict:
    """The four measures for one pair. Mirrors e2_agreement.measure_functions: CKA and Procrustes
    on the features as given; the neighbour measures on the l2 (cosine) preprocessing by default."""
    left_n = _l2(left, normalise)
    right_n = _l2(right, normalise)
    tensor_a = torch.from_numpy(np.ascontiguousarray(left_n))
    tensor_b = torch.from_numpy(np.ascontiguousarray(right_n))
    cknna = (float("nan") if int(k) < int(frozen.K_MIN.get("cknna", 2))
             else float(AlignmentMetrics.cknna(tensor_a, tensor_b, topk=k)))
    # Procrustes is undefined across unequal widths. In the PCA spaces every encoder is projected
    # to the shared 150 components, so widths match; in the raw-feature space the native widths
    # differ per encoder, so the measure is NOT ESTIMABLE there and is NaN (the write gate nulls it
    # with its reason), exactly as for a below-minimum CKNNA.
    procrustes = (float(procrustes_similarity(left, right))
                  if left.shape[1] == right.shape[1] else float("nan"))
    return {"debiased_cka": float(cka_fast.debiased_cka_features(left, right)),
            "procrustes": procrustes,
            "mutual_knn": float(AlignmentMetrics.mutual_knn(tensor_a, tensor_b, topk=k)),
            "cknna": cknna}


def pair_values(features: dict, order, pairs, k: int, normalise: str) -> dict:
    """Every measure's value on every pair, keyed `a|b`, in a stable pair order."""
    out = {measure: {} for measure in MEASURES}
    for a, b in pairs:
        values = measures(features[a], features[b], k, normalise)
        for measure in MEASURES:
            out[measure]["%s|%s" % (a, b)] = values[measure]
    return out


def space_features(space: str, label: str, order, rows, cache: Path, expect_sha: str) -> dict:
    """The per-encoder feature block for one space.

    standardise / covariance come from the saved PCA space via space_store (its row digest is
    checked). raw_feature has no PCA: the cache block on the frame set's own rows is returned, which
    is what the cosine neighbour geometry and the raw-feature CKA/Procrustes consume.
    """
    if space in PCA_VARIANTS:
        loaded = space_store.load(label, PCA_VARIANTS[space], expect_rows_sha256=expect_sha)
        return {name: np.asarray(loaded["scores"][name], dtype=np.float64) for name in order}
    out = {}
    for name in order:
        block = np.load(Path(cache) / ("E_%s.npy" % name))[rows].astype(np.float64)
        out[name] = np.ascontiguousarray(block)
    return out


def means_and_intervals(pv: dict, order, pairs, seed: int, draws: int, k: int, chance) -> dict:
    """Per measure: the mean over the given pairs and a frozen encoder-bootstrap 95% interval."""
    out = {}
    pair_list = [tuple(p) for p in pairs]
    for measure in MEASURES:
        values = np.asarray([pv[measure]["%s|%s" % (a, b)] for a, b in pair_list], dtype=float)
        interval = frozen.encoder_bootstrap(pair_list, values, encoders=list(order),
                                            draws=draws, seed=seed)
        cell = {"mean": float(np.nanmean(values)), "n_pairs": len(pair_list),
                "encoder_interval": interval["interval"], "encoder_interval_full": interval,
                "k": int(k), "chance_level": (float(chance) if chance is not None else None)}
        if measure in NEIGHBOUR_MEASURES and chance:
            cell["enrichment_over_chance"] = float(cell["mean"] / float(chance))
        out[measure] = cell
    return out


def spearman_between(pv_a: dict, pv_b: dict, pairs) -> dict:
    """Spearman rho of the per-pair values between two spaces, per measure, finite-aligned."""
    out = {}
    pair_list = [tuple(p) for p in pairs]
    for measure in MEASURES:
        va = np.asarray([pv_a[measure]["%s|%s" % (a, b)] for a, b in pair_list], dtype=float)
        vb = np.asarray([pv_b[measure]["%s|%s" % (a, b)] for a, b in pair_list], dtype=float)
        finite = np.isfinite(va) & np.isfinite(vb)
        rho = float(spearmanr(va[finite], vb[finite])[0]) if finite.sum() > 2 else float("nan")
        out[measure] = {"spearman_rho": rho, "n_pairs_finite": int(finite.sum())}
    return out


def mean_agreement(pv: dict, order) -> dict:
    """Per measure: each encoder's mean agreement with the other encoders, and its rank (1 = top).

    Stable: ties are ordered by the panel position so the rank is reproducible.
    """
    out = {}
    for measure in MEASURES:
        per_encoder = {}
        for name in order:
            vals = [value for key, value in pv[measure].items()
                    if name in key.split("|") and np.isfinite(value)]
            per_encoder[name] = float(np.mean(vals)) if vals else float("nan")
        ranking = sorted(order, key=lambda nm: (-(per_encoder[nm] if np.isfinite(per_encoder[nm])
                                                 else -np.inf), list(order).index(nm)))
        rank = {name: ranking.index(name) + 1 for name in order}
        out[measure] = {name: {"mean_agreement": per_encoder[name], "rank": rank[name]}
                        for name in order}
    return out


def geometry(space: str, label: str, order, features: dict, expect_sha: str) -> dict:
    """Top-component variance share and participation ratio per encoder, per space.

    standardise / covariance read the saved component variance shares. raw_feature has no PCA, so
    the spectrum is taken from an exact SVD of the centred raw block; the same two quantities are
    reported from it so the row is comparable across spaces.
    """
    out = {}
    if space in PCA_VARIANTS:
        loaded = space_store.load(label, PCA_VARIANTS[space], expect_rows_sha256=expect_sha)
        for name in order:
            shares = np.asarray(loaded["variance_share"][name], dtype=np.float64)
            total = float(shares.sum())
            out[name] = {"top_component_share": float(shares[0] / total) if total > 0 else None,
                         "participation_ratio": space_store.participation_ratio(shares)
                         if total > 0 else None}
        return out
    for name in order:
        block = features[name]
        centred = block - block.mean(axis=0, keepdims=True)
        singular = np.linalg.svd(centred, full_matrices=False, compute_uv=False)
        eigen = np.square(np.asarray(singular, dtype=np.float64))
        total = float(eigen.sum())
        out[name] = {"top_component_share": float(eigen[0] / total) if total > 0 else None,
                     "participation_ratio": space_store.participation_ratio(eigen)
                     if total > 0 else None}
    return out


def read_record(path):
    text = Path(path)
    return json.loads(text.read_text()) if text.exists() else None


def knn_accuracy(record, order) -> dict:
    """k-NN accuracy at k = 10 and 49 per encoder, read from the C5/C8 record (never recomputed)."""
    if not record:
        return {"status": "not available", "per_encoder": {}}
    per = record.get("per_encoder", {})
    out = {}
    for name in order:
        knn = (per.get(name) or {}).get("knn", {})
        out[name] = {"k10": knn.get("k10"), "k49": knn.get("k49")}
    return {"status": "read", "knn_k": record.get("knn_k"),
            "space_variant": record.get("space_variant"), "per_encoder": out}


def e1_excess_crossing(record) -> dict:
    """E1's direction-1 excess and crossing-with-margin, read from an E1 record."""
    if not record:
        return {"status": "not available"}
    return {"status": "read",
            "excess_direction_1": record.get("excess_direction_1"),
            "majority_crossing": record.get("majority_crossing"),
            "crossing_margin": record.get("crossing_margin")}


def build_args():
    ap = argparse.ArgumentParser(description="space_study: internal three-space similarity study")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"))
    ap.add_argument("--label", default="FP_BIOMETRIC_natural",
                    help="the space_store label for the saved PCA spaces")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext_v1repro"),
                    help="embedding cache the raw-feature space reads; the trial cache by default")
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="l2 (cosine) preprocessing for mutual_knn and cknna only (decision A); "
                         "CKA and Procrustes are unaffected either way")
    ap.add_argument("--encoders", default=None,
                    help="comma-separated subset for a WIRING slice only (e.g. FetalCLIP,DINOv2); "
                         "the full run uses the 16-encoder panel and pair_sets")
    ap.add_argument("--e2", default=str(S / "results_biometric_v1" / "e2_FP_BIOMETRIC_natural.json"),
                    help="E2 record: the standardise 120-pair means to reproduce")
    ap.add_argument("--knn-record",
                    default=str(S / "results_biometric_v1" / "c5_fewshot.json"),
                    help="C5/C8 record holding per-encoder k-NN accuracy at k=10 and 49")
    ap.add_argument("--e1-standardise",
                    default=str(S / "results_biometric_v1" / "e1_FP_BIOMETRIC_natural.json"))
    ap.add_argument("--e1-covariance",
                    default=str(S / "results_biometric_v1" / "e1_cov_natural.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder-replicates", type=int, default=2000)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = build_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    import frame_lists
    spec, _paths, rows, _patient, _plane = frame_lists.read(args.frame_list)
    rows = np.asarray(rows, dtype=int)
    expect_sha = space_store.rows_digest(rows)
    cohort_name = frozen.cohort_of(args.frame_list)

    panel = list(pair_sets.PANEL)
    slice_mode = bool(args.encoders)
    if slice_mode:
        panel = [name.strip() for name in args.encoders.split(",") if name.strip()]
        pairs_all = [tuple(p) for p in itertools.combinations(panel, 2)]
        pair_sets_used = {"all": pairs_all}
    else:
        if panel != list(pair_sets.PANEL):
            raise SystemExit("REFUSING: the panel does not match pair_sets.PANEL")
        pairs_all = [tuple(p) for p in pair_sets.all_120()]
        pair_sets_used = {"all_120": pairs_all,
                          "without_lineage_117": [tuple(p) for p in pair_sets.without_lineage_117()],
                          "lineage_measured_3": [tuple(p) for p in pair_sets.lineage()]}

    n_rows = int(len(rows))
    hood = frozen.neighbourhood(n_rows, "mutual_knn")
    k, chance = int(hood["k"]), float(hood["chance"])

    print("SPACE_STUDY CONFIGURATION", flush=True)
    print("  cohort %s | rows %d | k %d | chance %.6f | normalise %s%s"
          % (cohort_name, n_rows, k, chance, args.normalise,
             "  [SLICE %s]" % ",".join(panel) if slice_mode else ""), flush=True)

    # --- per space: features, per-pair values, means + encoder intervals, mean agreement ---
    per_space_values = {}
    per_space = {}
    agreement = {}
    geom = {}
    for space in SPACES:
        features = space_features(space, args.label, panel, rows, Path(args.cache), expect_sha)
        pv = pair_values(features, panel, pairs_all, k, args.normalise)
        per_space_values[space] = pv
        space_block = {"measures": {}}
        for set_label, pairs in pair_sets_used.items():
            space_block["measures"][set_label] = means_and_intervals(
                pv, panel, pairs, args.seed, args.encoder_replicates, k, chance)
        agreement[space] = mean_agreement(pv, panel)
        geom[space] = geometry(space, args.label, panel, features, expect_sha)
        per_space[space] = space_block
        head = space_block["measures"][list(pair_sets_used)[0]]
        print("  %-12s cka %.5f  proc %.5f  mknn %.5f  cknna %.5f"
              % (space, head["debiased_cka"]["mean"], head["procrustes"]["mean"],
                 head["mutual_knn"]["mean"], head["cknna"]["mean"]), flush=True)
        del features

    # --- Spearman rho between each two spaces, per measure (on all pairs) ---
    spearman = {}
    for left, right in itertools.combinations(SPACES, 2):
        spearman["%s__%s" % (left, right)] = spearman_between(
            per_space_values[left], per_space_values[right], pairs_all)

    # --- change in each measure between spaces, global vs local ---
    first_set = list(pair_sets_used)[0]
    change = {}
    for measure in MEASURES:
        space_means = {space: per_space[space]["measures"][first_set][measure]["mean"]
                       for space in SPACES}
        deltas = {"%s_minus_%s" % (left, right): float(space_means[left] - space_means[right])
                  for left, right in itertools.combinations(SPACES, 2)}
        change[measure] = {"space_means": space_means, "deltas_between_spaces": deltas,
                           "scope": "global" if measure in GLOBAL_MEASURES else "local"}

    # --- rank change of each encoder's mean agreement, standardise as reference ---
    rank_change = {}
    for measure in MEASURES:
        reference = agreement["standardise"][measure]
        rank_change[measure] = {}
        for space in SPACES:
            if space == "standardise":
                continue
            rank_change[measure][space] = {
                name: int(agreement[space][measure][name]["rank"] - reference[name]["rank"])
                for name in panel}

    # --- scatter panels: per-pair standardise vs covariance, MOFO pairs flagged ---
    scatter = {}
    for measure in MEASURES:
        points = []
        for a, b in pairs_all:
            key = "%s|%s" % (a, b)
            points.append({"pair": key,
                           "standardise": per_space_values["standardise"][measure][key],
                           "covariance": per_space_values["covariance"][measure][key],
                           "involves_mofo": bool("MOFO" in (a, b))})
        scatter[measure] = points

    # --- read-only records: k-NN accuracy (C5/C8) and E1 excess/crossing per space ---
    knn = knn_accuracy(read_record(args.knn_record), panel)
    e1 = {"standardise": e1_excess_crossing(read_record(args.e1_standardise)),
          "covariance": e1_excess_crossing(read_record(args.e1_covariance)),
          "raw_feature": {"status": "not available",
                          "reason": "no E1 fit exists for the raw-feature space"}}

    # --- acceptance against E2 (standardise 120-pair means) ---
    e2 = read_record(args.e2)
    acceptance = {"checked": bool(e2) and not slice_mode, "per_measure": {}}
    if e2 and not slice_mode:
        for measure in MEASURES:
            ours = per_space["standardise"]["measures"]["all_120"][measure]["mean"]
            theirs = ((e2.get("measures", {}).get(measure, {}).get("means", {})
                       .get("all_120", {})).get("mean"))
            tolerance = 1e-9 if measure == "debiased_cka" else 1e-12
            difference = abs(float(theirs) - float(ours)) if theirs is not None else None
            acceptance["per_measure"][measure] = {
                "ours": float(ours), "e2": theirs,
                "abs_difference": difference, "tolerance": tolerance,
                "agrees": bool(difference is not None and difference < tolerance)}

    record = {
        "item": "space_study three-space similarity",
        "cohort": cohort_name, "n_rows": n_rows, "k": k, "chance_level": chance,
        "spaces": list(SPACES),
        "space_definition": "standardise/covariance are the saved 150-component PCA spaces; "
                            "raw_feature is the cache block with no PCA and cosine neighbours",
        "normalise_method": ("mutual_knn and cknna on L2-normalised (cosine) features; CKA and "
                             "Procrustes unaffected" if args.normalise == "l2"
                             else "inner product, unnormalised"),
        "raw_feature_procrustes_method": "Procrustes is undefined across the raw space's unequal "
                                         "native widths, so it is not estimable there and is null; "
                                         "CKA and the neighbour measures are defined across widths",
        "slice_mode": slice_mode,
        "panel": panel,
        "per_space": per_space,
        "spearman_between_spaces": spearman,
        "change_between_spaces": change,
        "mean_agreement_per_space": agreement,
        "rank_change_vs_standardise": rank_change,
        "geometry_per_space": geom,
        "knn_accuracy_k10_k49": knn,
        "e1_excess_crossing_per_space": e1,
        "scatter_panels_standardise_vs_covariance": scatter,
        "acceptance_vs_e2_means": acceptance,
        "added": "9 Nov 2026",
    }
    frozen.stamp(record, cohort_name, n_rows, width=int(frozen.axis("analysis_space", "components")),
                 k=k, chance=chance, width_criterion="analysis_space_components",
                 encoder_order=panel, extra={"item": "space_study"})
    record["realised"] = frozen.realised(cohort=cohort_name, frame_list=args.frame_list,
                                         cache=args.cache, n_rows=n_rows,
                                         extra={"item": "space_study"})
    frozen.write_json(args.out, record,
                      non_paper="internal space study, not a paper table")
    print("SPACE_STUDY_DONE", flush=True)


if __name__ == "__main__":
    main()
