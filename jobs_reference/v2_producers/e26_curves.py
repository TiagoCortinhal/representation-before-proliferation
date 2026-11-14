#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E26-curves [exploratory]: how plane/acquisition structure accrues with shared-subspace size.

Phase-2 producer, written after E26 and E27-pooled have reported, on the biometric natural mix
(FP_BIOMETRIC_natural) and the one-frame-per-patient pin (FETAL_PLANES_biometric). It answers one
shape question: as the number of SHARED directions grows, how fast does the decodable acquisition
structure appear, and against what nulls and ceiling?

Conventions MIRRORED, never reimplemented:
  * frozen.write_check / stamp / write_json / realised / neighbourhood  (the stamp and hygiene path)
  * frame_lists.read                                                    (frame set -> rows/patient/plane)
  * the saved space npz (space_store layout: B_<Enc> orthonormal bases)  (the fit, never rebuilt here)
  * probe_pass.fold_assignment + GroupedProbe/balanced_accuracy          (P3's patient-grouped probe)
  * pair_sets.PANEL                                                      (the 16-encoder panel)
  * the consensus shared frame U = top eigenvectors of M = sum_i B_i B_i^T, d = E1's crossing
    (e26_shared_content.py)

Five products, each [exploratory]:

 1. SIZE CURVES. Plane balanced accuracy from the first m shared directions, m in
    {1,2,5,10,20,crossing,50,150}, beside four comparisons at every size:
      (a) 20 random m-dimensional subspaces (rank-matched null);
      (b) each encoder's COMPLEMENT of size m -- directions orthogonal to the shared subspace in
          its own 150 components, ordered by residual variance;
      (c) the raw image's top m components (the pixel reference space);
      (d) the full 150-component space (ceiling). Acceptance: at m=150 the full space reproduces P3.
    The same curves for scanner and operator accuracy WITHIN each plane, and for brain sub-plane
    accuracy on brain frames.

 2. LEAVE-ONE-ENCODER-OUT. E1/GCCA refit without each of the 16 encoders in turn (treated
    identically): the principal angles to the full fit and the plane-accuracy size curve.

 3. INTRINSIC DIMENSION. TwoNN on the shared coordinates at the crossing, beside each encoder's
    150-component space and the raw image. Interpretable on the one-frame-per-patient pin only.

 4. MAP FAITHFULNESS. Trustworthiness and continuity at k in {7,49}, against a shuffled null, for
    every per-frame map produced by E27-pooled (coords2d per draw) and S4 (coords_* / scatter).

Deterministic throughout: stable argsort, seeded Gaussian subspaces, GroupKFold through P3's own
fold assignment. CPU only.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

import frozen
import frame_lists
from pair_sets import PANEL
from probe_pass import fold_assignment
from representation_analysis.config import Config
from representation_analysis.probing import GroupedProbe, balanced_accuracy
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

SIZES = (1, 2, 5, 10, 20, 50, 150)       # the crossing is inserted at runtime
SIDE = 64                                # 64 x 64 greyscale pixel reference, as e21_pixel_reference


# ------------------------------------------------------------------------------------------------
# The probe. P3's folds, P3's GroupedProbe, used exactly as e26_shared_content does.
# ------------------------------------------------------------------------------------------------
def oof_decode(features, labels, fold_of_row, n_folds, penalty=0.1, max_iter=2000, seed=0):
    """Out-of-fold balanced accuracy with P3's grouped probe. labels are decoded as strings."""
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return float("nan")
    probe = GroupedProbe(width=None, penalty=penalty, max_iter=max_iter, seed=seed,
                         svd_solver="full")
    pred = np.empty(len(labels), dtype=object)
    for fold in range(n_folds):
        held = fold_of_row == fold
        if held.all() or (~held).all():
            pred[held] = labels[held]
            continue
        pred[held] = probe.fit(features[~held], labels[~held]).predict(features[held])
    return float(balanced_accuracy(labels.astype(str), pred.astype(str)))


def grouped_folds(patient, seed):
    """P3's fold assignment on a (sub)set of rows, returning (fold_of_row, n_folds)."""
    folds = fold_assignment(np.asarray(patient), 5, seed)
    fold_of_row = folds.pop("_fold_of_row")
    return fold_of_row, int(folds["n_folds"])


# ------------------------------------------------------------------------------------------------
# The shared frame directions. One consensus coordinate system, as e26_shared_content.py.
# ------------------------------------------------------------------------------------------------
def shared_directions(bases):
    """Ordered eigenvectors of M = sum_i B_i B_i^T (n x n); column j is shared direction j+1."""
    n = bases[0].shape[0]
    M = np.zeros((n, n), dtype=np.float64)
    for basis in bases:
        M += basis @ basis.T
    vals, vecs = np.linalg.eigh((M + M.T) / 2.0)
    order = np.argsort(vals)[::-1]
    return np.ascontiguousarray(vecs[:, order]), np.ascontiguousarray(vals[order])


def random_subspaces(n, m, count, seed):
    """`count` orthonormal n x m frame subspaces from a seeded Gaussian (rank-matched null)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        Q, _r = np.linalg.qr(rng.standard_normal((n, m)))
        out.append(np.ascontiguousarray(Q[:, :m]))
    return out


def complement_directions(features, shared_feature_basis):
    """Directions of `features` orthogonal to the shared subspace, ordered by residual variance.

    shared_feature_basis is the shared subspace expressed in this encoder's 150 feature axes
    (orthonormal). The residual features are F - F W W^T; its own principal axes, in variance
    order, are the complement directions. Returns a width x r orthonormal matrix with r = the
    residual rank.
    """
    W = shared_feature_basis
    residual = features - (features @ W) @ W.T
    # principal axes of the residual, exact SVD, variance-ordered
    _u, _s, vt = np.linalg.svd(residual - residual.mean(0, keepdims=True), full_matrices=False)
    comp = vt.T
    # keep only directions genuinely outside the shared span
    keep = np.linalg.norm(comp - W @ (W.T @ comp), axis=0) > 1e-8
    return np.ascontiguousarray(comp[:, keep])


def feature_shared_basis(features, U_d):
    """The shared subspace in this encoder's feature axes: orthonormal(F^T U_d). As e26_v2."""
    W, _r = np.linalg.qr(features.T @ U_d)
    return np.ascontiguousarray(W[:, :U_d.shape[1]])


# ------------------------------------------------------------------------------------------------
# Principal angles and TwoNN intrinsic dimension.
# ------------------------------------------------------------------------------------------------
def principal_angles_deg(A, B):
    """Principal angles (degrees) between the column spans of orthonormal A and B."""
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return [float(np.degrees(np.arccos(float(np.clip(v, -1.0, 1.0))))) for v in s]


def twonn_dimension(X, discard_fraction=0.1, seed=0):
    """TwoNN intrinsic dimension (Facco et al. 2017), the straight-line fit on the ratio CDF.

    mu_i = r2_i / r1_i, the ratio of the second to first nearest-neighbour distances. With the
    empirical CDF F(mu), d is the slope of -log(1 - F) against log(mu), fitted through the origin
    after discarding the largest `discard_fraction` of mu as the paper prescribes.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if n < 10:
        return {"intrinsic_dimension": float("nan"), "n": int(n), "method": "TwoNN",
                "note": "too few rows for a stable fit"}
    # two nearest non-self distances per row
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=3).fit(X)
    dist, _idx = nn.kneighbors(X)
    r1 = dist[:, 1]
    r2 = dist[:, 2]
    good = r1 > 0
    mu = np.sort(r2[good] / r1[good])
    m = len(mu)
    keep = int(np.floor(m * (1.0 - discard_fraction)))
    mu = mu[:keep]
    Femp = (np.arange(1, keep + 1)) / float(m)
    x = np.log(mu)
    y = -np.log(1.0 - Femp)
    d = float(np.sum(x * y) / np.sum(x * x))     # slope through origin
    return {"intrinsic_dimension": d, "n": int(n), "n_used": int(keep),
            "discard_fraction": float(discard_fraction), "method": "TwoNN (Facco et al. 2017)"}


# ------------------------------------------------------------------------------------------------
# Trustworthiness and continuity of a 2-D map against its high-dimensional source.
# ------------------------------------------------------------------------------------------------
def _rank_of_neighbours(dist):
    """order[i] = rows sorted by distance from i (self first); rank[i, j] = that ordering's rank."""
    order = np.argsort(dist, axis=1, kind="stable")
    rank = np.empty_like(order)
    rows = np.arange(dist.shape[0])[:, None]
    rank[rows, order] = np.arange(dist.shape[1])[None, :]
    return order, rank


def _trust(order_src, rank_dst, k):
    """One directed rank-preservation score (trustworthiness when src=low, dst=high)."""
    n = order_src.shape[0]
    if k >= n - 1:
        return float("nan")
    total = 0.0
    for i in range(n):
        for j in order_src[i, 1:k + 1]:
            r = rank_dst[i, j]
            if r > k:
                total += (r - k)
    norm = 2.0 / (n * k * (2 * n - 3 * k - 1))
    return float(1.0 - norm * total)


def trust_continuity(dist_high, dist_low, k):
    """Trustworthiness and continuity at neighbourhood size k from two distance matrices."""
    order_low, rank_low = _rank_of_neighbours(dist_low)
    order_high, rank_high = _rank_of_neighbours(dist_high)
    return {"trustworthiness": _trust(order_low, rank_high, k),
            "continuity": _trust(order_high, rank_low, k)}


def _euclidean(X):
    from sklearn.metrics import pairwise_distances
    return pairwise_distances(np.asarray(X, dtype=np.float64), metric="euclidean")


# ------------------------------------------------------------------------------------------------
# Loading the frame set and its labels. The pin is the saved space's own rows; the natural mix
# comes from its frame list, exactly as e26_v2/e26_shared_content select rows.
# ------------------------------------------------------------------------------------------------
def load_rows(space_npz, frame_list, labels_path):
    store = np.load(space_npz, allow_pickle=True)
    order = [str(x) for x in store["encoder_order"]]
    stored = np.load(labels_path, allow_pickle=True)
    if frame_list:
        _s, _p, rows, patient, plane = frame_lists.read(frame_list)
        keep = np.asarray(rows, dtype=int)
        patient = np.asarray(patient)
        plane = np.array([str(int(c)) for c in np.asarray(plane)])
    else:
        keep = np.asarray(store["rows"], dtype=int)
        patient = np.asarray(stored["patient"])[keep]
        plane = np.array([str(int(c)) for c in np.asarray(stored["plane"])[keep]])
    scanner = np.asarray(stored["machine"])[keep].astype(int).astype(str)
    operator = np.asarray(stored["operator"])[keep].astype(int).astype(str)
    brain = np.asarray(stored["brain"])[keep].astype(int)       # -1 where not a brain frame
    bases = {nm: np.asarray(store["B_%s" % nm], dtype=np.float64) for nm in order}
    return {"keep": keep, "patient": patient, "plane": plane, "scanner": scanner,
            "operator": operator, "brain": brain, "order": order, "bases": bases}


def build_features(cache, keep, panel):
    """Per-encoder 150 unwhitened components, built through ReleaseSpace (the only route)."""
    config = Config()
    config.apply_threads()
    builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                           prescale="standardise")
    feats = {}
    for name in panel:
        block = np.load(Path(cache) / ("E_%s.npy" % name))[keep].astype(np.float64)
        feats[name] = builder.build(name, block).unwhitened
        del block
        gc.collect()
    return feats


def pixel_view(frame_list, masks, listing, cache, keep_len):
    """The raw-image reference space: 64x64 greyscale -> 150 components, as e21_pixel_reference."""
    from representation_analysis.config import Config as _Config
    from representation_analysis.data import FrameSource
    from representation_analysis.pixels import detector_transform, pixel_matrices
    config = _Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                           prescale="standardise")
    spec, paths, rows, patient, plane = frame_lists.read(frame_list)
    cohort_name = frozen.cohort_of(frame_list)
    store = source.masks(Path(masks), cohort_name)
    index_of = source.frame_index(listing, cohort_name)
    prepare = detector_transform(store, index_of, "no-text")
    flat = pixel_matrices([str(p) for p in paths], [SIDE], prepare=prepare)[SIDE]
    view = builder.build("pixels", flat).unwhitened
    if len(view) != keep_len:
        raise SystemExit("REFUSING: pixel view has %d rows, the frame set keeps %d" %
                         (len(view), keep_len))
    return view


# ------------------------------------------------------------------------------------------------
# One size curve for one (feature source, label) decoding target.
# ------------------------------------------------------------------------------------------------
def size_curve_shared(U, labels, fold_of_row, nf, sizes, seed):
    return {m: oof_decode(U[:, :m], labels, fold_of_row, nf, seed=seed) for m in sizes}


def size_curve_random(n, labels, fold_of_row, nf, sizes, count, seed, sub_idx=None):
    out = {}
    for m in sizes:
        subs = random_subspaces(n, m, count, seed + m)
        accs = [oof_decode((Q if sub_idx is None else Q[sub_idx]), labels, fold_of_row, nf,
                           seed=seed) for Q in subs]
        out[m] = {"mean": float(np.mean(accs)), "p95": float(np.percentile(accs, 95)),
                  "min": float(np.min(accs))}
    return out


def size_curve_complement(features, comp, labels, fold_of_row, nf, sizes, seed, sub_idx=None):
    out = {}
    r = comp.shape[1]
    for m in sizes:
        mm = min(m, r)
        C = comp[:, :mm]
        proj = features @ C @ C.T
        if sub_idx is not None:
            proj = proj[sub_idx]
        out[m] = {"acc": oof_decode(proj, labels, fold_of_row, nf, seed=seed),
                  "size_used": int(mm), "capped": bool(mm < m)}
    return out


def size_curve_components(view, labels, fold_of_row, nf, sizes, seed, sub_idx=None):
    out = {}
    for m in sizes:
        mm = min(m, view.shape[1])
        block = view[:, :mm]
        if sub_idx is not None:
            block = block[sub_idx]
        out[m] = {"acc": oof_decode(block, labels, fold_of_row, nf, seed=seed),
                  "size_used": int(mm), "capped": bool(mm < view.shape[1] and mm < m)}
    return out


# ------------------------------------------------------------------------------------------------
def build_args():
    ap = argparse.ArgumentParser(
        description="E26-curves [exploratory]: shared-subspace size curves, leave-one-encoder-out, "
                    "TwoNN intrinsic dimension, and map trustworthiness/continuity.")
    ap.add_argument("--label", default="natural", choices=("natural", "pin"),
                    help="natural = FP_BIOMETRIC_natural mix; pin = the one-frame-per-patient pin")
    ap.add_argument("--space", required=True, help="saved space npz with B_<Enc> bases")
    ap.add_argument("--e1", required=True, help="E1 json carrying majority_crossing")
    ap.add_argument("--frame-list", default=None,
                    help="rows/patient/plane for the natural mix; omit for the pin (space rows)")
    ap.add_argument("--p3", default=None, help="P3 json, for the m=150 full-space acceptance check")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext_v1repro"),
                    help="encoder cache (the trial cache by default)")
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"))
    # the raw-image reference (comparison c); skipped if its inputs are not supplied
    ap.add_argument("--masks", default=None, help="mask store for the pixel reference space")
    ap.add_argument("--listing", default=None, help="frame listing for the pixel reference space")
    # map faithfulness (product 4)
    ap.add_argument("--maps", nargs="*", default=None,
                    help="per-frame map npz files from E27-pooled (coords2d) and S4 (coords_*)")
    ap.add_argument("--map-null", type=int, default=20, help="shuffled-null draws for T and C")
    ap.add_argument("--tc-k", type=int, nargs="*", default=[7, 49])
    # curve knobs
    ap.add_argument("--random", type=int, default=20, help="random subspaces per size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--stages", nargs="*",
                    default=["curves", "loo", "twonn", "maps"],
                    help="subset of {curves,loo,twonn,maps} to run")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="smoke only: cap rows; the record is marked and must not be quoted")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    a = build_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    data = load_rows(a.space, a.frame_list, a.labels)
    keep = data["keep"]
    patient, plane = data["patient"], data["plane"]
    scanner, operator, brain = data["scanner"], data["operator"], data["brain"]
    if a.max_rows and len(keep) > a.max_rows:
        sl = slice(0, a.max_rows)
        keep = keep[sl]
        patient, plane = patient[sl], plane[sl]
        scanner, operator, brain = scanner[sl], operator[sl], brain[sl]
        print("SMOKE: rows capped at %d; this record is marked and must not be quoted." %
              a.max_rows, flush=True)
    n = len(keep)

    d = int(json.loads(Path(a.e1).read_text()).get("majority_crossing")
            or json.loads(Path(a.e1).read_text()).get("above_null_threshold_count"))
    sizes = sorted(set(list(SIZES) + [d]))
    print("E26-curves %s n=%d crossing=%d sizes=%s" % (a.label, n, d, sizes), flush=True)

    bases_full = [data["bases"][nm][:len(keep)] if a.max_rows else data["bases"][nm]
                  for nm in data["order"]]
    U_full, _vals = shared_directions(bases_full)

    features = build_features(a.cache, keep, PANEL)
    U_d = U_full[:, :d]
    feat_shared = {nm: feature_shared_basis(features[nm], U_d) for nm in PANEL}
    complements = {nm: complement_directions(features[nm], feat_shared[nm]) for nm in PANEL}

    pixels = None
    if a.masks and a.listing and a.frame_list:
        pixels = pixel_view(a.frame_list, a.masks, a.listing, a.cache, n)

    p3 = json.loads(Path(a.p3).read_text()) if a.p3 else None
    anchor_applies = bool(p3 and int(p3.get("n_rows", -1)) == n)

    record = {"item": "E26-curves [exploratory]", "cohort": "FETAL_PLANES",
              "frame_set_label": a.label, "n_rows": n, "shared_dim_d": d, "sizes": sizes,
              "random_subspaces": a.random,
              "pixel_reference_available": pixels is not None,
              "anchor_applies": anchor_applies,
              "method": "size curves of plane / within-plane scanner and operator / brain "
                        "sub-plane balanced accuracy from the first m shared directions, beside "
                        "20 random m-subspaces, each encoder's m-dim complement, the raw image's "
                        "top m components, and the full 150 space (=P3 at m=150); leave-one-"
                        "encoder-out principal angles and plane curve; TwoNN intrinsic dimension; "
                        "map trustworthiness and continuity against a shuffled null",
              "added": "9 Nov 2026", "rows_capped_for_smoke": bool(a.max_rows)}

    # ---------------------------------------------------------------------------- 1. SIZE CURVES
    if "curves" in a.stages:
        targets = []
        fold_all, nf_all = grouped_folds(patient, a.seed)
        targets.append(("plane", np.arange(n), plane, fold_all, nf_all))
        for pl in sorted(set(plane.tolist())):
            idx = np.flatnonzero(plane == pl)
            if len(set(patient[idx].tolist())) < 2:
                continue
            fr, nf = grouped_folds(patient[idx], a.seed)
            targets.append(("scanner@plane%s" % pl, idx, scanner[idx], fr, nf))
            targets.append(("operator@plane%s" % pl, idx, operator[idx], fr, nf))
        brain_rows = np.flatnonzero(brain >= 0)
        if len(brain_rows) and len(set(brain[brain_rows].tolist())) >= 2:
            fr, nf = grouped_folds(patient[brain_rows], a.seed)
            targets.append(("brain_subplane", brain_rows,
                            brain[brain_rows].astype(str), fr, nf))

        curves = {}
        for tname, idx, labels, fr, nf in targets:
            sub = None if (len(idx) == n and np.array_equal(idx, np.arange(n))) else idx
            Usub = U_full if sub is None else U_full[idx]
            block = {
                "n": int(len(idx)), "n_classes": int(len(set(labels.tolist()))),
                "shared": size_curve_shared(Usub, labels, fr, nf, sizes, a.seed),
                "random": size_curve_random(n, labels, fr, nf, sizes, a.random, a.seed, sub_idx=sub),
                "complement_per_encoder": {
                    nm: size_curve_complement(features[nm], complements[nm], labels, fr, nf,
                                              sizes, a.seed, sub_idx=sub) for nm in PANEL},
                "full150_per_encoder": {
                    nm: oof_decode((features[nm] if sub is None else features[nm][sub]),
                                   labels, fr, nf, seed=a.seed) for nm in PANEL}}
            if pixels is not None:
                block["pixels_top_m"] = size_curve_components(pixels, labels, fr, nf, sizes,
                                                              a.seed, sub_idx=sub)
                block["pixels_full150"] = oof_decode(
                    (pixels if sub is None else pixels[sub]), labels, fr, nf, seed=a.seed)
            curves[tname] = block
            print("  curve %-18s n=%d shared@150=%.4f" %
                  (tname, len(idx), block["shared"][150]), flush=True)

        # acceptance: at m=150 the full space reproduces P3 (plane target, when the anchor applies)
        acceptance = None
        if anchor_applies:
            fails = []
            for nm in PANEL:
                rec = float(p3["per_encoder"][nm]["balanced_accuracy"])
                got = curves["plane"]["full150_per_encoder"][nm]
                if abs(got - rec) > a.tol:
                    fails.append({"encoder": nm, "e26_curves_full150": got, "p3": rec})
            acceptance = {"reproduces_p3_at_m150": not fails, "failures": fails}
        record["size_curves"] = curves
        record["acceptance_full150_reproduces_p3"] = acceptance

    # ------------------------------------------------------------------ 2. LEAVE-ONE-ENCODER-OUT
    if "loo" in a.stages:
        fold_all, nf_all = grouped_folds(patient, a.seed)
        loo = {}
        for held_out in PANEL:
            kept = [nm for nm in data["order"] if nm != held_out]
            U_loo, _v = shared_directions([data["bases"][nm][:n] if a.max_rows
                                           else data["bases"][nm] for nm in kept])
            angles = principal_angles_deg(U_loo[:, :d], U_full[:, :d])
            loo[held_out] = {
                "principal_angles_deg": angles,
                "max_principal_angle_deg": float(max(angles)) if angles else None,
                "plane_curve": size_curve_shared(U_loo, plane, fold_all, nf_all, sizes, a.seed)}
            print("  LOO -%-13s max angle %.3f deg plane@150 %.4f" %
                  (held_out, loo[held_out]["max_principal_angle_deg"],
                   loo[held_out]["plane_curve"][150]), flush=True)
        record["leave_one_encoder_out"] = {
            "method": "E1/GCCA refit without each encoder, all treated identically; principal "
                      "angles of the top-d shared subspace to the full fit, and the plane curve",
            "per_held_out": loo}

    # ------------------------------------------------------------------- 3. TwoNN INTRINSIC DIM
    if "twonn" in a.stages:
        interpretable = (a.label == "pin")
        twonn = {"interpretable": interpretable,
                 "interpretability_method": "interpretable on the one-frame-per-patient pin "
                         "only; on the natural mix repeated frames of a patient collapse "
                         "nearest-neighbour ratios",
                 "shared_at_crossing": twonn_dimension(U_d, seed=a.seed),
                 "per_encoder_150": {nm: twonn_dimension(features[nm], seed=a.seed)
                                     for nm in PANEL}}
        if pixels is not None:
            twonn["raw_image_150"] = twonn_dimension(pixels, seed=a.seed)
        record["intrinsic_dimension_twonn"] = twonn
        print("  TwoNN shared@crossing d=%.3f" %
              twonn["shared_at_crossing"]["intrinsic_dimension"], flush=True)

    # ------------------------------------------------------------- 4. MAP TRUST / CONTINUITY
    if "maps" in a.stages and a.maps:
        maps_rec = {}
        rng = np.random.default_rng(a.seed)
        for path in a.maps:
            p = Path(path)
            if not p.exists():
                maps_rec[p.name] = {"skipped": "file absent"}
                continue
            store = np.load(p, allow_pickle=True)
            keys = list(store.keys())
            # the high-dimensional source for these maps is the shared frame space rebuilt from the
            # map's own saved bases; where no bases are present the map is scored against the
            # distances of its own coordinates' source if carried, else recorded as unresolved.
            high = None
            hd = None
            if any(k.startswith("B_") for k in keys):
                blist = [np.asarray(store[k], dtype=np.float64) for k in keys
                         if k.startswith("B_")]
                Uh, vh = shared_directions(blist)
                sharedness = vh / float(len(blist))      # the map's OWN consensus, not the pin's
                hd = int((sharedness > 0.5).sum())
                high = Uh[:, :max(hd, 2)]
            low_keys = [k for k in keys if k == "coords2d" or k == "scatter"
                        or k.startswith("coords_")]
            entry = {"low_dim_maps": low_keys, "high_dim_crossing": hd,
                     "high_dim_source_method": (
                         "shared frame space rebuilt from the map's own B_* bases, truncated at "
                         "its own majority crossing" if high is not None
                         else "unresolved: no bases in npz")}
            if high is not None:
                dist_high = _euclidean(high)
                per_map = {}
                for lk in low_keys:
                    low = np.asarray(store[lk], dtype=np.float64)
                    if low.shape[0] != high.shape[0]:
                        per_map[lk] = {"skipped": "row mismatch %d vs %d" %
                                       (low.shape[0], high.shape[0])}
                        continue
                    dist_low = _euclidean(low)
                    at_k = {}
                    for k in a.tc_k:
                        obs = trust_continuity(dist_high, dist_low, k)
                        null_t, null_c = [], []
                        for _ in range(a.map_null):
                            perm = rng.permutation(low.shape[0])
                            nd = trust_continuity(dist_high, _euclidean(low[perm]), k)
                            null_t.append(nd["trustworthiness"])
                            null_c.append(nd["continuity"])
                        at_k[str(k)] = {
                            "trustworthiness": obs["trustworthiness"],
                            "continuity": obs["continuity"],
                            "null_trustworthiness_mean": float(np.nanmean(null_t)),
                            "null_continuity_mean": float(np.nanmean(null_c)),
                            "null_trustworthiness_sd": float(np.nanstd(null_t)),
                            "null_continuity_sd": float(np.nanstd(null_c))}
                    per_map[lk] = at_k
                entry["per_map"] = per_map
            maps_rec[p.name] = entry
            print("  map %-28s maps=%d resolved=%s" %
                  (p.name, len(low_keys), high is not None), flush=True)
        record["map_faithfulness"] = {
            "method": "trustworthiness and continuity at k against a row-shuffled null; the high-"
                      "dimensional source is the shared frame space rebuilt from the map's bases",
            "k": list(a.tc_k), "null_draws": a.map_null, "per_file": maps_rec}

    # ---------------------------------------------------------------------------------- STAMP
    hood = frozen.neighbourhood(n, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n, width=150,
                 k=int(hood["k"]) if hood["k"] else None,
                 chance=float(hood["chance"]) if hood["chance"] else None,
                 width_criterion="e26_curves", encoder_order=list(PANEL),
                 extra={"item": "E26-curves", "stages": list(a.stages)})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=a.frame_list,
                                         cache=a.cache, n_rows=n, extra={"item": "E26-curves"})
    frozen.write_json(a.out, record)
    print("E26_CURVES_DONE", flush=True)


if __name__ == "__main__":
    main()
