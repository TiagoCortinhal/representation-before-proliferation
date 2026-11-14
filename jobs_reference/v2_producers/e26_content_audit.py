#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E26 content audit [exploratory]: is the shared subspace carrying image content, not just plane?

Phase-2 producer, run AFTER E26 has reported, on the biometric natural mix with P3's
patient-grouped folds. It asks four questions, all on the same rows, folds and analysis space
that E26 and P3 used, and never refits a probe E26/P3 already fit elsewhere -- the pieces are
IMPORTED (``ReleaseSpace`` for the analysis space, ``probe_pass.fold_assignment`` for the folds,
``gcca`` style bases and spectrum, ``image_stats.seven_stats`` for the seven cone statistics).

Seven image statistics per frame, INSIDE the cone mask (the same detector masks the encoders saw,
via ``source.masks`` / ``source.frame_index`` and ``image_stats.seven_stats``): mean intensity,
intensity SD (contrast), entropy, cone area (field of view), cone depth, sharpness (variance of the
Laplacian) and speckle (mean 7x7 local variance). A per-frame table carries the frame id.

Item 1 -- content audit. Each panel PROPERTY is decoded from five feature SOURCES of matched size:
(a) the shared directions at the crossing, (b) each encoder's complement of the same size,
(c) 20 random subspaces of the same size, (d) the raw image's top components of the same size, and
(e) the full 150 space. The property panel is {plane; brain sub-plane on brain frames; scanner;
operator; same-patient retrieval top-1; the seven image statistics}. Classes are scored with
balanced accuracy, image statistics with cross-validated R2, retrieval with top-1 same-patient
rate, all on patient-grouped folds.
ACCEPTANCE: the full-space plane balanced accuracy reproduces P3 per encoder (the E26 anchor).

Item 2 -- regress the seven statistics out of every encoder's 150 components (TRAIN folds only, so
the adjustment is out-of-fold), refit E1/GCCA on the residuals, and report direction-1 excess, the
spectrum against its permutation null, the crossing-with-margin, and the plane accuracy from the
new shared directions, each BESIDE its unadjusted value.

Item 3 -- per encoder, the shared-direction plane probe against the full-space plane probe on the
same folds: accuracy; the cross-tabulation of correct/wrong frames by plane, scanner and
image-statistic quartile; and pairwise Cohen's kappa over the 120 encoder pairs for both probe
types.

Item 4 -- for the first 20 shared directions, the R2 with each panel property (a direction x
property table), and the five highest and five lowest frame ids per direction.

Deterministic throughout. CPU only; reads caches and masks, writes one JSON plus a per-frame table.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

import frozen
import frame_lists
from probe_pass import fold_assignment
from pair_sets import PANEL, ALL_PAIRS

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

STAT_NAMES = ("mean_intensity", "contrast_std", "entropy_bits", "cone_area_frac",
              "cone_depth_frac", "sharpness_lapvar", "speckle_localvar")


# --------------------------------------------------------------------------------------------
# Small, self-contained estimators. GroupedProbe is the SAME probe P3/E26 fit; the ridge and the
# retrieval rate are plain and deterministic.
# --------------------------------------------------------------------------------------------

def oof_balacc(features, labels, fold_of_row, n_folds, seed=0, penalty=0.1, max_iter=2000):
    """Out-of-fold balanced accuracy with the P3 probe, over whatever rows are passed in."""
    from representation_analysis.probing import GroupedProbe, balanced_accuracy

    labels = np.asarray(labels).astype(str)
    if len(set(labels.tolist())) < 2:
        return None
    probe = GroupedProbe(width=None, penalty=penalty, max_iter=max_iter, seed=seed,
                         svd_solver="full")
    pred = np.empty(len(labels), dtype=object)
    pred[:] = ""
    for f in range(n_folds):
        held = fold_of_row == f
        if not held.any() or held.all():
            continue
        if len(set(labels[~held].tolist())) < 2:
            continue
        fit = probe.fit(features[~held], labels[~held])
        pred[held] = fit.predict(features[held])
    done = pred != ""
    if done.sum() == 0:
        return None
    return float(balanced_accuracy(labels[done], pred[done].astype(str)))


def oof_r2(features, target, fold_of_row, n_folds, alpha=1.0):
    """Cross-validated R2 of a ridge predicting a continuous target, patient-grouped folds."""
    from sklearn.linear_model import Ridge

    target = np.asarray(target, dtype=np.float64)
    pred = np.full(len(target), np.nan)
    for f in range(n_folds):
        held = fold_of_row == f
        if not held.any() or held.all():
            continue
        model = Ridge(alpha=alpha)
        model.fit(features[~held], target[~held])
        pred[held] = model.predict(features[held])
    done = np.isfinite(pred)
    if done.sum() < 3:
        return None
    y, yhat = target[done], pred[done]
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0:
        return None
    ss_res = float(((y - yhat) ** 2).sum())
    return float(1.0 - ss_res / ss_tot)


def retrieval_top1(features, patient):
    """Cosine nearest-neighbour excluding self; fraction whose NN shares the patient."""
    patient = np.asarray(patient)
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    unit = features / (norm + 1e-12)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argmax(sim, axis=1)
    return float(np.mean(patient[nn] == patient))


def basis_of(features):
    """Orthonormal basis of the (centred) column space, the B_<Enc> that E1/GCCA consumes."""
    centred = features - features.mean(axis=0, keepdims=True)
    left, _s, _vt = np.linalg.svd(centred, full_matrices=False)
    return np.ascontiguousarray(left)


def spectrum_from_bases(bases):
    """Eigenvalues of sum_i U_i U_i^T, descending, via the Gram of the column concatenation."""
    stacked = np.concatenate(bases, axis=1)
    gram = stacked.T @ stacked
    values = np.linalg.eigvalsh(gram)
    return np.clip(values[::-1], 0.0, None)


def crossing_margin(values):
    """Distance from 0.5 at the crossing index and the local slope there (gcca_spectrum's rule)."""
    series = np.asarray(values, dtype=np.float64)
    below = series < 0.5
    if not below.any():
        return {"estimable": False,
                "reason": "no index falls below 0.5, so there is no crossing to measure"}
    index = int(np.argmax(below))
    before = float(series[index - 1]) if index > 0 else None
    after = float(series[index + 1]) if index + 1 < len(series) else None
    slope = None
    if before is not None and after is not None:
        slope = float((before - after) / 2.0)
    elif before is not None:
        slope = float(before - series[index])
    return {"estimable": True, "crossing_index": index,
            "value_at_crossing": float(series[index]),
            "margin_below_half": float(0.5 - series[index]),
            "value_before": before, "value_after": after,
            "local_slope_per_index": slope,
            "margin_method": "the distance from 0.5 at the crossing index, with the local slope "
                             "taken as half the difference between the neighbouring indices"}


def shared_directions(bases, d):
    """Top-d eigenvectors U of M = sum_i B_i B_i^T, the shared frame at the crossing (as in E26)."""
    n = bases[0].shape[0]
    M = np.zeros((n, n))
    for B in bases:
        M += B @ B.T
    _vals, vecs = np.linalg.eigh((M + M.T) / 2.0)
    return np.ascontiguousarray(vecs[:, ::-1][:, :d])


def eta_squared(direction, labels):
    """R2 of a categorical property against a continuous direction: between-group / total."""
    direction = np.asarray(direction, dtype=np.float64)
    labels = np.asarray(labels).astype(str)
    grand = direction.mean()
    ss_tot = float(((direction - grand) ** 2).sum())
    if ss_tot <= 0:
        return None
    ss_between = 0.0
    for value in set(labels.tolist()):
        group = direction[labels == value]
        ss_between += len(group) * float((group.mean() - grand) ** 2)
    return float(ss_between / ss_tot)


def linear_r2(direction, target):
    """Univariate linear R2 (the squared Pearson correlation) of a continuous property."""
    a = np.asarray(direction, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3:
        return None
    a, b = a[keep], b[keep]
    if a.std() <= 0 or b.std() <= 0:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return float(r * r)


# --------------------------------------------------------------------------------------------

def build_args():
    ap = argparse.ArgumentParser(description="E26 content audit [exploratory]")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"),
                    help="the biometric natural mix; the only route to the frame set")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"),
                    help="encoder feature cache; the trial uses fp_emb_notext_v1repro")
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"),
                    help="scanner/operator/brain sub-plane columns, indexed by the frame-list row")
    ap.add_argument("--e1", default=str(S / "e1_spectrum_FP_BIOMETRIC_natural.json"),
                    help="E1/GCCA spectrum; the crossing gives the shared-subspace dimension d")
    ap.add_argument("--masks", default=str(D / "rev8_masks"))
    ap.add_argument("--listing", default=str(D / "cone_frames_all.json"))
    ap.add_argument("--stats-from", default=None,
                    help="optional precomputed image_stats npz (rows must match the frame list); "
                         "when absent the seven statistics are computed from the raw frames here")
    ap.add_argument("--raw-size", type=int, default=32,
                    help="raw frames are resized to this square for the raw-image component source")
    ap.add_argument("--random", type=int, default=20, help="rank-matched random subspaces")
    ap.add_argument("--directions", type=int, default=20, help="shared directions for item 4")
    ap.add_argument("--null-draws", type=int, default=100)
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ridge-alpha", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--encoders", nargs="*", default=list(PANEL),
                    help="smoke only: a subset; a subset run is marked and must not be quoted")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="smoke only: cap the rows; marked in the record")
    ap.add_argument("--p3", default=None, help="P3 record, for the full-space plane anchor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--table-out", default=None,
                    help="per-frame seven-statistic table npz; defaults beside --out")
    return ap.parse_args()


def load_properties(labels_path, rows, plane_int):
    """Scanner, operator, brain sub-plane (names) and the brain-frame mask, aligned to the rows."""
    stored = np.load(labels_path, allow_pickle=True)
    rows = np.asarray(rows, dtype=int)
    mach_names = [str(x) for x in stored["mach_names"]]
    op_names = [str(x) for x in stored["op_names"]]
    plane_names = [str(x) for x in stored["plane_names"]]
    scanner = np.array([mach_names[int(m)] for m in np.asarray(stored["machine"])[rows]])
    operator = np.array([op_names[int(o)] for o in np.asarray(stored["operator"])[rows]])
    brain_subplane = np.asarray(stored["brain"])[rows].astype(int).astype(str)
    brain_idx = next((i for i, nm in enumerate(plane_names) if "brain" in nm.lower()), 0)
    brain_mask = np.asarray(plane_int, dtype=int) == brain_idx
    return scanner, operator, brain_subplane, brain_mask, plane_names


def compute_statistics(paths, rows, patient, plane, cohort_name, masks_root, listing,
                       raw_size, stats_from):
    """Seven cone statistics per frame (reused from image_stats) and a raw downsample per frame."""
    from PIL import Image
    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    import image_stats

    n = len(paths)
    raw = np.full((n, raw_size * raw_size), np.nan, dtype=np.float64)

    if stats_from:
        loaded = np.load(stats_from, allow_pickle=True)
        if len(loaded["rows"]) != n or not np.array_equal(
                np.asarray(loaded["rows"], dtype=int), np.asarray(rows, dtype=int)):
            raise SystemExit("REFUSING: --stats-from rows do not match this frame list")
        stats = np.asarray(loaded["stats"], dtype=np.float64)
    else:
        stats = np.full((n, len(STAT_NAMES)), np.nan, dtype=np.float64)

    source = FrameSource(Config(), condition="no-text")
    store = source.masks(masks_root, cohort_name)
    index_of = source.frame_index(str(listing), cohort_name)
    no_index = shape_mismatch = empty_cone = 0
    for i, path in enumerate(paths):
        key = index_of.get(str(path))
        if key is None:
            no_index += 1
            continue
        image = Image.open(path).convert("L")
        grey = np.asarray(image, dtype=np.uint8)
        cone = np.asarray(store[key].cone, dtype=bool)
        if cone.shape != grey.shape:
            shape_mismatch += 1
            continue
        if not cone.any():
            empty_cone += 1
            continue
        if not stats_from:
            stats[i] = image_stats.seven_stats(grey, cone)
        small = image.resize((raw_size, raw_size), Image.BILINEAR)
        raw[i] = np.asarray(small, dtype=np.float64).reshape(-1) / 255.0
        if (i + 1) % 2000 == 0:
            print("  statistics %d/%d" % (i + 1, n), flush=True)

    finite = np.isfinite(stats).all(axis=1) & np.isfinite(raw).all(axis=1)
    audit = {"frames_no_mask_index": no_index, "frames_mask_shape_mismatch": shape_mismatch,
             "frames_empty_cone": empty_cone, "n_frames_finite": int(finite.sum())}
    return stats, raw, finite, audit


def raw_components(raw, finite, d, seed):
    """Top-d principal components of the raw downsampled frames (centred), scores for every frame."""
    from sklearn.decomposition import PCA

    scores = np.full((len(raw), d), np.nan)
    train = raw[finite]
    pca = PCA(n_components=min(d, train.shape[0], train.shape[1]), random_state=seed)
    pca.fit(train - train.mean(axis=0, keepdims=True))
    scores[finite] = pca.transform(raw[finite] - train.mean(axis=0, keepdims=True))
    return scores


def complement_space(features, shared_U, d, seed):
    """The encoder's own top-d directions ORTHOGONAL to the shared frame (same size as shared)."""
    from sklearn.decomposition import PCA

    residual = features - shared_U @ (shared_U.T @ features)
    centred = residual - residual.mean(axis=0, keepdims=True)
    pca = PCA(n_components=min(d, centred.shape[0], centred.shape[1]), random_state=seed)
    comp_scores = pca.fit_transform(centred)
    return comp_scores


def score_property(space, kind, target, mask, patient, fold_of_row, n_folds, seed, alpha):
    """One (feature-space, property) cell: balanced accuracy, R2 or retrieval, on the mask subset."""
    sub = np.asarray(mask, dtype=bool)
    if sub.sum() < 5:
        return None
    sub_space = space[sub]
    sub_folds = fold_of_row[sub]
    if kind == "class":
        return oof_balacc(sub_space, np.asarray(target)[sub], sub_folds, n_folds, seed=seed)
    if kind == "regress":
        return oof_r2(sub_space, np.asarray(target)[sub], sub_folds, n_folds, alpha=alpha)
    if kind == "retrieval":
        return retrieval_top1(sub_space, np.asarray(patient)[sub])
    raise ValueError(kind)


def quartile_labels(values):
    """Quartile bin (Q1..Q4) of a continuous array; non-finite entries become 'NA'."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), "NA", dtype=object)
    finite = np.isfinite(values)
    if finite.sum() >= 4:
        edges = np.quantile(values[finite], [0.25, 0.5, 0.75])
        binned = np.digitize(values[finite], edges)
        out[finite] = np.array(["Q%d" % (b + 1) for b in binned], dtype=object)
    return out.astype(str)


def cross_tab(correct, groups):
    """Correct/wrong counts per group value, for a single grouping."""
    table = {}
    groups = np.asarray(groups).astype(str)
    for value in sorted(set(groups.tolist())):
        here = groups == value
        table[value] = {"n": int(here.sum()),
                        "correct": int(correct[here].sum()),
                        "wrong": int((~correct[here]).sum())}
    return table


def main():
    args = build_args()
    out = Path(args.out)
    table_out = Path(args.table_out) if args.table_out else out.with_name(
        out.stem + "_frame_table.npz")
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    spec, paths, rows, patient, plane = frame_lists.read(args.frame_list)
    rows = np.asarray(rows, dtype=int)
    patient = np.asarray(patient)
    plane = np.asarray(plane, dtype=int)
    cohort_name = frozen.cohort_of(args.frame_list)

    if args.max_rows:
        take = slice(0, args.max_rows)
        paths, rows, patient, plane = (list(paths)[take], rows[take], patient[take], plane[take])
        print("SMOKE: rows capped at %d; this record is marked capped and must not be quoted."
              % args.max_rows, flush=True)

    n = len(rows)
    plane_str = np.array([str(int(p)) for p in plane])
    scanner, operator, brain_subplane, brain_mask, plane_names = load_properties(
        args.labels, rows, plane)

    folds = fold_assignment(patient, args.folds, args.seed)
    n_folds = folds["n_folds"]
    fold_of_row = folds.pop("_fold_of_row")

    e1 = json.loads(Path(args.e1).read_text())
    d = int(e1.get("majority_crossing") or e1.get("above_null_threshold_count"))
    print("E26 CONTENT AUDIT [exploratory] | cohort %s | %d frames | %d patients | d=%d | folds %d"
          % (cohort_name, n, folds["n_patients"], d, n_folds), flush=True)

    # Seven cone statistics and the raw downsample, in one image pass.
    stats, raw, finite, stat_audit = compute_statistics(
        list(paths), rows, patient, plane, cohort_name, Path(args.masks), Path(args.listing),
        args.raw_size, args.stats_from)
    np.savez(table_out, frame_id=rows, path=np.array([str(p) for p in paths]),
             patient=patient, plane=plane, stats=stats, finite=finite,
             stat_names=np.asarray(STAT_NAMES))
    print("  wrote per-frame table %s (%d/%d frames with all seven finite)"
          % (table_out, int(finite.sum()), n), flush=True)

    # Analysis space (= P3/E26) and the orthonormal bases E1/GCCA consumes, per encoder.
    from representation_analysis.config import Config
    from representation_analysis.space import ReleaseSpace

    config = Config()
    config.apply_threads()
    components = int(frozen.axis("analysis_space", "components"))
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    features = {}
    bases = {}
    for name in args.encoders:
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            raise SystemExit("REFUSING: no cache for %s at %s" % (name, path))
        block = np.load(path)[rows].astype(np.float64)
        F = builder.build(name, block).unwhitened
        features[name] = np.ascontiguousarray(F)
        bases[name] = basis_of(F)
        del block
        gc.collect()

    order = list(args.encoders)
    U = shared_directions([bases[name] for name in order], d)
    raw_scores = raw_components(raw, finite, d, args.seed)

    rng = np.random.default_rng(args.seed)
    randoms = []
    for _ in range(args.random):
        Q, _r = np.linalg.qr(rng.standard_normal((n, d)))
        randoms.append(np.ascontiguousarray(Q[:, :d]))

    # The property panel: (kind, target, mask).
    all_rows = np.ones(n, dtype=bool)
    properties = {
        "plane": ("class", plane_str, all_rows),
        "brain_subplane": ("class", brain_subplane, brain_mask),
        "scanner": ("class", scanner, all_rows),
        "operator": ("class", operator, all_rows),
        "retrieval_top1_same_patient": ("retrieval", patient, all_rows),
    }
    for j, stat_name in enumerate(STAT_NAMES):
        properties[stat_name] = ("regress", stats[:, j], finite)

    # ---- Item 1: content audit -------------------------------------------------------------
    print("  item 1: content audit (%d properties x 5 sources)" % len(properties), flush=True)
    p3 = json.loads(Path(args.p3).read_text()) if args.p3 else None
    anchor_applies = bool(p3 and int(p3.get("n_rows", -1)) == n)
    anchor_failures = []

    item1 = {}
    for name in order:
        F = features[name]
        Fsh = U @ (U.T @ F)
        Fcomp = complement_space(F, U, d, args.seed)
        rand_proj = [Q @ (Q.T @ F) for Q in randoms]
        per_property = {}
        for prop, (kind, target, mask) in properties.items():
            cell = {
                "shared": score_property(Fsh, kind, target, mask, patient, fold_of_row,
                                         n_folds, args.seed, args.ridge_alpha),
                "complement": score_property(Fcomp, kind, target, mask, patient, fold_of_row,
                                             n_folds, args.seed, args.ridge_alpha),
                "full": score_property(F, kind, target, mask, patient, fold_of_row,
                                       n_folds, args.seed, args.ridge_alpha),
            }
            rand_scores = [score_property(R, kind, target, mask, patient, fold_of_row,
                                          n_folds, args.seed, args.ridge_alpha)
                           for R in rand_proj]
            rand_scores = [s for s in rand_scores if s is not None]
            cell["random_mean"] = float(np.mean(rand_scores)) if rand_scores else None
            cell["random_p95"] = (float(np.percentile(rand_scores, 95))
                                  if rand_scores else None)
            per_property[prop] = cell
        item1[name] = per_property
        full_plane = per_property["plane"]["full"]
        if anchor_applies and name in p3.get("per_encoder", {}) and full_plane is not None:
            p3_plane = float(p3["per_encoder"][name]["balanced_accuracy"])
            if abs(full_plane - p3_plane) > args.tol:
                anchor_failures.append({"encoder": name, "e26_full_plane": full_plane,
                                        "p3_plane": p3_plane})
        print("    %-13s plane full %.4f shared %.4f complement %.4f random %.4f"
              % (name, full_plane or float("nan"), per_property["plane"]["shared"] or float("nan"),
                 per_property["plane"]["complement"] or float("nan"),
                 per_property["plane"]["random_mean"] or float("nan")), flush=True)
        del Fsh, Fcomp, rand_proj
        gc.collect()

    # The raw-image source is encoder-independent: decode each property once from the raw PCA.
    item1_raw = {}
    for prop, (kind, target, mask) in properties.items():
        item1_raw[prop] = score_property(raw_scores, kind, target, mask, patient, fold_of_row,
                                         n_folds, args.seed, args.ridge_alpha)

    # ---- Item 2: statistics regressed out, E1/GCCA refit on the residuals -------------------
    print("  item 2: residualise the seven statistics out (train folds) and refit E1/GCCA",
          flush=True)
    from sklearn.linear_model import LinearRegression

    stat_cols = stats.copy()
    # A frame whose statistics are non-finite cannot be residualised; its statistics are mean-
    # filled so the regression is defined, and it is excluded from the finite summary above.
    for j in range(stat_cols.shape[1]):
        col = stat_cols[:, j]
        col[~np.isfinite(col)] = np.nanmean(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
        stat_cols[:, j] = col

    adjusted_bases = []
    for name in order:
        F = features[name]
        residual = F.copy()
        for f in range(n_folds):
            held = fold_of_row == f
            if not held.any() or held.all():
                continue
            model = LinearRegression()
            model.fit(stat_cols[~held], F[~held])
            residual[held] = F[held] - model.predict(stat_cols[held])
        adjusted_bases.append(basis_of(residual))
        del residual
        gc.collect()

    unadj_spectrum = spectrum_from_bases([bases[name] for name in order]) / len(order)
    adj_spectrum = spectrum_from_bases(adjusted_bases) / len(order)

    def null_threshold(basis_list):
        null = np.zeros((args.null_draws, sum(b.shape[1] for b in basis_list)))
        local = np.random.default_rng(args.seed)
        length = None
        rows_null = []
        for draw in range(args.null_draws):
            permuted = [basis_list[0]] + [b[local.permutation(n)] for b in basis_list[1:]]
            spec_draw = spectrum_from_bases(permuted) / len(basis_list)
            rows_null.append(spec_draw)
            length = len(spec_draw)
        stack = np.vstack([r[:length] for r in rows_null])
        return np.quantile(stack, args.quantile, axis=0), stack.mean(axis=0)

    adj_thresh, adj_null_mean = null_threshold(adjusted_bases)
    adj_above = adj_spectrum[:len(adj_thresh)] > adj_thresh
    adj_leading = int(np.argmin(adj_above)) if not adj_above.all() else int(len(adj_above))

    U_adj = shared_directions(adjusted_bases, d)
    # Plane accuracy from the NEW shared directions: decode plane from each encoder projected onto
    # the adjusted shared frame, then report the panel mean (the shared frame is what changed).
    adj_plane_per_encoder = {}
    unadj_plane_per_encoder = {}
    for name in order:
        adj_plane_per_encoder[name] = oof_balacc(
            U_adj @ (U_adj.T @ features[name]), plane_str, fold_of_row, n_folds, seed=args.seed)
        unadj_plane_per_encoder[name] = oof_balacc(
            U @ (U.T @ features[name]), plane_str, fold_of_row, n_folds, seed=args.seed)

    item2 = {
        "unadjusted": {
            "excess_direction_1": float(unadj_spectrum[0]),
            "majority_crossing": (int(np.argmax(unadj_spectrum < 0.5))
                                  if bool((unadj_spectrum < 0.5).any()) else None),
            "crossing_margin": crossing_margin(unadj_spectrum),
            "spectrum_head": unadj_spectrum[:20].tolist(),
            "shared_plane_accuracy_per_encoder": unadj_plane_per_encoder,
        },
        "adjusted": {
            "excess_direction_1": float(adj_spectrum[0] - adj_null_mean[0]),
            "majority_crossing": (int(np.argmax(adj_spectrum < 0.5))
                                  if bool((adj_spectrum < 0.5).any()) else None),
            "crossing_margin": crossing_margin(adj_spectrum),
            "above_null_threshold_leading_run": adj_leading,
            "spectrum_head": adj_spectrum[:20].tolist(),
            "null_threshold_head": adj_thresh[:20].tolist(),
            "shared_plane_accuracy_per_encoder": adj_plane_per_encoder,
        },
        "method": {
            "residualisation": "each encoder's 150 components are linearly regressed on the seven "
                               "statistics with coefficients fit on the TRAIN folds and subtracted "
                               "out-of-fold, so no frame's residual uses its own fold",
            "refit": "E1/GCCA bases are rebuilt from the residualised features and the sharedness "
                     "spectrum recomputed against the same permutation null as gcca_spectrum",
        },
    }

    # ---- Item 3: shared vs full plane probe, cross-tabs, pairwise kappa ---------------------
    print("  item 3: shared vs full plane probe, cross-tabulations and pairwise kappa",
          flush=True)
    from representation_analysis.probing import GroupedProbe, balanced_accuracy

    def oof_predictions(space, labels):
        probe = GroupedProbe(width=None, penalty=0.1, max_iter=2000, seed=args.seed,
                             svd_solver="full")
        pred = np.empty(len(labels), dtype=object)
        pred[:] = ""
        for f in range(n_folds):
            held = fold_of_row == f
            if not held.any() or held.all():
                continue
            fit = probe.fit(space[~held], labels[~held])
            pred[held] = fit.predict(space[held])
        return pred.astype(str)

    quartiles = {stat_name: quartile_labels(stats[:, j])
                 for j, stat_name in enumerate(STAT_NAMES)}
    shared_pred = {}
    full_pred = {}
    item3 = {}
    for name in order:
        F = features[name]
        Fsh = U @ (U.T @ F)
        p_shared = oof_predictions(Fsh, plane_str)
        p_full = oof_predictions(F, plane_str)
        shared_pred[name] = p_shared
        full_pred[name] = p_full
        correct_shared = p_shared == plane_str
        correct_full = p_full == plane_str
        entry = {
            "shared_accuracy": float(correct_shared.mean()),
            "full_accuracy": float(correct_full.mean()),
            "shared_balanced_accuracy": float(balanced_accuracy(plane_str, p_shared)),
            "full_balanced_accuracy": float(balanced_accuracy(plane_str, p_full)),
            "cross_tab_shared": {
                "by_plane": cross_tab(correct_shared, plane_str),
                "by_scanner": cross_tab(correct_shared, scanner),
                "by_statistic_quartile": {s: cross_tab(correct_shared, q)
                                          for s, q in quartiles.items()},
            },
            "cross_tab_full": {
                "by_plane": cross_tab(correct_full, plane_str),
                "by_scanner": cross_tab(correct_full, scanner),
                "by_statistic_quartile": {s: cross_tab(correct_full, q)
                                          for s, q in quartiles.items()},
            },
        }
        item3[name] = entry
        del Fsh
        gc.collect()

    from sklearn.metrics import cohen_kappa_score

    def pairwise_kappa(pred_map):
        values = []
        for a, b in ALL_PAIRS:
            if a in pred_map and b in pred_map:
                values.append({"pair": [a, b],
                               "kappa": float(cohen_kappa_score(pred_map[a], pred_map[b]))})
        return values

    item3_kappa = {"shared_probe_120_pairs": pairwise_kappa(shared_pred),
                   "full_probe_120_pairs": pairwise_kappa(full_pred),
                   "n_pairs": len(ALL_PAIRS)}

    # ---- Item 4: first 20 shared directions x property R2, extreme frame ids ----------------
    print("  item 4: %d shared directions x property R2 and extreme frames" % args.directions,
          flush=True)
    n_dir = min(args.directions, U.shape[1])
    item4 = {}
    for k in range(n_dir):
        direction = U[:, k]
        row_r2 = {}
        for prop, (kind, target, mask) in properties.items():
            sub = np.asarray(mask, dtype=bool)
            if kind == "regress":
                row_r2[prop] = linear_r2(direction[sub], np.asarray(target)[sub])
            elif kind == "class":
                row_r2[prop] = eta_squared(direction[sub], np.asarray(target)[sub])
            else:  # retrieval: patient identity as a categorical property of the direction
                row_r2[prop] = eta_squared(direction[sub], np.asarray(target)[sub])
        ordering = np.argsort(direction)
        item4["direction_%02d" % (k + 1)] = {
            "r2_by_property": row_r2,
            "lowest_5_frame_ids": [int(rows[i]) for i in ordering[:5]],
            "highest_5_frame_ids": [int(rows[i]) for i in ordering[-5:][::-1]],
        }

    # ---- Assemble, stamp, write ------------------------------------------------------------
    hood = frozen.neighbourhood(n, "mutual_knn")
    record = {
        "item": "E26 content audit [exploratory]",
        "cohort": cohort_name,
        "frame_list": str(args.frame_list),
        "cache": str(args.cache),
        "n_rows": n,
        "n_patients": folds["n_patients"],
        "shared_dim_d": d,
        "random_subspaces": args.random,
        "statistic_names": list(STAT_NAMES),
        "statistics_audit": stat_audit,
        "per_frame_table": str(table_out),
        "fold_assignment": folds,
        "anchor_applies": anchor_applies,
        "anchor_full_reproduces_p3": (not anchor_failures) if anchor_applies else None,
        "anchor_failures": anchor_failures,
        "item1_content_audit": item1,
        "item1_raw_image_source": item1_raw,
        "item2_statistics_regressed_out": item2,
        "item3_shared_vs_full_probe": item3,
        "item3_pairwise_kappa": item3_kappa,
        "item4_shared_direction_properties": item4,
        "rows_capped_for_smoke": bool(args.max_rows),
        "encoders_subset_for_smoke": sorted(set(PANEL) - set(args.encoders)) or None,
        "scoring_method": "class properties: out-of-fold balanced accuracy with the P3 probe; "
                          "image statistics: cross-validated ridge R2; retrieval: top-1 "
                          "same-patient rate; all on P3's patient-grouped folds",
        "exploratory": True,
    }
    frozen.stamp(record, cohort_name, n, width=components, k=int(hood["k"]),
                 chance=float(hood["chance"]), width_criterion="e26_content_audit",
                 encoder_order=list(order),
                 extra={"item": "E26 content audit", "d": d, "exploratory": True})
    record["space_fit_rows"] = frozen.space_fit(rows, "the analysis rows")
    record["realised"] = frozen.realised(cohort=cohort_name, frame_list=args.frame_list,
                                         cache=args.cache, n_rows=n, extra={"d": d})
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record,
                      non_paper="E26 content audit, exploratory phase-2 producer; not a paper table")
    print("wrote %s" % args.out, flush=True)
    print("E26_CONTENT_AUDIT_DONE (anchor %s)"
          % ("n/a" if not anchor_applies else ("PASS" if not anchor_failures else "FAIL")),
          flush=True)


if __name__ == "__main__":
    main()
