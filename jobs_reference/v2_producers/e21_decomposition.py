#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E21-DECOMPOSITION: how much of between-encoder agreement is already in the raw image.

Phase-2 item 1 of MIDL_improvements. Fresh producer on the biometric natural mix
($S/frame_lists/FP_BIOMETRIC_natural.npz), --normalise l2, the frozen 150-component unwhitened
space. It decomposes the two agreement families against the pixel reference E21 builds.

(1) MUTUAL k-NN SPLIT, at the frozen k, per pair. For each row, the mutual neighbours of a pair
    (the intersection of the two encoders' top-k neighbour sets) are split into those ALSO among
    the raw image's top-k neighbours of that row and those BEYOND the image. Reported per pair:
      shared_fraction  = mean over rows of |A n B n image| / k
      beyond_fraction  = mean over rows of |(A n B) \\ image| / k
      fraction_in_image = shared_fraction / mutual_knn   (share of the agreement the image carries)
    against the chance level k/(n-1) that any one neighbour slot lands in the image neighbourhood.
    The 120-pair mean of each, with a frozen.encoder_bootstrap interval.

    ACCEPTANCE (a phase-2 gate, documented here, not asserted as a headline): by construction the
    intersection A n B is partitioned by image membership into (A n B n image) and (A n B) \\ image,
    so for every pair
        shared_fraction + beyond_fraction == mutual_knn        (E2's mutual k-NN per pair)
    EXACTLY -- the same mutual_knn_sparse value E2 reports. This run reproduces E2's mutual k-NN on
    this cohort (same vendored neighbour rule) and checks the identity to 1e-12 per pair; a later
    phase-2 run reads mutual_knn off E2 directly and the two must still sum to it.

(2) DECONFOUNDED CKA (dCKA), the deconfounding of Cui et al. 2022 (arXiv:2202.00095) implemented
    from their equations, with the raw-image centred linear Gram as the confound K^0. Per encoder
    kernel K (a centred linear Gram), the confound is regressed out in vectorised-kernel (Frobenius)
    space by a single scalar coefficient
        alpha_hat = <K0, K>_F / <K0, K0>_F                     (Eq. 5, linear LS, no intercept)
        dK = K - alpha_hat * K0                                (Eq. 3)
    dK need not be PSD, so it is projected onto the PSD cone by clipping negative eigenvalues and
    rescaling, dK_tilde = rho^2 Q Lambda_+ Q^T with rho = |tr Lambda| / |tr Lambda_+| (Eqs. 7-8),
    and the deconfounded similarity is ordinary (biased-HSIC) CKA of the two corrected kernels
        dCKA = CKA(dK_tilde_A, dK_tilde_B)                     (Eqs. 9-11).
    Reported like-for-like: the 120-pair mean (frozen.encoder_bootstrap interval) of the deconfounded
    dCKA and of biased_cka_same_estimator -- the SAME biased-HSIC CKA on the same centred kernels
    without the deconfounding step -- and their DROP (biased_cka_same_estimator minus deconfounded
    CKA), the pure deconfounding delta. This run's E2-route debiased CKA is kept beside as
    debiased_cka_reference (a different estimator; reference only, not used in the drop).

The raw-image representation is obtained exactly as e21_pixel_reference.py does: the cohort masking
transform under no-text via the library's pixel_matrices, greyscale bilinear 64x64, then the frozen
standardise -> 150 -> unwhitened space through ReleaseSpace.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import frozen
import pair_sets
from fast_calibrate import centred_gram, hsic_unbiased_fast, cka_from_grams

SIDE = 64


def _l2(x, normalise):
    if normalise != "l2":
        return x
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def plain_top_k(gram: np.ndarray, k: int) -> np.ndarray:
    """Each row's k largest off-diagonal neighbours: knn_measures.top_k_indices' rule, inline."""
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    return np.argsort(-np.round(work, frozen.NEIGHBOUR_ROUND_DP), axis=1, kind="stable")[:, :k]


def mutual_knn_split(knn_a: np.ndarray, knn_b: np.ndarray, knn_img: np.ndarray, k: int) -> dict:
    """Split mutual neighbours into image-shared and image-beyond; the parts sum to mutual k-NN."""
    la = np.sort(knn_a[:, :k], axis=1)
    lb = np.sort(knn_b[:, :k], axis=1)
    limg = np.sort(knn_img[:, :k], axis=1)
    n = la.shape[0]
    shared, beyond = 0, 0
    for row in range(n):
        inter = np.intersect1d(la[row], lb[row], assume_unique=True)
        if len(inter) == 0:
            continue
        in_image = np.intersect1d(inter, limg[row], assume_unique=True)
        shared += len(in_image)
        beyond += len(inter) - len(in_image)
    denom = float(n * k)
    return {"shared_fraction": shared / denom, "beyond_fraction": beyond / denom,
            "mutual_knn": (shared + beyond) / denom}


def double_center(matrix: np.ndarray) -> np.ndarray:
    """H M H, the two-sided centring CKA applies before HSIC (Cui et al. Eq. 9)."""
    row = matrix.mean(axis=1, keepdims=True)
    col = matrix.mean(axis=0, keepdims=True)
    return matrix - row - col + matrix.mean()


def deconfound_kernel(kernel: np.ndarray, confound: np.ndarray):
    """Cui et al. 2022 deconfounding of one kernel: Eq. (3)+(5) regression, Eq. (7)+(8) PSD fix.

    A single scalar coefficient alpha_hat = <K0,K>_F / <K0,K0>_F (Eq. 5, vectorised-kernel linear
    least squares, no intercept) regresses the confound K0 out of K; dK = K - alpha_hat*K0 (Eq. 3)
    is then projected onto the PSD cone by clipping negative eigenvalues and rescaling by rho^2
    (Eqs. 7-8), so the result is a valid kernel for HSIC. Returns (dK_tilde, alpha_hat).
    """
    denom = float(np.sum(confound * confound))
    alpha = float(np.sum(confound * kernel) / denom) if denom > 0 else 0.0
    residual = kernel - alpha * confound                     # Eq. (3)
    residual = 0.5 * (residual + residual.T)                 # symmetrise for eigh
    values, vectors = np.linalg.eigh(residual)               # Eq. (7)
    positive = np.maximum(values, 0.0)
    tr_all = float(np.sum(values))
    tr_pos = float(np.sum(positive))
    rho = (abs(tr_all) / abs(tr_pos)) if tr_pos > 0 else 0.0  # Eq. (8)
    deconf = (rho ** 2) * ((vectors * positive) @ vectors.T)  # rho^2 Q Lambda_+ Q^T
    return deconf, alpha


def biased_cka(first: np.ndarray, second: np.ndarray) -> float:
    """Ordinary CKA (biased HSIC, Cui et al. Eqs. 9-10) between two kernel matrices."""
    a = double_center(first)
    b = double_center(second)
    cross = float(np.sum(a * b))
    scale = np.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
    return float(cross / scale) if scale > 0 else float("nan")


def main() -> None:
    S = "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame-list", default="%s/frame_lists/FP_BIOMETRIC_natural.npz" % S,
                    help="npz from frame_lists.py; the biometric natural mix by default")
    ap.add_argument("--cache", required=True,
                    help="encoder cache directory holding E_<name>.npy for all 16 encoders")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--frame-cache", required=True,
                    help="where the 64x64 pixel pass is cached so a rerun does not redo it")
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="L2-normalise before the neighbour split (decision A); spectral CKA is "
                         "unaffected")
    ap.add_argument("--k", type=int, default=0,
                    help="pin the neighbourhood k; 0 keeps the frozen n-derived k")
    ap.add_argument("--encoders", default=None,
                    help="comma-separated subset for a wiring slice ONLY; a real run uses all 16")
    ap.add_argument("--draws", type=int, default=0,
                    help="encoder-bootstrap draws; 0 uses the frozen count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    frozen.write_check(args.out, cohort="FP_BIOMETRIC_natural", n_rows=1, width=150, k=1,
                       chance=1.0, width_criterion="write_check_placeholder")
    frozen.sanction(args)

    import frame_lists
    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.pixels import detector_transform, pixel_matrices
    from representation_analysis.space import ReleaseSpace

    panel = list(pair_sets.PANEL)
    if args.encoders:
        chosen = [e.strip() for e in args.encoders.split(",") if e.strip()]
        unknown = [e for e in chosen if e not in panel]
        if unknown:
            raise SystemExit("REFUSING: unknown encoders %s; the panel is %s" % (unknown, panel))
        panel = [e for e in panel if e in chosen]
        print("WIRING SLICE: restricted to %s; this record is NOT a full-panel result"
              % panel, flush=True)

    components = int(frozen.axis("analysis_space", "components"))
    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    spec, paths, rows, patient, _plane = frame_lists.read(args.frame_list)
    n_rows = len(paths)
    cohort_name = frozen.cohort_of(args.frame_list)
    hood = frozen.neighbourhood(n_rows, "mutual_knn")
    k = int(args.k) if args.k else int(hood["k"])
    chance = float(k) / float(n_rows - 1)
    draws = int(args.draws) if args.draws else int(frozen.axis("intervals",
                                                               "encoder_bootstrap_draws"))
    print("E21-DECOMP | cohort %s | n %d | patients %d | k %d | chance %.6f"
          % (cohort_name, n_rows, len(np.unique(patient)), k, chance), flush=True)

    # ---- raw image representation, exactly as e21_pixel_reference.py ----
    store = source.masks(Path(args.masks), cohort_name)
    index_of = source.frame_index(args.listing, cohort_name)
    prepare = detector_transform(store, index_of, "no-text")
    flat = pixel_matrices([str(p) for p in paths], [SIDE], prepare=prepare)[SIDE]
    pixel_view = builder.build("pixels", flat).unwhitened
    pixel_knn = _l2(pixel_view, args.normalise)
    gram_img = pixel_knn @ pixel_knn.T
    img_knn = plain_top_k(gram_img, k)
    centred_img = centred_gram(pixel_view)             # confound kernel K^0 = l(X,X), Cui Eq.(3)
    print("  pixel view %s | image Gram and confound kernel built" % (pixel_view.shape,),
          flush=True)

    # ---- encoder views: neighbour sets, centred grams, self-HSICs ----
    views, knn, centred, self_hsic, deconf_kernel, deconf_alpha, failures = (
        {}, {}, {}, {}, {}, {}, [])
    for name in panel:
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            failures.append("%s: no cache at %s" % (name, path))
            continue
        raw = np.load(path)
        if len(raw) != n_rows:
            raw = raw[np.asarray(rows, dtype=int)]
        if len(raw) != n_rows:
            failures.append("%s: %d rows against %d in the frame list" % (name, len(raw), n_rows))
            continue
        view = builder.build(name, raw).unwhitened
        views[name] = view
        knn_feats = _l2(view, args.normalise)
        knn[name] = plain_top_k(knn_feats @ knn_feats.T, k)
        centred[name] = centred_gram(view)
        self_hsic[name] = hsic_unbiased_fast(centred[name], centred[name])
        deconf_kernel[name], deconf_alpha[name] = deconfound_kernel(centred[name], centred_img)
        print("  %-14s view %s neighbours+kernel ready" % (name, view.shape), flush=True)
    if failures:
        raise SystemExit("REFUSING: missing/misaligned caches: %s" % "; ".join(failures))

    pairs = [tuple(p) for p in pair_sets.all_120() if p[0] in views and p[1] in views]
    per_pair, worst_identity = {}, 0.0
    for a, b in pairs:
        split = mutual_knn_split(knn[a], knn[b], img_knn, k)
        # like-for-like drop: deconfounded dCKA and its un-deconfounded biased-HSIC baseline
        # share one estimator on the same rows; the debiased CKA is a different estimator, kept
        # beside for reference only and NOT used in the drop.
        deconf = biased_cka(deconf_kernel[a], deconf_kernel[b])
        biased_same = biased_cka(centred[a], centred[b])
        debiased_reference = float(cka_from_grams(centred[a], centred[b],
                                                  self_hsic[a], self_hsic[b]))
        fraction_in_image = (split["shared_fraction"] / split["mutual_knn"]
                             if split["mutual_knn"] > 0 else None)
        per_pair["%s|%s" % (a, b)] = {
            "mutual_knn": split["mutual_knn"],
            "shared_fraction": split["shared_fraction"],
            "beyond_fraction": split["beyond_fraction"],
            "fraction_in_image": fraction_in_image,
            "chance_level": chance,
            "deconfounded_cka": deconf,
            "biased_cka_same_estimator": biased_same,
            "deconfounded_drop": biased_same - deconf,
            "debiased_cka_reference": debiased_reference,
            "n": n_rows, "k": k,
        }
        worst_identity = max(worst_identity,
                             abs(split["shared_fraction"] + split["beyond_fraction"]
                                 - split["mutual_knn"]))

    def pair_interval(field):
        values = np.asarray([per_pair[key][field] for key in per_pair
                             if per_pair[key][field] is not None], dtype=float)
        valid = [tuple(key.split("|", 1)) for key in per_pair
                 if per_pair[key][field] is not None]
        return frozen.encoder_bootstrap(valid, values, encoders=panel, draws=draws,
                                        seed=args.seed)

    def pair_mean(field):
        values = [per_pair[key][field] for key in per_pair if per_pair[key][field] is not None]
        return float(np.mean(values)) if values else None

    summary = {}
    for field in ("mutual_knn", "shared_fraction", "beyond_fraction", "fraction_in_image",
                  "deconfounded_cka", "biased_cka_same_estimator", "deconfounded_drop",
                  "debiased_cka_reference"):
        summary[field] = {"mean_over_pairs": pair_mean(field), "n_pairs": len(per_pair),
                          "interval": pair_interval(field)}
    summary["mutual_knn"]["chance_level"] = chance
    summary["shared_fraction"]["chance_level"] = chance

    print("  mutual k-NN %.6f = shared %.6f + beyond %.6f | fraction in image %.4f (chance %.6f)"
          % (summary["mutual_knn"]["mean_over_pairs"], summary["shared_fraction"]["mean_over_pairs"],
             summary["beyond_fraction"]["mean_over_pairs"],
             summary["fraction_in_image"]["mean_over_pairs"] or float("nan"), chance), flush=True)
    print("  biased CKA (same estimator) %.6f  deconfounded %.6f  drop %.6f  | debiased (ref) %.6f"
          % (summary["biased_cka_same_estimator"]["mean_over_pairs"],
             summary["deconfounded_cka"]["mean_over_pairs"],
             summary["deconfounded_drop"]["mean_over_pairs"],
             summary["debiased_cka_reference"]["mean_over_pairs"]), flush=True)
    print("  acceptance: worst |shared+beyond - mutual_knn| = %.3e" % worst_identity, flush=True)

    record = {
        "cohort": cohort_name, "n_rows": n_rows, "n_patients": int(len(np.unique(patient))),
        "k": k, "chance_level": chance, "n_pairs": len(per_pair),
        "neighbourhood": hood,
        "deconfounded_cka_method": "deconfounded CKA (dCKA) of Cui et al. 2022: the raw-image "
                                   "centred linear Gram (confound K^0) is regressed out of each "
                                   "encoder's centred linear Gram by a single scalar coefficient, "
                                   "the residual is projected to PSD by clipping negative "
                                   "eigenvalues (rho^2 rescaled), and ordinary biased-HSIC CKA "
                                   "aligns the two corrected kernels; the reported deconfounded_drop "
                                   "is like-for-like = biased_cka_same_estimator - deconfounded_cka, "
                                   "both ordinary biased-HSIC CKA on the same rows and kernels, "
                                   "differing only by the deconfounding step; debiased_cka_reference "
                                   "is the project's debiased/unbiased-HSIC CKA (a DIFFERENT "
                                   "estimator) recorded beside for reference only and NOT used in "
                                   "the drop",
        "deconfounded_cka_reference": "Cui et al. 2022, arXiv:2202.00095, Eq. (11)",
        "deconfounded_cka_regression": ("per encoder kernel K, the raw-image centred linear Gram "
                                        "K0=l(X,X) is regressed out in vectorised-kernel (Frobenius) "
                                        "space by the scalar alpha_hat=<K0,K>_F/<K0,K0>_F (Eq. 5, "
                                        "linear least squares, no intercept), giving dK=K-alpha_hat*K0 "
                                        "(Eq. 3); dK is made PSD by clipping negative eigenvalues with "
                                        "rho^2=(trLambda/trLambda_+)^2 rescaling (Eqs. 7-8), and dCKA "
                                        "is the biased-HSIC CKA of the two deconfounded kernels "
                                        "(Eqs. 9-11). biased_cka_same_estimator is the SAME biased-HSIC "
                                        "CKA on the same two centred kernels WITHOUT the deconfounding "
                                        "step (dK replaced by K), so deconfounded_drop = "
                                        "biased_cka_same_estimator - deconfounded_cka is the pure "
                                        "deconfounding delta under one estimator on one set of rows; "
                                        "the project debiased CKA is kept only as debiased_cka_reference "
                                        "(different estimator, reference-only)"),
        "deconfounded_cka_alpha": {name: float(a) for name, a in deconf_alpha.items()},
        "mutual_knn_split_method": "per row, the intersection of the two encoders' top-k neighbour "
                                   "sets partitioned by membership in the raw image's top-k set; "
                                   "the two parts sum to mutual_knn per pair by construction",
        "image_source_method": "the cohort masking transform under no-text via pixel_matrices, "
                               "greyscale bilinear 64x64, standardise -> %d -> unwhitened, as "
                               "e21_pixel_reference.py" % components,
        "normalise_method": ("neighbour split on L2-normalised features (decision A); the spectral "
                             "CKA family is unaffected" if args.normalise == "l2"
                             else "inner product, unnormalised (v1)"),
        "acceptance_identity_method": "shared_fraction + beyond_fraction equals mutual_knn per "
                                      "pair; the worst absolute residual over pairs is recorded",
        "acceptance_worst_residual": float(worst_identity),
        "per_pair": per_pair, "summary": summary,
        "failures": failures,
    }
    frozen.stamp(record, cohort_name, n_rows, pooling=frozen.axis("pooling", "canonical"),
                 width=components, k=k, chance=chance, encoder_order=panel,
                 extra={"item": "e21_decomposition",
                        "wiring_slice": bool(args.encoders)})
    record["space_fit_rows"] = frozen.space_fit(np.asarray(rows, dtype=int),
                                                "this frame list's rows")
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out, flush=True)
    if args.encoders:
        print("WIRING SLICE ONLY: not a reportable result", flush=True)
    print("E21_DECOMPOSITION_DONE", flush=True)


if __name__ == "__main__":
    main()
