#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E21-PAIRED: per-encoder, is each encoder closer to the other fifteen than to the raw image?

Phase-2 item 1 of MIDL_improvements. E21 measured each encoder AGAINST the pixel reference and
E2 measured every encoder against every other. This producer READS those two records and asks the
paired question they already contain but never stated per encoder: for a given measure, does an
encoder agree more with its fifteen peers than with the stimulus set expressed as pixels?

NOTHING IS RECOMPUTED in the main arms. For each measure (debiased CKA, Procrustes, mutual k-NN,
CKNNA) and each encoder e:
  - peer agreement  = the mean of e's fifteen off-diagonal cells in E2's 16x16 matrix;
  - image agreement = e's value against the pixel row in E21 (per_encoder[e][measure]);
  - the difference  = peer - image.
It then reports, over the sixteen encoders: the COUNT whose peer agreement exceeds their image
agreement, the MEDIAN difference, a two-sided SIGN TEST on those differences, and an
encoder-bootstrap interval on the median difference (the sixteen per-encoder differences resampled
with replacement, the matching unit for a reference row, exactly as E21's reference_interval).

The paired difference is the unit: both numbers for an encoder come from the SAME rows in the SAME
frozen space, so their difference is immune to the space's absolute scale in a way neither value is
alone. The two source records are therefore required to be the same cohort at the same n.

--same-patient-bar [EXPLORATORY]: the one arm that recomputes. For the neighbour measures only
(CKNNA and mutual k-NN), it rebuilds encoder<->image and encoder<->encoder neighbour agreement at
the frozen k with each frame's SAME-PATIENT neighbours excluded before the top-k selection, beside
the unbarred values, so the reader can see how much of the measured neighbour agreement is a
within-patient effect rather than a between-content one. It is reported as exploratory and never
feeds a headline.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import frozen
import pair_sets

MEASURES = ("debiased_cka", "procrustes", "mutual_knn", "cknna")
NEIGHBOUR_MEASURES = ("mutual_knn", "cknna")


def two_sided_sign_test(diffs) -> dict:
    """Exact two-sided sign test on paired differences. Zeros are dropped, the rest are Bernoulli.

    Under the null the sign is a fair coin, so the number of positive differences is Binomial(m,
    0.5) over the m non-zero differences and the two-sided p-value doubles the smaller tail,
    clamped at 1. No scipy: math.comb gives the exact Binomial.
    """
    diffs = np.asarray(diffs, dtype=float)
    finite = diffs[np.isfinite(diffs)]
    pos = int(np.sum(finite > 0.0))
    neg = int(np.sum(finite < 0.0))
    zero = int(np.sum(finite == 0.0))
    m = pos + neg
    if m == 0:
        return {"n_positive": pos, "n_negative": neg, "n_zero": zero, "n_nonzero": 0,
                "p_value": None, "test_method": "two-sided exact sign test; undefined with no "
                "non-zero differences"}
    k = min(pos, neg)
    tail = sum(math.comb(m, i) for i in range(0, k + 1)) / (2.0 ** m)
    p = min(1.0, 2.0 * tail)
    return {"n_positive": pos, "n_negative": neg, "n_zero": zero, "n_nonzero": int(m),
            "p_value": float(p),
            "test_method": "two-sided exact sign test over the non-zero per-encoder differences; "
                           "the smaller tail of Binomial(m, 0.5) doubled and clamped to 1"}


def median_bootstrap(diffs, names, draws: int, seed: int = 0) -> dict:
    """Encoder bootstrap on the MEDIAN difference: the per-encoder values resampled with replacement.

    One value per encoder, as in E21.reference_interval, NOT frozen.encoder_bootstrap which
    resamples labels into PAIRS. The matching unit here is the encoder, because the difference is a
    per-encoder quantity.
    """
    values = np.asarray(diffs, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return {"interval": [None, None], "draws": int(draws), "n_finite": int(finite.size),
                "unit": "encoder bootstrap on the median difference, one value per encoder",
                "reason": "fewer than two finite per-encoder differences"}
    rng = np.random.default_rng(seed)
    medians = np.array([float(np.median(rng.choice(finite, size=finite.size, replace=True)))
                        for _ in range(int(draws))])
    return {"interval": [float(np.percentile(medians, 2.5)),
                         float(np.percentile(medians, 97.5))],
            "draws": int(draws), "n_finite": int(finite.size),
            "unit": "encoder bootstrap on the median difference, one value per encoder, NOT pairs"}


def peer_lookup(cells: dict) -> dict:
    """A symmetric name-pair -> value map from an E2 measure's `cells` block ('A|B' -> {value})."""
    out = {}
    for key, entry in cells.items():
        a, b = key.split("|", 1)
        value = entry["value"] if isinstance(entry, dict) else entry
        out[(a, b)] = value
        out[(b, a)] = value
    return out


def peer_mean(name: str, panel, lookup: dict):
    """Mean of an encoder's fifteen off-diagonal cells; None if any peer cell is missing/non-finite."""
    values = []
    for other in panel:
        if other == name:
            continue
        value = lookup.get((name, other))
        if value is None or not np.isfinite(value):
            return None
        values.append(float(value))
    return float(np.mean(values)) if values else None


def _l2(x, normalise):
    if normalise != "l2":
        return x
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def same_patient_top_k(gram: np.ndarray, k: int, patient: np.ndarray) -> np.ndarray:
    """Each row's k largest off-diagonal neighbours with SAME-PATIENT rows excluded first.

    Mirrors knn_measures.top_k_indices (diagonal to -inf, round to 12 dp, stable argsort) but also
    sets every entry whose column shares the row's patient to -inf, so a frame's neighbours cannot
    be other frames of the same subject. This is the same bar E2's patient arm applies to copies,
    widened from identical-copy to same-patient.
    """
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    patient = np.asarray(patient)
    order = np.argsort(patient, kind="stable")
    boundaries = np.flatnonzero(np.diff(patient[order])) + 1
    for group in np.split(order, boundaries):
        if len(group) > 1:
            work[np.ix_(group, group)] = -np.inf
    return np.argsort(-np.round(work, frozen.NEIGHBOUR_ROUND_DP), axis=1, kind="stable")[:, :k]


def plain_top_k(gram: np.ndarray, k: int) -> np.ndarray:
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    return np.argsort(-np.round(work, frozen.NEIGHBOUR_ROUND_DP), axis=1, kind="stable")[:, :k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e2", required=True, help="E2 agreement record JSON (read, never written)")
    ap.add_argument("--e21", required=True,
                    help="E21 pixel-reference record JSON for the SAME cohort at the SAME n")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # ---- the exploratory same-patient-bar arm only ----
    ap.add_argument("--same-patient-bar", action="store_true",
                    help="EXPLORATORY: also recompute the neighbour measures with same-patient "
                         "neighbours excluded; requires the cache/frame-list/mask arguments")
    ap.add_argument("--frame-list", default=None, help="npz from frame_lists.py (bar arm)")
    ap.add_argument("--cache", default=None, help="encoder cache directory (bar arm)")
    ap.add_argument("--masks", default=None)
    ap.add_argument("--listing", default=None)
    ap.add_argument("--frame-cache", default=None)
    ap.add_argument("--k", type=int, default=0,
                    help="pin the neighbourhood k for the bar arm; 0 keeps the frozen n-derived k")
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="L2-normalise before the neighbour measures in the bar arm (decision A)")
    args = ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")
    frozen.sanction(args)

    panel = list(pair_sets.PANEL)
    e2 = json.loads(Path(args.e2).read_text())
    e21 = json.loads(Path(args.e21).read_text())

    e2_rows = int(e2.get("n_rows") or e2.get("configuration", {}).get("row_count") or -1)
    e21_rows = int(e21.get("n_rows") or e21.get("configuration", {}).get("row_count") or -1)
    e2_cohort = e2.get("cohort") or e2.get("configuration", {}).get("cohort")
    e21_cohort = e21.get("configuration", {}).get("cohort") or e21.get("cohort")
    comparable = (e2_rows == e21_rows) and (str(e2_cohort) == str(e21_cohort))
    if not comparable:
        raise SystemExit("REFUSING: the two records are not the same cohort at the same n "
                         "(E2 %s n=%d, E21 %s n=%d). The paired difference is only defined when "
                         "both numbers come from the same rows in the same space."
                         % (e2_cohort, e2_rows, e21_cohort, e21_rows))
    print("E21-PAIRED | cohort %s | n %d | panel %d" % (e2_cohort, e2_rows, len(panel)), flush=True)

    draws = int(frozen.axis("intervals", "encoder_bootstrap_draws"))
    per_measure = {}
    e21_rows_block = e21.get("per_encoder", {})
    for measure in MEASURES:
        block = e2.get("measures", {}).get(measure)
        if block is None:
            per_measure[measure] = {"status": "absent in E2", "reason": "the E2 record carries no "
                                    "measure %r" % measure}
            continue
        lookup = peer_lookup(block["cells"])
        rows = []
        for name in panel:
            peer = peer_mean(name, panel, lookup)
            image = e21_rows_block.get(name, {}).get(measure)
            image = float(image) if (image is not None and np.isfinite(image)) else None
            diff = (peer - image) if (peer is not None and image is not None) else None
            rows.append({"encoder": name, "peer_agreement": peer, "image_agreement": image,
                         "difference": diff})
            if diff is not None:
                print("  %-14s %-12s peer %.6f  image %.6f  diff %+.6f"
                      % (name, measure, peer, image, diff), flush=True)
        diffs = [r["difference"] for r in rows if r["difference"] is not None]
        count_peer_wins = int(sum(1 for d in diffs if d > 0.0))
        median_diff = float(np.median(diffs)) if diffs else None
        per_measure[measure] = {
            "per_encoder": rows,
            "n_encoders_compared": len(diffs),
            "n_agree_more_with_peers_than_image": count_peer_wins,
            "median_difference": median_diff,
            "sign_test": two_sided_sign_test(diffs),
            "median_difference_interval": median_bootstrap(
                diffs, [r["encoder"] for r in rows if r["difference"] is not None], draws,
                args.seed),
            "direction_method": "difference = peer agreement (mean of the encoder's 15 E2 cells) "
                                "minus image agreement (the encoder's E21 value); a positive "
                                "difference means the encoder agrees more with its peers than with "
                                "the pixel reference",
        }
        if median_diff is not None:
            print("  => %-12s agree-more-with-peers %d/%d  median diff %+.6f  sign p %s"
                  % (measure, count_peer_wins, len(diffs), median_diff,
                     per_measure[measure]["sign_test"]["p_value"]), flush=True)

    record = {
        "recomputes_similarities": False,
        "reads": {"e2_source": str(args.e2), "e21_source": str(args.e21)},
        "cohort": e2_cohort, "n_rows": e2_rows, "n_pairs": None,
        "comparison_unit_method": "paired per encoder: peer agreement from E2 against image "
                                  "agreement from E21, both at the same n in the same frozen space",
        "per_measure": per_measure,
    }

    # ----------------- EXPLORATORY: the same-patient-bar arm -----------------
    if args.same_patient_bar:
        missing = [n for n in ("frame_list", "cache", "masks", "listing", "frame_cache")
                   if getattr(args, n) is None]
        if missing:
            raise SystemExit("REFUSING: --same-patient-bar needs --%s"
                             % ", --".join(m.replace("_", "-") for m in missing))
        import frame_lists
        from representation_analysis.config import Config
        from representation_analysis.data import FrameSource
        from representation_analysis.pixels import detector_transform, pixel_matrices
        from representation_analysis.space import ReleaseSpace
        from knn_measures import mutual_knn_sparse, cknna_sparse

        config = Config()
        config.apply_threads()
        source = FrameSource(config, condition="no-text")
        components = int(frozen.axis("analysis_space", "components"))
        builder = ReleaseSpace(config, width=components, prescale="standardise")

        spec, paths, frame_rows, patient, _plane = frame_lists.read(args.frame_list)
        n_rows = len(paths)
        cohort_name = frozen.cohort_of(args.frame_list)
        if n_rows != e2_rows:
            raise SystemExit("REFUSING: the bar arm frame list has %d rows, the records have %d"
                             % (n_rows, e2_rows))
        hood = frozen.neighbourhood(n_rows, "mutual_knn")
        hood_cknna = frozen.neighbourhood(n_rows, "cknna")
        k = int(args.k) if args.k else int(hood["k"])
        k_cknna = int(args.k) if args.k else int(hood_cknna["k"])

        store = source.masks(Path(args.masks), cohort_name)
        index_of = source.frame_index(args.listing, cohort_name)
        prepare = detector_transform(store, index_of, "no-text")
        flat = pixel_matrices([str(p) for p in paths], [64], prepare=prepare)[64]
        pixel_view = builder.build("pixels", flat).unwhitened
        pixel_knn = _l2(pixel_view, args.normalise)
        gram_img = pixel_knn @ pixel_knn.T
        img_plain = plain_top_k(gram_img, max(k, k_cknna))
        img_barred = same_patient_top_k(gram_img, max(k, k_cknna), patient)

        views, grams, knn_plain, knn_barred, failures = {}, {}, {}, {}, []
        for name in panel:
            path = Path(args.cache) / ("E_%s.npy" % name)
            if not path.exists():
                failures.append("%s: no cache at %s" % (name, path))
                continue
            raw = np.load(path)
            if len(raw) != n_rows:
                raw = raw[np.asarray(frame_rows, dtype=int)]
            view = _l2(builder.build(name, raw).unwhitened, args.normalise)
            views[name] = view
            grams[name] = view @ view.T
            knn_plain[name] = plain_top_k(grams[name], max(k, k_cknna))
            knn_barred[name] = same_patient_top_k(grams[name], max(k, k_cknna), patient)

        def neighbour_pair(ga, gb, ka, kb):
            return {"mutual_knn": float(mutual_knn_sparse(ka, kb, k)),
                    "cknna": (float(cknna_sparse(ga, gb, ka, kb, k_cknna))
                              if k_cknna >= int(frozen.K_MIN["cknna"]) else None)}

        bar_vs_image = {}
        for name in views:
            bar_vs_image[name] = {
                "unbarred": neighbour_pair(grams[name], gram_img, knn_plain[name], img_plain),
                "barred": neighbour_pair(grams[name], gram_img, knn_barred[name], img_barred)}
        bar_vs_encoder = {}
        for a, b in (tuple(p) for p in pair_sets.all_120()):
            if a not in views or b not in views:
                continue
            bar_vs_encoder["%s|%s" % (a, b)] = {
                "unbarred": neighbour_pair(grams[a], grams[b], knn_plain[a], knn_plain[b]),
                "barred": neighbour_pair(grams[a], grams[b], knn_barred[a], knn_barred[b])}

        record["same_patient_bar"] = {
            "role": "EXPLORATORY: same-patient neighbours excluded before the top-k selection, "
                    "beside the unbarred neighbour agreement; never a headline",
            "k": k, "k_cknna": k_cknna, "n_rows": n_rows,
            "n_patients": int(len(np.unique(patient))),
            "chance_unbarred": float(hood["chance"]),
            "normalise_method": ("neighbour measures on L2-normalised features (decision A)"
                                 if args.normalise == "l2" else "inner product, unnormalised"),
            "bar_method": "every row sharing a frame's patient is set to -inf before the top-k "
                          "selection, so a neighbour cannot be another frame of the same subject",
            "encoder_vs_image": bar_vs_image,
            "encoder_vs_encoder": bar_vs_encoder,
            "failures": failures,
        }
        print("  same-patient-bar arm: %d encoders vs image, %d encoder pairs"
              % (len(bar_vs_image), len(bar_vs_encoder)), flush=True)

    frozen.stamp(record, str(e2_cohort), e2_rows, pooling=frozen.axis("pooling", "canonical"),
                 width=int(frozen.axis("analysis_space", "components")),
                 k=None, chance=None, encoder_order=panel,
                 extra={"item": "e21_paired", "stage": "complete"})
    record["provenance_method"] = "reads E2 and E21 records by path; no similarity is recomputed " \
                                  "except the exploratory same-patient-bar arm"
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out, flush=True)
    print("E21_PAIRED_DONE", flush=True)


if __name__ == "__main__":
    main()
