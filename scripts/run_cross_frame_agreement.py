#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R3b: do two encoders organise the 2,563 FRAMES the same way, at each distance from the head?

Run::

    PYTHONPATH=src:scripts python scripts/run_cross_frame_agreement.py \\
        --means out/<commit>/results/radial_means \\
        --commit <hash> --out out/<commit>/reports/cross_frame_agreement.json

R3 asks whether two encoders agree about the arrangement of POINTS WITHIN a frame, which needs a
similarity row per sample point and is expensive. This asks the cheap complementary question from
the bin means R4 already saved: within one radius ring, do two encoders arrange the 2,563 frames
the same way. If agreement by location is flat here, the within-frame version is unlikely to repay
its cost, which is the decision this experiment exists to inform.

**Two measures, because they fail differently.**

*Debiased CKA* (unbiased HSIC, Song et al. 2012, as used by Nguyen, Raghu and Kornblith) is
invariant to isotropic scaling and orthogonal transforms, and its debiasing matters here: the
plain estimator rises with the feature count, and these arms run from 64 channels for pixels to
2,048 for ResNet50's final stage, so an undebiased CKA would rank the arms partly by width.

*Representational similarity* is the rank version: build each arm's frame-by-frame dissimilarity
matrix and correlate the two. It sees only the ordering of distances, so a monotone distortion of
one arm's geometry leaves it unchanged where CKA moves.

**Patient-disjoint pairs, which is the part that matters on this cohort.** A patient contributes
many frames of the same anatomy on the same machine, so the near-duplicate pairs sit at the bottom
of both dissimilarity matrices and would agree for a reason that is not representational. Only
pairs whose two frames come from DIFFERENT patients enter the rank correlation. That is what
"cross-validated" has to mean here; a random split-half of frames would put a patient on both
sides and measure the same artefact.

**The ceiling is measured, not assumed.** Each arm's own split-half reliability -- odd feature
dimensions against even, through the same pipeline -- bounds how much agreement is available at
all. A pair's ceiling is ``sqrt(rel_a * rel_b)``. An agreement of 0.4 under a ceiling of 0.45 is a
different statement from 0.4 under a ceiling of 0.95, and the outer rings are where the ceiling
falls.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

PAIRS = [
    ("encoders", "DINOv2-B_final", "ResNet50_third"),
    ("untrained_floor", "random_DINOv2-B_s0_final", "random_ResNet50_s0_third"),
    ("untrained_floor_s1", "random_DINOv2-B_s0_final", "random_ResNet50_s1_third"),
    ("DINOv2-B_vs_pixels", "DINOv2-B_final", "pixels"),
    ("ResNet50_vs_pixels", "ResNet50_third", "pixels"),
]
"""DINOv2-B has one twin seed and ResNet50-third has two, so the matched floor is the one encoder
pair crossed with each available twin seed; both are reported rather than averaged here."""

MAX_PAIRS = 200_000
"""Frame pairs entering a rank correlation, chosen once by an even stride through the sorted list
of patient-disjoint pairs. Three million pairs ranked 21 times per ring per model pair is hours of
sorting for a third decimal place nobody reads; the stride is deterministic, so a rerun returns
the same number."""


def gram(features: np.ndarray) -> np.ndarray:
    rows = np.asarray(features, dtype=np.float64)
    rows = rows - rows.mean(axis=0, keepdims=True)
    return rows @ rows.T


def hsic_unbiased(left: np.ndarray, right: np.ndarray) -> float:
    """Song et al.'s unbiased HSIC. Both Gram matrices arrive with their diagonals still in."""
    count = left.shape[0]
    if count < 4:
        return float("nan")
    k = left.copy()
    l = right.copy()
    np.fill_diagonal(k, 0.0)
    np.fill_diagonal(l, 0.0)
    total = float((k * l).sum())
    both = float(k.sum()) * float(l.sum()) / ((count - 1) * (count - 2))
    cross = float(k.sum(axis=0) @ l.sum(axis=0)) * 2.0 / (count - 2)
    return (total + both - cross) / (count * (count - 3))


def debiased_cka(left: np.ndarray, right: np.ndarray) -> float:
    numerator = hsic_unbiased(left, right)
    scale = hsic_unbiased(left, left) * hsic_unbiased(right, right)
    if not np.isfinite(numerator) or scale <= 0:
        return float("nan")
    return float(numerator / np.sqrt(scale))


def dissimilarity(features: np.ndarray) -> np.ndarray:
    """1 minus the correlation between two frames' feature vectors."""
    rows = np.asarray(features, dtype=np.float64)
    rows = rows - rows.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    rows = rows / norm
    return 1.0 - (rows @ rows.T)


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3:
        return float("nan")
    from scipy.stats import rankdata
    a = rankdata(left)
    b = rankdata(right)
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 0 else float("nan")


def choose_pairs(patient: np.ndarray, limit: int = MAX_PAIRS) -> tuple:
    """Indices of frame pairs from different patients, thinned by an even stride."""
    count = len(patient)
    upper_i, upper_j = np.triu_indices(count, k=1)
    different = patient[upper_i] != patient[upper_j]
    upper_i, upper_j = upper_i[different], upper_j[different]
    if len(upper_i) > limit:
        step = len(upper_i) / float(limit)
        take = np.floor(np.arange(limit) * step).astype(np.int64)
        upper_i, upper_j = upper_i[take], upper_j[take]
    return upper_i, upper_j


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--means", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    ap.add_argument("--reports", default="",
                    help="R4 radial_decoding JSONs. When given, each ring is marked with whether "
                         "the trained scanner probe is above 0.95 there, because agreement "
                         "between two probes that are both near ceiling is trivial.")
    ap.add_argument("--scanner-ceiling", type=float, default=0.95)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial, radial_decoding
    from representation_analysis.resampling import Resampler

    began = time.time()
    config = Config()
    config.apply_threads()
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    labels = radial.bin_labels()

    wanted = sorted({stem for _, left, right in PAIRS for stem in (left, right)})
    store = {}
    for stem in wanted:
        path = Path(args.means) / ("%s.npz" % stem)
        if not path.exists():
            print("missing %s, pairs using it will be skipped" % stem, flush=True)
            continue
        with np.load(path, allow_pickle=True) as got:
            store[stem] = {"means": got["means"], "counts": got["counts"],
                           "patient": got["patient"], "row": got["row"]}
    if not store:
        raise SystemExit("no bin means in %s" % args.means)

    reference = next(iter(store.values()))
    patient_all = reference["patient"]
    per_bin = {}

    for position, label in enumerate(labels):
        shared = np.ones(len(patient_all), dtype=bool)
        for stem in store:
            shared &= store[stem]["counts"][:, position] > 0
        if shared.sum() < radial_decoding.MIN_FRAMES_FOR_PROBE:
            per_bin[label] = {"measured": False, "n_frames": int(shared.sum()),
                              "why": "fewer than %d frames shared by every arm"
                                     % radial_decoding.MIN_FRAMES_FOR_PROBE}
            continue
        patient = patient_all[shared]
        pair_i, pair_j = choose_pairs(patient, args.max_pairs)

        grams, rdms, reliability = {}, {}, {}
        for stem in store:
            block = store[stem]["means"][shared, position].astype(np.float64)
            grams[stem] = gram(block)
            rdms[stem] = dissimilarity(block)
            odd = dissimilarity(block[:, 0::2])
            even = dissimilarity(block[:, 1::2])
            reliability[stem] = spearman(odd[pair_i, pair_j], even[pair_i, pair_j])

        deletions = list(resampler.leave_one_group_out(patient))
        entry = {"measured": True, "n_frames": int(shared.sum()),
                 "n_patients": int(np.unique(patient).size),
                 "n_pairs_used": int(len(pair_i)),
                 "split_half_reliability": {k: float(v) for k, v in reliability.items()},
                 "pairs": {}}

        for name, left, right in PAIRS:
            if left not in store or right not in store:
                continue
            cka_point = debiased_cka(grams[left], grams[right])
            rsa_point = spearman(rdms[left][pair_i, pair_j], rdms[right][pair_i, pair_j])
            cka_replicates, rsa_replicates = [], []
            for keep in deletions:
                mask = np.zeros(len(patient), dtype=bool)
                mask[keep] = True
                cka_replicates.append(debiased_cka(grams[left][np.ix_(keep, keep)],
                                                   grams[right][np.ix_(keep, keep)]))
                held = mask[pair_i] & mask[pair_j]
                if held.sum() >= 3:
                    rsa_replicates.append(spearman(rdms[left][pair_i[held], pair_j[held]],
                                                   rdms[right][pair_i[held], pair_j[held]]))
            ceiling = float(np.sqrt(max(reliability[left], 0.0) * max(reliability[right], 0.0)))
            entry["pairs"][name] = {
                "left": left, "right": right,
                "cka_debiased": Resampler.jackknife(cka_point, cka_replicates).as_dict(),
                "rsa_patient_disjoint": Resampler.jackknife(rsa_point, rsa_replicates).as_dict(),
                "reliability_ceiling": ceiling,
                "rsa_over_ceiling": float(rsa_point / ceiling) if ceiling > 0 else float("nan")}
        per_bin[label] = entry
        print("%-14s %5d frames  encoders CKA %.3f  RSA %.3f  ceiling %.3f  %.1fs"
              % (label, int(shared.sum()),
                 entry["pairs"].get("encoders", {}).get("cka_debiased", {}).get("point",
                                                                                float("nan")),
                 entry["pairs"].get("encoders", {}).get("rsa_patient_disjoint", {}).get(
                     "point", float("nan")),
                 entry["pairs"].get("encoders", {}).get("reliability_ceiling", float("nan")),
                 time.time() - began), flush=True)

    # Item 9: mark, do not change. Agreement in a ring where the scanner probe is already at
    # ceiling can be high for a reason that has nothing to do with representation -- two probes
    # that are both right on nearly every frame agree on nearly every frame. The measure itself
    # is untouched; this only tells a reader which rings cannot carry the usual reading.
    scanner_ceiling = {}
    if args.reports:
        trained = [p for p in sorted(Path(args.reports).glob("*.json"))
                   if not p.stem.startswith("random") and p.stem != "pixels"]
        for label in labels:
            values = []
            for path in trained:
                block = json.loads(path.read_text())["per_bin"].get(label, {})
                if block.get("measured") and block.get("scanner", {}).get("point") is not None:
                    point = block["scanner"]["point"]
                    # The reports carry the CHANCE-CORRECTED value; the 0.95 threshold is on
                    # raw balanced accuracy, so it is converted rather than compared directly.
                    if point == point:
                        values.append(point * (1.0 - 1.0 / 3.0) + 1.0 / 3.0)
            if values:
                scanner_ceiling[label] = {
                    "median_scanner_balanced_accuracy": round(float(np.median(values)), 4),
                    "n_trained_arms": len(values),
                    "above_ceiling": bool(np.median(values) > args.scanner_ceiling)}
        for label, mark in scanner_ceiling.items():
            if label in per_bin:
                per_bin[label]["scanner_above_ceiling"] = mark["above_ceiling"]

    report = {"design": __doc__, "commit": args.commit, "provenance": config.provenance(),
              "arms": sorted(store), "pairs_defined": [name for name, _, _ in PAIRS],
              "scanner_ceiling_threshold": float(args.scanner_ceiling),
              "scanner_ceiling_per_bin": scanner_ceiling,
              "scanner_ceiling_note": ("rings marked above_ceiling are ones where the trained "
                                       "scanner probe is already above %.2f raw balanced "
                                       "accuracy; agreement there can be trivial for the scanner "
                                       "and should not be read as representational convergence. "
                                       "No measure was changed." % args.scanner_ceiling),
              "max_pairs": int(args.max_pairs), "per_bin": per_bin,
              "seconds": round(time.time() - began, 1)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\nwrote %s in %.1fs" % (out, time.time() - began), flush=True)


if __name__ == "__main__":
    main()
