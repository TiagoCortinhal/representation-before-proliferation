#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Probe-free model RSA per ring, from the pass-1 ring vectors.

No probe is fitted anywhere. Each arm's ring vector set -- one averaged token vector per frame per
ring, as written by ``run_radial_decoding.py`` into ``results/radial_means/<arm>.npz`` -- is turned
into a frame-by-frame Euclidean distance matrix and correlated against two binary model matrices:

* **same-scanner**  dissimilarity 0 for a pair from one machine, 1 otherwise
* **same-sub-plane** dissimilarity 0 for a pair at one section level, 1 otherwise

Dissimilarity rather than similarity, so a positive correlation means "pairs that differ on this
factor sit further apart", which is the direction the distance matrix is in.

Four readings per arm, ring and space, all Spearman and all partial:

1. scanner, holding sub-plane fixed
2. sub-plane, holding scanner fixed
3. scanner, holding sub-plane AND the pixel distance matrix fixed
4. sub-plane, holding scanner AND the pixel distance matrix fixed

Readings 3 and 4 are undefined for the ``pixels`` arm itself -- partialling a matrix out of itself
-- and are written as null for it rather than as a number.

**Two spaces, from one SVD per arm per ring**, the convention ``cka_grid.py`` uses: standardise the
ring vectors over the supported frames, one full-solver SVD in float64, then
``whitened_150 = U sqrt(n-1)`` and ``unscaled_150 = U S``. The SVD is fitted on the ring's
supported frames before subsampling, so every draw reads the same basis; the basis uses no labels.

**Scanner balance.** Each scanner is subsampled without replacement to the smallest scanner in that
ring, 20 draws, seeds 0..19. Sub-plane is NOT balanced -- the request balances scanner -- so
sub-plane stays at 1395 / 646 / 522 overall and that imbalance is part of why the partial
correlations rather than the raw ones are the reported quantity.

**Support.** A frame supports a ring when ``counts > 0`` there. A ring is reported only when all
three scanners have at least 100 supporting frames. On this cohort ``beyond_2.50`` fails that rule
(Aloka 84), which is the same bin ``r5b_onframe_rings`` blanks, and it is computed but marked
unreportable rather than silently dropped.

**Trained minus twin** is per encoder against its own assigned twin from the R3 ``TWIN`` map, then
averaged over the nine. Three encoders share one twin (SAM and MedSAM take ``random_SAM_s0_neck``,
MAE-B and Sup-ViT-B take ``random_MAE-B_s0_final``), so the nine-encoder twin mean counts those
twins more than once; the mean over the seven DISTINCT twin arms is reported beside it.

Patient jackknife: 20 delete-one patient groups, seed 0. Inside each replicate the draws are
rebuilt on the retained frames and rebalanced to the new per-ring minimum, with **5 draws rather
than 20** -- the draw average controls subsampling noise and the jackknife controls patient noise,
and 21 full 20-draw passes is four hours of wall clock for an interval that does not move.

CPU only. Reads ``radial_means`` and nothing else; writes one json.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

WIDTH = 150
DRAWS = 20
JACK_DRAWS = 5
JACK_GROUPS = 20
SEED = 0
MIN_PER_SCANNER = 100
SCANNERS = ("Aloka", "Voluson E6", "Voluson S10")

ENCODERS = ["ConvNeXt-B_third", "DINOv2-B_final", "DINOv2_final", "MAE-B_final", "MedSAM_neck",
            "RAD-DINO_final", "ResNet50_third", "SAM_neck", "Sup-ViT-B_final"]
TWIN = {"ConvNeXt-B_third": "random_ConvNeXt-B_s0_third",
        "DINOv2-B_final": "random_DINOv2-B_s0_final",
        "DINOv2_final": "random_DINOv2_s0_final",
        "MAE-B_final": "random_MAE-B_s0_final",
        "MedSAM_neck": "random_SAM_s0_neck",
        "RAD-DINO_final": "random_RAD-DINO_s0_final",
        "ResNet50_third": "random_ResNet50_s0_third",
        "SAM_neck": "random_SAM_s0_neck",
        "Sup-ViT-B_final": "random_MAE-B_s0_final"}
PIXELS = "pixels"


def spaces_for(x: np.ndarray) -> dict:
    """Standardise, one SVD, both widths. ``cka_grid``'s construction."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(0, keepdims=True)
    x = x / np.clip(x.std(0, keepdims=True, ddof=0), 1e-12, None)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    k = min(WIDTH, int((s > s[0] * 1e-8).sum()))
    return {"whitened_150": np.ascontiguousarray(u[:, :k] * np.sqrt(len(x) - 1)),
            "unscaled_150": np.ascontiguousarray(u[:, :k] * s[:k]), "k": k}


def partial_spearman(ranked_y: np.ndarray, ranked_x: np.ndarray, design: np.ndarray) -> float:
    """Spearman partial correlation, from already-ranked vectors and a ranked control design.

    ``design`` carries an intercept column and one column per control, already rank-transformed,
    because the controls are shared by every arm in a draw and ranking them per arm was the whole
    cost of this function. ``design`` of ``None`` is plain Spearman.
    """
    if design is None:
        a, b = ranked_y - ranked_y.mean(), ranked_x - ranked_x.mean()
    else:
        stacked = np.column_stack([ranked_y, ranked_x])
        coefficients, *_ = np.linalg.lstsq(design, stacked, rcond=None)
        residual = stacked - design @ coefficients
        a, b = residual[:, 0], residual[:, 1]
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denominator) if denominator > 0 else float("nan")


def different_pairs(codes: np.ndarray, upper) -> np.ndarray:
    """Condensed 0/1 dissimilarity: 1 where a pair differs on ``codes``. Vectorised on purpose --
    ``pdist`` with a Python callback over 250k pairs is the slowest line in this file."""
    return (codes[:, None] != codes[None, :])[upper].astype(np.float64)


def balanced_draw(scanner: np.ndarray, rows: np.ndarray, seed: int) -> np.ndarray:
    """Positions into ``rows``, each scanner cut to the smallest scanner present."""
    rng = np.random.default_rng(seed)
    per = {s: np.flatnonzero(scanner[rows] == s) for s in SCANNERS}
    size = min(len(v) for v in per.values())
    return np.sort(np.concatenate([rng.choice(v, size, replace=False) for v in per.values()]))


def ring_block(args_tuple) -> tuple:
    ring_index, label, cache, arms, jack_groups = args_tuple
    started = time.time()
    loaded = {}
    for arm in arms:
        with np.load(os.path.join(cache, arm + ".npz"), allow_pickle=True) as z:
            loaded[arm] = {"means": z["means"][:, ring_index, :].astype(np.float64),
                           "counts": z["counts"][:, ring_index]}
            meta = {k: z[k] for k in ("scanner", "subplane", "patient", "row")}

    scanner, subplane, patient = meta["scanner"], meta["subplane"], meta["patient"]
    scanner_code = np.unique(scanner, return_inverse=True)[1]
    subplane_code = np.unique(subplane, return_inverse=True)[1]
    support = loaded[arms[0]]["counts"] > 0
    for arm in arms:
        support &= loaded[arm]["counts"] > 0
    rows = np.flatnonzero(support)
    per_scanner = {s: int((scanner[rows] == s).sum()) for s in SCANNERS}
    reportable = all(v >= MIN_PER_SCANNER for v in per_scanner.values())

    out = {"label": label, "n_supported": int(rows.size), "per_scanner": per_scanner,
           "reportable": bool(reportable),
           "support_rule": "at least %d supporting frames per scanner" % MIN_PER_SCANNER,
           "balanced_size_per_scanner": int(min(per_scanner.values())) if rows.size else 0}

    built = {arm: spaces_for(loaded[arm]["means"][rows]) for arm in arms}
    out["components"] = {arm: built[arm]["k"] for arm in arms}

    def measure(keep_rows: np.ndarray, n_draws: int, with_pixel: bool) -> dict:
        """Mean over draws of the partial correlations, per arm and space."""
        local = np.flatnonzero(np.isin(rows, keep_rows))
        acc = {arm: {sp: {k: [] for k in ("scanner", "subplane",
                                          "scanner_pixel_out", "subplane_pixel_out")}
                     for sp in ("whitened_150", "unscaled_150")} for arm in arms}
        for draw in range(n_draws):
            picked = local[balanced_draw(scanner, rows[local], SEED + draw)]
            if picked.size < 3 * MIN_PER_SCANNER // 10:
                continue
            upper = np.triu_indices(picked.size, 1)
            scanner_diff = different_pairs(scanner_code[rows][picked], upper)
            plane_diff = different_pairs(subplane_code[rows][picked], upper)
            ranked_scanner, ranked_plane = rankdata(scanner_diff), rankdata(plane_diff)
            ones = np.ones(ranked_scanner.size)
            on_plane = np.column_stack([ones, ranked_plane])
            on_scanner = np.column_stack([ones, ranked_scanner])
            for sp in ("whitened_150", "unscaled_150"):
                if with_pixel:
                    ranked_pixel = rankdata(pdist(built[PIXELS][sp][picked]))
                    on_plane_pixel = np.column_stack([ones, ranked_plane, ranked_pixel])
                    on_scanner_pixel = np.column_stack([ones, ranked_scanner, ranked_pixel])
                for arm in arms:
                    ranked_d = rankdata(pdist(built[arm][sp][picked]))
                    acc[arm][sp]["scanner"].append(
                        partial_spearman(ranked_d, ranked_scanner, on_plane))
                    acc[arm][sp]["subplane"].append(
                        partial_spearman(ranked_d, ranked_plane, on_scanner))
                    if with_pixel and arm != PIXELS:
                        acc[arm][sp]["scanner_pixel_out"].append(
                            partial_spearman(ranked_d, ranked_scanner, on_plane_pixel))
                        acc[arm][sp]["subplane_pixel_out"].append(
                            partial_spearman(ranked_d, ranked_plane, on_scanner_pixel))
        return {arm: {sp: {k: (float(np.mean(v)) if v else None) for k, v in d.items()}
                      for sp, d in a.items()} for arm, a in acc.items()}

    out["per_arm"] = measure(rows, DRAWS, with_pixel=True)

    def trained_minus_twin(block: dict) -> dict:
        diff = {}
        for sp in ("whitened_150", "unscaled_150"):
            for key in ("scanner", "subplane", "scanner_pixel_out", "subplane_pixel_out"):
                values = []
                for enc in ENCODERS:
                    a, b = block[enc][sp][key], block[TWIN[enc]][sp][key]
                    if a is not None and b is not None:
                        values.append(a - b)
                diff.setdefault(sp, {})[key] = float(np.mean(values)) if values else None
        return diff

    out["trained_minus_twin"] = trained_minus_twin(out["per_arm"])

    replicates = {}
    for group in jack_groups:
        keep = rows[~np.isin(patient[rows], group)]
        block = measure(keep, JACK_DRAWS, with_pixel=True)
        d = trained_minus_twin(block)
        for sp, inner in d.items():
            for key, value in inner.items():
                replicates.setdefault(sp, {}).setdefault(key, []).append(value)
    interval = {}
    for sp, inner in replicates.items():
        for key, values in inner.items():
            clean = [v for v in values if v is not None and np.isfinite(v)]
            point = out["trained_minus_twin"][sp][key]
            if len(clean) < 2 or point is None:
                interval.setdefault(sp, {})[key] = {"point": point, "ci95": None,
                                                    "n_replicates": len(clean)}
                continue
            g = len(clean)
            spread = float(np.sum((np.array(clean) - np.mean(clean)) ** 2))
            se = float(np.sqrt((g - 1) / g * spread))
            interval.setdefault(sp, {})[key] = {
                "point": float(point), "standard_error": se, "n_replicates": g,
                "ci95": [float(point - 1.96 * se), float(point + 1.96 * se)],
                "excludes_zero": bool(abs(point) > 1.96 * se)}
    out["trained_minus_twin_jackknife"] = interval
    out["seconds"] = time.time() - started
    return label, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--means", required=True, type=Path)
    ap.add_argument("--commit", default="")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    distinct_twins = sorted(set(TWIN.values()))
    arms = ENCODERS + distinct_twins + [PIXELS]
    missing = [a for a in arms if not (args.means / (a + ".npz")).exists()]
    if missing:
        raise SystemExit("missing ring-vector files: %s" % missing)

    with np.load(args.means / (ENCODERS[0] + ".npz"), allow_pickle=True) as z:
        labels = [str(x) for x in z["labels"]]
        patient = z["patient"]

    rng = np.random.default_rng(SEED)
    unique = np.unique(patient)
    shuffled = rng.permutation(unique)
    jack_groups = [np.sort(g) for g in np.array_split(shuffled, JACK_GROUPS)]

    print("host %s | %d arms (%d encoders, %d distinct twins, pixels) | %d rings | %d patients"
          % (socket.gethostname(), len(arms), len(ENCODERS), len(distinct_twins), len(labels),
             len(unique)), flush=True)

    jobs = [(i, lab, str(args.means), arms, jack_groups) for i, lab in enumerate(labels)]
    if args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(min(args.workers, len(jobs))) as pool:
            results = pool.map(ring_block, jobs)
    else:
        results = [ring_block(j) for j in jobs]

    rings = {}
    for label, block in results:
        rings[label] = block
        print("  %-14s supported %5d  balanced %4d/scanner  reportable %-5s  %.0fs"
              % (label, block["n_supported"], block["balanced_size_per_scanner"],
                 block["reportable"], block["seconds"]), flush=True)

    report = {
        "design": __doc__, "commit": args.commit, "host": socket.gethostname(),
        "means_dir": str(args.means),
        "encoders": ENCODERS, "twin_of": TWIN, "distinct_twins": distinct_twins,
        "pixels_arm": PIXELS,
        "draws": DRAWS, "jackknife_draws": JACK_DRAWS, "jackknife_groups": JACK_GROUPS,
        "seed": SEED, "width": WIDTH, "min_per_scanner": MIN_PER_SCANNER,
        "twin_sharing_note": ("SAM_neck and MedSAM_neck share random_SAM_s0_neck; MAE-B_final and "
                              "Sup-ViT-B_final share random_MAE-B_s0_final. The nine-encoder twin "
                              "mean therefore counts those two twins twice; the seven-distinct-twin "
                              "mean is reported beside it."),
        "rings": rings,
    }

    for sp in ("whitened_150", "unscaled_150"):
        per_ring = {}
        for label, block in rings.items():
            arm_block = block["per_arm"]
            entry = {}
            for key in ("scanner", "subplane", "scanner_pixel_out", "subplane_pixel_out"):
                enc = [arm_block[e][sp][key] for e in ENCODERS if arm_block[e][sp][key] is not None]
                twin_nine = [arm_block[TWIN[e]][sp][key] for e in ENCODERS
                             if arm_block[TWIN[e]][sp][key] is not None]
                twin_distinct = [arm_block[t][sp][key] for t in distinct_twins
                                 if arm_block[t][sp][key] is not None]
                entry[key] = {
                    "encoders_mean_of_nine": float(np.mean(enc)) if enc else None,
                    "twins_mean_over_nine_assignments": (float(np.mean(twin_nine))
                                                         if twin_nine else None),
                    "twins_mean_over_seven_distinct": (float(np.mean(twin_distinct))
                                                       if twin_distinct else None),
                    "pixels": arm_block[PIXELS][sp][key]}
            entry["reportable"] = block["reportable"]
            per_ring[label] = entry
        report.setdefault("summary", {})[sp] = per_ring

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=lambda o: None))

    for sp in ("whitened_150", "unscaled_150"):
        print("\n==== %s ====" % sp)
        print("%-14s %8s %8s %8s   %8s %8s %8s   %9s" %
              ("ring", "enc.sca", "twn.sca", "pix.sca", "enc.pln", "twn.pln", "pix.pln", "t-t sca"))
        for label, e in report["summary"][sp].items():
            if not e["reportable"]:
                print("%-14s  (not reportable: support below %d per scanner)"
                      % (label, MIN_PER_SCANNER))
                continue
            j = rings[label]["trained_minus_twin_jackknife"].get(sp, {}).get("scanner", {})
            def f(v):
                return "%8.4f" % v if v is not None else "       -"
            print("%-14s %s %s %s   %s %s %s   %s" % (
                label, f(e["scanner"]["encoders_mean_of_nine"]),
                f(e["scanner"]["twins_mean_over_nine_assignments"]), f(e["scanner"]["pixels"]),
                f(e["subplane"]["encoders_mean_of_nine"]),
                f(e["subplane"]["twins_mean_over_nine_assignments"]), f(e["subplane"]["pixels"]),
                ("%+.4f%s" % (j.get("point"), "*" if j.get("excludes_zero") else " ")
                 if j.get("point") is not None else "        -")))
    print("\nwrote %s" % args.out)


if __name__ == "__main__":
    main()
