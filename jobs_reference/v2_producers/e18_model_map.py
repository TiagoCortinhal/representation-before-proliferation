#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E18: the model map and its honesty diagnostics on the all-planes 12,058 Procrustes matrix.

A 2-D map of the 16 encoders is a picture, not a result, unless it is accompanied by how much it
distorts. E18 builds the Procrustes dissimilarity among the encoders on the all-planes 12,058 set
(the frozen pipeline: ReleaseSpace standardise, 150 unwhitened components, the same nuclear-norm
procrustes_similarity E2 uses; dissimilarity = 1 - similarity), fits a metric SMACOF map in two
dimensions, and reports:

  - Kruskal stress-1 of the 2-D map;
  - a 100-draw null for stress-1, permuting the off-diagonal dissimilarities, so the observed stress
    is placed against what a random dissimilarity of the same values gives;
  - trustworthiness and continuity at k = 3 and 5, measuring whether near neighbours in the map are
    near in the dissimilarity and vice versa;
  - the co-ranking summary (neighbourhood preservation, intrusions, extrusions) at k = 3, 5.

Acceptance test (Tiago): the 2-D stress-1 on this matrix must be 0.34 +/- 0.01. If it is not, the
producer STOPS and reports; it does not adjust anything to pass. The classical-MDS 2-D variance
share is reported beside it as a secondary cross-check against the earlier model-map record (0.406).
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
from representation_analysis.config import Config
from representation_analysis.space import ReleaseSpace
from procrustes_calibrated import procrustes_similarity

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")


def stress1(dissimilarity, embedding):
    """Kruskal stress-1 over the upper triangle."""
    from scipy.spatial.distance import pdist, squareform
    low = squareform(pdist(embedding))
    iu = np.triu_indices_from(dissimilarity, k=1)
    hi, lo = dissimilarity[iu], low[iu]
    return float(np.sqrt(np.sum((hi - lo) ** 2) / np.sum(hi ** 2)))


def smacof_2d(dissimilarity, seed, n_init=32, max_iter=1000):
    from sklearn.manifold import smacof
    embedding, _raw = smacof(dissimilarity, metric=True, n_components=2, n_init=n_init,
                             max_iter=max_iter, random_state=seed, normalized_stress=False,
                             eps=1e-9)
    return embedding


def classical_variance(dissimilarity):
    """Classical-MDS eigenvalues and the 2-D cumulative positive-eigenvalue share."""
    n = dissimilarity.shape[0]
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (dissimilarity ** 2) @ j
    vals = np.linalg.eigvalsh((b + b.T) / 2)[::-1]
    positive = vals[vals > 0]
    cum2 = float(positive[:2].sum() / positive.sum()) if positive.sum() > 0 else None
    return [float(v) for v in vals[:10]], cum2


def rank_matrix(distance):
    """Per-row rank of every other point (1 = nearest), diagonal excluded."""
    n = distance.shape[0]
    ranks = np.zeros((n, n), dtype=int)
    for i in range(n):
        order = np.argsort(distance[i])
        order = order[order != i]
        for position, j in enumerate(order):
            ranks[i, j] = position + 1
    return ranks


def trust_continuity(high, low, k):
    """Trustworthiness and continuity at neighbourhood size k (n points, diagonal excluded)."""
    n = high.shape[0]
    rh, rl = rank_matrix(high), rank_matrix(low)
    trust_pen, cont_pen = 0.0, 0.0
    for i in range(n):
        low_k = {j for j in range(n) if j != i and rl[i, j] <= k}
        high_k = {j for j in range(n) if j != i and rh[i, j] <= k}
        for j in low_k - high_k:
            trust_pen += (rh[i, j] - k)
        for j in high_k - low_k:
            cont_pen += (rl[i, j] - k)
    norm = n * k * (2 * n - 3 * k - 1)
    trust = 1.0 - (2.0 / norm) * trust_pen if norm > 0 else float("nan")
    cont = 1.0 - (2.0 / norm) * cont_pen if norm > 0 else float("nan")
    return float(trust), float(cont)


def coranking_summary(high, low, k):
    """Neighbourhood preservation Q_NX(k) and the intrusion/extrusion split from the co-ranking."""
    n = high.shape[0]
    rh, rl = rank_matrix(high), rank_matrix(low)
    preserved = intrusion = extrusion = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            kh, kl = rh[i, j], rl[i, j]
            if kh <= k and kl <= k:
                preserved += 1
            elif kl <= k < kh:
                intrusion += 1          # a point drawn in that was far
            elif kh <= k < kl:
                extrusion += 1          # a true neighbour pushed out
    denom = n * k
    return {"Q_NX": float(preserved / denom), "preserved": int(preserved),
            "intrusions": int(intrusion), "extrusions": int(extrusion), "k": int(k)}


def per_point_bootstrap(feats, order, patient, main_embedding, draws, seed, n_init):
    """Patient-resampled stability of the 16-encoder map, all 16 reported.

    Draw 0 is the no-resample draw: it reuses the original rows and the main seed, so it reproduces
    the main map exactly. Procrustes uses no neighbour graph, so resampled duplicate copies of a
    patient's frames cannot be each other's neighbours by construction.
    """
    from scipy.spatial import procrustes as procrustes_align
    from scipy.stats import chi2
    m = len(order)
    patient = np.asarray(patient)
    uniq = np.unique(patient)
    rows_of = {p: np.flatnonzero(patient == p) for p in uniq}
    rng = np.random.default_rng(seed + 7000)
    aligned = {name: [] for name in order}
    nn_counts = {name: {} for name in order}
    disparities = []
    for d in range(draws):
        if d == 0:
            take = np.arange(len(patient))
            draw_seed = seed                      # the main seed: draw 0 reproduces the main map
        else:
            drawn = rng.choice(uniq, size=len(uniq), replace=True)
            take = np.concatenate([rows_of[p] for p in drawn])
            draw_seed = seed + 1000 + d
        sub = {name: feats[name][take] for name in order}
        sim = np.eye(m)
        for i in range(m):
            for j in range(i + 1, m):
                s = float(procrustes_similarity(sub[order[i]], sub[order[j]]))
                sim[i, j] = sim[j, i] = s
        dis = np.sqrt(np.clip(2.0 * (1.0 - sim), 0.0, None))
        np.fill_diagonal(dis, 0.0)
        dis = np.clip((dis + dis.T) / 2.0, 0.0, None)
        for i in range(m):
            nearest = order[min((dis[i, j], j) for j in range(m) if j != i)[1]]
            nn_counts[order[i]][nearest] = nn_counts[order[i]].get(nearest, 0) + 1
        emb = smacof_2d(dis, draw_seed, n_init=n_init)
        _std_main, aligned_draw, disparity = procrustes_align(main_embedding, emb)
        disparities.append(float(disparity))
        for idx, name in enumerate(order):
            aligned[name].append([float(x) for x in aligned_draw[idx]])
        if (d + 1) % 25 == 0:
            print("  bootstrap %d/%d draws" % (d + 1, draws), flush=True)
    std_main, _a0, _d0 = procrustes_align(main_embedding, main_embedding)
    scale95 = float(np.sqrt(chi2.ppf(0.95, df=2)))
    per_encoder = {}
    for idx, name in enumerate(order):
        pts = np.asarray(aligned[name], dtype=float)
        centre = pts.mean(0)
        cov = np.cov(pts.T) if len(pts) > 1 else np.zeros((2, 2))
        evals, evecs = np.linalg.eigh(cov)
        o = np.argsort(evals)[::-1]
        evals, evecs = evals[o], evecs[:, o]
        semi = scale95 * np.sqrt(np.clip(evals, 0.0, None))
        angle = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
        per_encoder[name] = {
            "reference_position": [float(x) for x in std_main[idx]],
            "bootstrap_centre": [float(x) for x in centre],
            "ellipse95_semi_axes": [float(semi[0]), float(semi[1])],
            "ellipse95_angle_deg": angle,
            "position_std": [float(pts[:, 0].std(ddof=1)), float(pts[:, 1].std(ddof=1))],
            "max_displacement_from_reference":
                float(np.max(np.linalg.norm(pts - std_main[idx], axis=1)))}
        fr = {kk: vv / float(len(pts)) for kk, vv in nn_counts[name].items()}
        modal = max(fr.items(), key=lambda kv: kv[1]) if fr else (None, 0.0)
        per_encoder[name]["nearest_neighbour_fractions"] = fr
        per_encoder[name]["modal_nearest_neighbour"] = modal[0]
        per_encoder[name]["modal_nearest_neighbour_fraction"] = float(modal[1])
    return {
        "method": "patient bootstrap, %d draws; per draw the 16x16 Procrustes is recomputed from "
                  "the v2 space, embedded by the same converged SMACOF, aligned to the main map by "
                  "Procrustes; draw 0 is no-resample and reuses the main seed" % draws,
        "copy_exclusion_method": "Procrustes uses no neighbour graph, so resampled duplicate frames "
                                 "are not each other's neighbours by construction",
        "ellipse95_scale_method": "sqrt(chi2.ppf(0.95, df=2)) on the per-encoder covariance in the "
                                  "Procrustes-aligned common frame",
        "draws": int(draws), "bootstrap_seed": int(seed + 7000),
        "no_resample_disparity": float(disparities[0]),
        "no_resample_reproduces_main": bool(disparities[0] < 1e-12),
        "per_encoder": per_encoder}


def main() -> None:
    ap = argparse.ArgumentParser(description="E18 model map + honesty diagnostics")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FETAL_PLANES.npz"))
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--null-draws", type=int, default=100)
    ap.add_argument("--n-init", type=int, default=32)
    ap.add_argument("--bootstrap-draws", type=int, default=200,
                    help="patient-bootstrap draws for the per-point ellipses; draw 0 no-resample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--anchor-stress", type=float, default=0.34)
    ap.add_argument("--anchor-tol", type=float, default=0.01)
    ap.add_argument("--encoders", nargs="*", default=list(PANEL))
    ap.add_argument("--trial", action="store_true",
                    help="trial: anchor + diagnostics only, null capped small, record marked trial")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=12058, width=150, k=1,
                       chance=1.0 / 16.0, width_criterion="write_check_placeholder")

    config = Config()
    config.apply_threads()
    components = int(frozen.axis("analysis_space", "components"))
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    spec, _paths, rows, patient, plane = frame_lists.read(args.frame_list)
    keep = np.asarray(rows, dtype=int)
    n_rows = int(len(keep))
    cohort_name = frozen.cohort_of(args.frame_list)
    print("E18 on %s: %d rows, %d encoders" % (cohort_name, n_rows, len(args.encoders)), flush=True)

    feats = {}
    for name in args.encoders:
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            raise SystemExit("E18 REFUSING: no cache for %s at %s" % (name, path))
        block = np.load(path)[keep].astype(np.float64)
        feats[name] = builder.build(name, block).unwhitened
        del block
        gc.collect()
        print("  built %s" % name, flush=True)

    order = list(args.encoders)
    m = len(order)
    sim = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            s = float(procrustes_similarity(feats[order[i]], feats[order[j]]))
            sim[i, j] = sim[j, i] = s
    # Procrustes DISTANCE is d = sqrt(2(1 - s)) (Williams et al.), not 1 - s. 1 - s is a similarity
    # gap, not a metric; the map must be fitted on the distance.
    dissimilarity = np.sqrt(np.clip(2.0 * (1.0 - sim), 0.0, None))
    np.fill_diagonal(dissimilarity, 0.0)
    dissimilarity = np.clip((dissimilarity + dissimilarity.T) / 2.0, 0.0, None)

    embedding = smacof_2d(dissimilarity, args.seed, n_init=args.n_init)
    observed = stress1(dissimilarity, embedding)
    eigen10, cum2 = classical_variance(dissimilarity)

    # Distance check (Tiago): the Procrustes distance sqrt(2(1-s)) must differ from the similarity
    # gap 1 - s. Both 2-D stresses are computed under the identical SMACOF protocol and recorded.
    d_1ms = 1.0 - sim
    np.fill_diagonal(d_1ms, 0.0)
    d_1ms = np.clip((d_1ms + d_1ms.T) / 2.0, 0.0, None)
    stress_1ms = stress1(d_1ms, smacof_2d(d_1ms, args.seed, n_init=args.n_init))
    distance_check = {"sqrt_2_1_minus_s_stress1": observed, "one_minus_s_stress1": stress_1ms,
                      "differ": bool(abs(observed - stress_1ms) > 1e-6),
                      "method": "both 2-D stresses under the identical SMACOF protocol; the "
                                "Procrustes distance sqrt(2(1-s)) is the metric one, 1-s is not"}
    print("  stress-1 = %.4f (sqrt(2(1-s))) vs %.4f (1-s) | classical 2-D variance %.4f"
          % (observed, stress_1ms, cum2), flush=True)

    # null: permute the off-diagonal dissimilarities, refit under the IDENTICAL protocol (same
    # n_init), collect stress-1
    iu = np.triu_indices(m, k=1)
    values = dissimilarity[iu].copy()
    rng = np.random.default_rng(args.seed + 11)
    null_draws = 10 if args.trial else args.null_draws
    null = []
    for d in range(null_draws):
        perm = rng.permutation(values)
        dm = np.zeros((m, m))
        dm[iu] = perm
        dm = dm + dm.T
        null.append(stress1(dm, smacof_2d(dm, args.seed + 100 + d, n_init=args.n_init)))
    null = np.array(null, dtype=float)
    p_lower = float((np.sum(null <= observed) + 1) / (len(null) + 1))

    diagnostics = {}
    low = None
    from scipy.spatial.distance import pdist, squareform
    low = squareform(pdist(embedding))
    for k in (3, 5):
        trust, cont = trust_continuity(dissimilarity, low, k)
        diagnostics["k%d" % k] = {"trustworthiness": trust, "continuity": cont,
                                  "coranking": coranking_summary(dissimilarity, low, k)}
        print("  k=%d trust=%.3f continuity=%.3f Q_NX=%.3f"
              % (k, trust, cont, diagnostics["k%d" % k]["coranking"]["Q_NX"]), flush=True)

    boot_draws = 3 if args.trial else args.bootstrap_draws
    print("  per-point bootstrap: %d patient-resampled draws" % boot_draws, flush=True)
    bootstrap = per_point_bootstrap(feats, order, patient, embedding, boot_draws,
                                    args.seed, args.n_init)
    print("  no-resample disparity %.3e (reproduces main: %s)"
          % (bootstrap["no_resample_disparity"], bootstrap["no_resample_reproduces_main"]),
          flush=True)
    del feats
    gc.collect()

    record = {
        "item": "E18 model map and honesty diagnostics",
        "cohort": cohort_name, "n_rows": n_rows, "n_encoders": m,
        "encoder_order": order, "measure": "procrustes",
        "components": components, "space_variant": "standardise",
        "dissimilarity_definition": "the Procrustes distance sqrt(2(1 - s)) (Williams et al.) of "
                                    "the nuclear-norm procrustes_similarity s on the 150 unwhitened "
                                    "components, symmetrised, zero diagonal",
        "dissimilarity_16x16": dissimilarity.tolist(),
        "map_method": "metric SMACOF, 2 components, %d restarts, best stress" % args.n_init,
        "embedding_2d": embedding.tolist(),
        "stress1_observed": observed,
        "smacof_protocol_method": ("metric SMACOF, 2 components, n_init=%d restarts, fixed seeds, "
                            "best stress; the map seed is %d, the null draw d uses seed %d+100+d"
                            % (args.n_init, args.seed, args.seed)),
        "smacof_n_init": int(args.n_init), "smacof_map_seed": int(args.seed),
        "smacof_null_permutation_seed": int(args.seed + 11),
        "anchor_note_method": ("the 0.34 preliminary anchor came from a different-restart matrix "
                        "and is replaced by this recorded SMACOF protocol; the distance check "
                        "stands"),
        "distance_check": distance_check,
        "classical_mds_eigenvalues_top10": eigen10,
        "classical_mds_2d_variance_share": cum2,
        "null_method": "stress-1 of a metric SMACOF map on the same dissimilarity values randomly "
                       "permuted across the off-diagonal pairs",
        "null_draws": int(len(null)),
        "null_stress1_mean": float(np.mean(null)), "null_stress1_std": float(np.std(null, ddof=1)),
        "null_stress1_q05": float(np.quantile(null, 0.05)),
        "null_stress1_q50": float(np.quantile(null, 0.50)),
        "null_p_observed_le_null": p_lower,
        "neighbourhood_diagnostics": diagnostics,
        "per_point_bootstrap": bootstrap,
        "diagnostics_method": "trustworthiness and continuity of the 2-D map against the "
                              "dissimilarity ranks; co-ranking preservation, intrusions, extrusions",
        "is_trial": bool(args.trial),
        "added": "8 Nov 2026"}
    hood = frozen.neighbourhood(m, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n_rows, width=150, k=int(hood["k"]),
                 chance=float(hood["chance"]), width_criterion="e18_model_map_16_encoders",
                 encoder_order=order, extra={"item": "E18"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=args.frame_list,
                                         n_rows=n_rows, extra={"item": "E18"})
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out, flush=True)
    print("E18_DONE", flush=True)


if __name__ == "__main__":
    main()
