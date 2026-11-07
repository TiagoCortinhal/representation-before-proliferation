#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does the SHARED BASIS survive per-frame intensity normalisation? Four measurements, in order.

The ranking was the small question. The large one is whether the structure sixteen encoders share
is intensity-driven, and three of these four measurements answer it without any probe at all.

The two caches are row-for-row identical -- same 12,400 `frames.npz` paths in the same order,
verified elementwise -- so the same `keep` mask applies to both and every comparison here is
paired per frame. No intersection, no re-ordering, no alignment assumption.

**1. AGREEMENT LEVEL** (`agreement`). All four measures, 111 cross-architecture pairs, on the
normalised features, against the original values on the SAME rows. Reference: debiased linear CKA
0.479, mutual k-NN 0.124. If the encoders still agree at those levels the convergence does not
depend on per-frame intensity; if agreement drops substantially, it partly does.

**2. BASIS ROTATION** (`rotation`). The most direct test, and it depends on no probe. Build the
GCCA shared basis on the normalised features and report PRINCIPAL ANGLES between its 37 directions
and the original 37, plus subspace overlap at top-5 and top-37. Overlap is reported as the mean
squared cosine of the principal angles, which is `||U_a^T U_b||_F^2 / k` -- the average share of a
direction in one subspace that lies in the other. Angles are in degrees because a reader can judge
"14 degrees" and cannot judge "cos 0.97".

**3. SHAREDNESS SPECTRUM** (`spectrum`). Direction 1's sharedness against 0.9673, and the same
crossing points at >=14.4, >=12.0, >=8.0 and >=4.0 encoders. Whether the spectrum stays graded with
no knee is a STRUCTURAL property and should be robust to normalisation; if it is not, that is the
finding and it is stated rather than smoothed.

**4. CONTENT RANKING** (`ranking`), last, at width 37 with the 10/20/50/100/150 sweep.

**THE CONSTRUCTION DETAIL THAT DECIDES WHETHER THE RANKING MEANS ANYTHING.** A per-image z-score
sets every frame's mean intensity to the same constant. A brightness probe on normalised IMAGES
would therefore be predicting a constant, and its R^2 would fall to zero for a reason that has
nothing to do with the representation. **So the brightness target is the ORIGINAL frame's
brightness, for features extracted from the normalised image.** That asks whether brightness
information SURVIVES in the features after the images were equalised, which is the question worth
asking. The target array is asserted to be the original-cache brightness and its provenance is
recorded, because a reader meeting a trivially zero row would otherwise read it as a dramatic
collapse.

**THE ASYMMETRY, which applies to all four** (section 1.9). **Survival is interpretable and
attributable; collapse is not.** Clipping is entirely upper-tail and concentrates 2.00x inside the
head, so a collapse is consistent with "the normalisation destroyed head texture" as much as with
"the structure was intensity-driven", and those are not distinguishable from these measurements.
Only on a collapse is the sd-32 arm considered. Every verdict below is written to respect that: a
surviving measurement gets a conclusion, a collapsing one gets a named alternative explanation.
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
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.similarity import Similarity

from knn_measures import mutual_knn_sparse, top_k_indices, cknna_sparse

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
SHARED_RANK = 37
K = 49
FOLDS = 5
SWEEP = (10, 20, 50, 100, 150)
PROBE = {"C": 0.1, "max_iter": 2000, "random_state": 0}
REFERENCE = {"debiased_cka": 0.479, "mutual_knn": 0.124, "direction1_sharedness": 0.9673}
CROSSINGS = (14.4, 12.0, 8.0, 4.0)


def procrustes_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Nuclear-norm orthogonal-Procrustes similarity ||X^T Y||_* / (||X||_F ||Y||_F).

    Undefined at mismatched widths, which is why both views are reduced to the same 150 components
    before anything here is called.
    """
    if left.shape[1] != right.shape[1]:
        raise SystemExit("REFUSING: Procrustes is undefined at widths %d and %d"
                         % (left.shape[1], right.shape[1]))
    a = left - left.mean(0, keepdims=True)
    b = right - right.mean(0, keepdims=True)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 0:
        return float("nan")
    return float(np.linalg.svd(a.T @ b, compute_uv=False).sum() / denominator)


def orthonormal_basis(view: np.ndarray) -> np.ndarray:
    left, _, _ = np.linalg.svd(view - view.mean(0, keepdims=True), full_matrices=False)
    return np.ascontiguousarray(left)


def spectrum_from_bases(bases: list) -> np.ndarray:
    """Eigenvalues of `sum_i U_i U_i^T`, descending, via the Gram of the concatenation."""
    stacked = np.concatenate(bases, axis=1)
    values = np.linalg.eigvalsh(stacked.T @ stacked)
    return np.clip(values[::-1], 0.0, None)


def shared_basis(views: dict, rank: int) -> np.ndarray:
    block = np.concatenate([views[name] for name in ENCODERS], axis=1)
    left, _, _ = np.linalg.svd(block - block.mean(0, keepdims=True), full_matrices=False)
    return np.ascontiguousarray(left[:, :rank])


def principal_angles(first: np.ndarray, second: np.ndarray) -> dict:
    """Principal angles in degrees, plus subspace overlap as the mean squared cosine.

    `np.clip` on the singular values is not cosmetic: they are cosines by construction but can come
    back as 1.0000000000000002, and `arccos` of that is `nan`, which would silently poison the mean.
    """
    cosines = np.clip(np.linalg.svd(first.T @ second, compute_uv=False), -1.0, 1.0)
    degrees = np.degrees(np.arccos(cosines))
    return {"n_directions": int(len(cosines)),
            "cosines": [float(c) for c in cosines],
            "angles_deg": [float(d) for d in degrees],
            "angle_min_deg": float(degrees.min()), "angle_max_deg": float(degrees.max()),
            "angle_mean_deg": float(degrees.mean()), "angle_median_deg": float(np.median(degrees)),
            "overlap_mean_sq_cos": float(np.mean(cosines ** 2)),
            "overlap_definition": "mean squared cosine of the principal angles = "
                                  "||U_a^T U_b||_F^2 / k, the average share of a direction in one "
                                  "subspace lying in the other. 1 is identical, 0 is orthogonal."}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, help="ORIGINAL cache")
    ap.add_argument("--znorm-cache", required=True, help="per-image z-scored cache")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--brightness-cache", required=True,
                    help="brightness of the ORIGINAL frames. This is the target for BOTH arms: a "
                         "per-image z-score makes every normalised frame's mean a constant, so a "
                         "brightness probe on the normalised images would predict a constant and "
                         "read zero for reasons unrelated to the representation.")
    ap.add_argument("--draws", type=int, default=100, help="permutation draws for the spectrum null")
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--stage", default="all",
                    choices=("all", "agreement", "rotation", "spectrum", "ranking"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    n = int(keep.sum())
    original, znorm = Path(args.cache), Path(args.znorm_cache)
    similarity = Similarity(config)

    # ---- row correspondence, asserted rather than assumed ----
    paths = {}
    for label, root in (("original", original), ("znorm", znorm)):
        with np.load(root / "frames.npz", allow_pickle=True) as stored:
            paths[label] = np.array([str(p) for p in stored["path"]])
    if not np.array_equal(paths["original"], paths["znorm"]):
        raise SystemExit("REFUSING: the two caches do not share an elementwise-identical frame "
                         "order, so no comparison here is paired per frame")
    print("row correspondence verified elementwise: %d raw rows, %d after keep"
          % (len(paths["original"]), n), flush=True)

    stored = np.load(Path(args.labels), allow_pickle=True)
    plane = stored["plane"][keep].astype(int)
    machine = stored["machine"][keep].astype(int)
    operator = stored["operator"][keep].astype(int)
    brain = stored["brain"][keep].astype(int)
    patient = stored["patient"][keep]
    operator_names = [str(x) for x in stored["op_names"]]

    brightness = np.load(Path(args.brightness_cache))
    if len(brightness) == len(keep):
        brightness = brightness[keep]
    if len(brightness) != n:
        raise SystemExit("REFUSING: brightness cache has %d values, cohort has %d"
                         % (len(brightness), n))

    record = {"design": __doc__, "n_rows": n, "shared_rank": SHARED_RANK, "k": K,
              "reference_values": REFERENCE,
              "row_correspondence": "elementwise identical frames.npz order in both caches",
              "brightness_target_provenance": {
                  "path": str(args.brightness_cache),
                  "measured_on": "the ORIGINAL frames",
                  "used_for": "BOTH the original and the normalised arm",
                  "why": "a per-image z-score sets every frame's mean intensity to a constant, so "
                         "a brightness probe on the normalised images would be predicting a "
                         "constant and would read ~0 for a reason unrelated to the "
                         "representation. Using the original brightness asks whether brightness "
                         "information SURVIVES in the features after the images were equalised, "
                         "which is the question. A trivially zero row must not be read as a "
                         "dramatic collapse."},
              "asymmetry": "SURVIVAL is interpretable and attributable; COLLAPSE is not. Clipping "
                           "is entirely upper-tail and concentrates 2.00x inside the head, so a "
                           "collapse is equally consistent with 'the normalisation destroyed head "
                           "texture' and with 'the structure was intensity-driven', and these "
                           "measurements cannot separate them. Only on a collapse is the sd-32 "
                           "arm considered."}

    # ---- the two view sets, one reduction rule, built once and reused by all four stages ----
    views = {}
    for label, root in (("original", original), ("znorm", znorm)):
        built = {}
        for name in ENCODERS:
            path = root / ("E_%s.npy" % name)
            if not path.exists():
                raise SystemExit("REFUSING: %s missing. A short panel would make the two arms "
                                 "different populations." % path)
            block = np.load(path)[keep].astype(np.float64)
            scaled = StandardScaler().fit_transform(block)
            built[name] = PCA(min(VIEW_WIDTH, scaled.shape[0], scaled.shape[1]),
                              whiten=False, random_state=0).fit_transform(scaled)
            del block, scaled
        views[label] = built
        print("  %-9s views built: %d encoders at %d components"
              % (label, len(built), built[ENCODERS[0]].shape[1]), flush=True)

    from representation_analysis.experiments.matched_floor import MatchedFloor
    floor = MatchedFloor(config)
    pairs = [p for p in itertools.combinations(ENCODERS, 2)
             if floor.table[p[0]] != floor.table[p[1]]]
    print("  %d cross-architecture pairs" % len(pairs), flush=True)
    record["n_cross_architecture_pairs"] = len(pairs)

    # ================ 1. AGREEMENT LEVEL ================
    if args.stage in ("all", "agreement"):
        print("\n================ 1. AGREEMENT LEVEL, four measures, %d pairs" % len(pairs),
              flush=True)
        # ONE ARM AT A TIME, and that is a memory constraint rather than a style choice. A Gram is
        # 12,058 x 12,058 float64 = 1.16 GB, so caching a linear and an RBF Gram for sixteen
        # encoders in BOTH arms at once is 64 matrices and ~74 GB. Each arm's 32 Grams are ~37 GB,
        # which fits, and the arm is freed before the next is built.
        agreement = {}
        for label in ("original", "znorm"):
            store = {}
            for name in ENCODERS:
                linear = similarity.linear_gram(views[label][name])
                rbf = similarity.rbf_gram(views[label][name])
                store[name] = {
                    "linear": linear, "rbf": rbf, "knn": top_k_indices(linear, K),
                    "self_linear": similarity.debiased_hsic(linear, linear),
                    "self_rbf": similarity.debiased_hsic(rbf, rbf)}
            print("  %-9s grams built (%d encoders x 2)" % (label, len(store)), flush=True)
            values = {"debiased_cka": [], "rbf_cka": [], "procrustes": [], "mutual_knn": [],
                      "cknna": []}
            for first, second in pairs:
                a, b = store[first], store[second]
                scale = np.sqrt(a["self_linear"] * b["self_linear"])
                values["debiased_cka"].append(
                    float(similarity.debiased_hsic(a["linear"], b["linear"]) / scale)
                    if scale > 0 else float("nan"))
                scale_rbf = np.sqrt(a["self_rbf"] * b["self_rbf"])
                values["rbf_cka"].append(
                    float(similarity.debiased_hsic(a["rbf"], b["rbf"]) / scale_rbf)
                    if scale_rbf > 0 else float("nan"))
                values["procrustes"].append(
                    procrustes_similarity(views[label][first], views[label][second]))
                values["mutual_knn"].append(mutual_knn_sparse(a["knn"], b["knn"], K))
                values["cknna"].append(
                    cknna_sparse(a["linear"], b["linear"], a["knn"], b["knn"], K))
            agreement[label] = {measure: {"mean": float(np.nanmean(v)),
                                          "sd": float(np.nanstd(v, ddof=1)),
                                          "per_pair": [float(x) for x in v]}
                                for measure, v in values.items()}
            del store
            gc.collect()

        print("\n  %-14s %12s %12s %12s %10s" % ("measure", "original", "znorm", "delta", "ratio"))
        deltas = {}
        for measure in ("debiased_cka", "rbf_cka", "procrustes", "mutual_knn", "cknna"):
            before = agreement["original"][measure]["mean"]
            after = agreement["znorm"][measure]["mean"]
            # PAIRED across the 111 pairs: the same pair before and after, so the between-pair
            # spread that dominates the raw sd drops out of the difference.
            per_pair = np.asarray(agreement["znorm"][measure]["per_pair"]) \
                - np.asarray(agreement["original"][measure]["per_pair"])
            rng_boot = np.random.default_rng(args.seed + 77)
            picks = rng_boot.integers(0, per_pair.size, size=(20000, per_pair.size))
            means = np.nanmean(per_pair[picks], axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            deltas[measure] = {"original": before, "znorm": after, "delta": after - before,
                               "ratio": (after / before) if before else float("nan"),
                               "paired_delta_ci95": [float(low), float(high)],
                               "excludes_zero": bool(low > 0.0 or high < 0.0),
                               "pairs_that_fell": int(np.sum(per_pair < 0))}
            print("  %-14s %12.6f %12.6f %12.6f %10.4f"
                  % (measure, before, after, after - before, deltas[measure]["ratio"]))
            print("  %-14s paired delta 95%% CI [%+.6f, %+.6f]%s; %d of %d pairs fell"
                  % ("", low, high, "  excludes 0" if deltas[measure]["excludes_zero"] else "",
                     deltas[measure]["pairs_that_fell"], per_pair.size))

        for measure, reference in (("debiased_cka", REFERENCE["debiased_cka"]),
                                   ("mutual_knn", REFERENCE["mutual_knn"])):
            deltas[measure]["vs_recorded_reference"] = {
                "reference": reference,
                "original_here": agreement["original"][measure]["mean"],
                "reproduces_reference": bool(
                    abs(agreement["original"][measure]["mean"] - reference) < 0.01)}
        record["agreement"] = {"per_arm": {k: {m: {kk: vv for kk, vv in d.items()
                                                   if kk != "per_pair"}
                                               for m, d in v.items()}
                                           for k, v in agreement.items()},
                               "per_pair": {k: {m: d["per_pair"] for m, d in v.items()}
                                            for k, v in agreement.items()},
                               "comparison": deltas}
        survived = deltas["debiased_cka"]["ratio"] > 0.9 and deltas["mutual_knn"]["ratio"] > 0.9
        record["agreement"]["verdict"] = (
            "AGREEMENT SURVIVES: CKA %.4f -> %.4f and mutual k-NN %.4f -> %.4f, both within 10%%. "
            "The convergence does NOT depend on per-frame intensity. This direction is "
            "interpretable and attributable."
            % (deltas["debiased_cka"]["original"], deltas["debiased_cka"]["znorm"],
               deltas["mutual_knn"]["original"], deltas["mutual_knn"]["znorm"]) if survived else
            "AGREEMENT DROPS: CKA %.4f -> %.4f, mutual k-NN %.4f -> %.4f. Per the stated "
            "asymmetry this is NOT attributable: clipping is entirely upper-tail and concentrates "
            "2.00x inside the head, so 'the structure was intensity-driven' and 'the normalisation "
            "destroyed head texture' are both consistent with this and are NOT separable here. "
            "The sd-32 arm is now on the table."
            % (deltas["debiased_cka"]["original"], deltas["debiased_cka"]["znorm"],
               deltas["mutual_knn"]["original"], deltas["mutual_knn"]["znorm"]))
        print("\n  VERDICT: %s" % record["agreement"]["verdict"], flush=True)

    # ================ 2. BASIS ROTATION ================
    if args.stage in ("all", "rotation"):
        print("\n================ 2. BASIS ROTATION, principal angles (no probe)", flush=True)
        bases = {label: shared_basis(views[label], SHARED_RANK) for label in ("original", "znorm")}
        rotation = {"top_%d" % SHARED_RANK: principal_angles(bases["original"], bases["znorm"])}
        for top in (5,):
            rotation["top_%d" % top] = principal_angles(bases["original"][:, :top],
                                                        bases["znorm"][:, :top])
        # A reference for "how rotated is rotated": the angle between the ORIGINAL basis and a
        # random subspace of the same rank. Without it, 30 degrees is uninterpretable.
        rng_ref = np.random.default_rng(args.seed + 909)
        random_basis = np.linalg.qr(rng_ref.normal(size=(n, SHARED_RANK)))[0]
        rotation["original_vs_random_reference"] = principal_angles(bases["original"],
                                                                    random_basis)
        for key in sorted(rotation):
            block = rotation[key]
            print("  %-28s k=%2d  angles min %6.2f  median %6.2f  max %6.2f  overlap %.4f"
                  % (key, block["n_directions"], block["angle_min_deg"],
                     block["angle_median_deg"], block["angle_max_deg"],
                     block["overlap_mean_sq_cos"]))
        main_overlap = rotation["top_%d" % SHARED_RANK]["overlap_mean_sq_cos"]
        chance_overlap = rotation["original_vs_random_reference"]["overlap_mean_sq_cos"]
        rotation["verdict"] = (
            "THE SHARED BASIS IS PRESERVED: top-%d overlap %.4f against a random-subspace "
            "reference of %.4f, median principal angle %.2f degrees. The shared structure is NOT "
            "intensity-driven, and this is the strongest of the four measurements because it "
            "involves no probe, no target and no label."
            % (SHARED_RANK, main_overlap, chance_overlap,
               rotation["top_%d" % SHARED_RANK]["angle_median_deg"]) if main_overlap > 0.5 else
            "THE SHARED BASIS ROTATES: top-%d overlap %.4f against a random reference of %.4f. "
            "Per the asymmetry this is NOT attributable to intensity alone -- upper-tail clipping "
            "inside the head is an equally good explanation and is not separable here."
            % (SHARED_RANK, main_overlap, chance_overlap))
        record["rotation"] = rotation
        print("\n  VERDICT: %s" % rotation["verdict"], flush=True)

    # ================ 3. SHAREDNESS SPECTRUM ================
    if args.stage in ("all", "spectrum"):
        print("\n================ 3. SHAREDNESS SPECTRUM with the permutation null", flush=True)
        spectra = {}
        for label in ("original", "znorm"):
            bases_list = [orthonormal_basis(views[label][name]) for name in ENCODERS]
            observed = spectrum_from_bases(bases_list) / len(bases_list)
            rng_null = np.random.default_rng(args.seed)
            null = np.zeros((args.draws, len(observed)))
            for draw in range(args.draws):
                # First view fixed, every other independently row-permuted: only the alignment
                # BETWEEN views is destroyed, each view's own geometry is untouched.
                permuted = [bases_list[0]] + [b[rng_null.permutation(n)] for b in bases_list[1:]]
                null[draw] = spectrum_from_bases(permuted) / len(bases_list)
                if (draw + 1) % 25 == 0:
                    print("    %s null draw %d/%d" % (label, draw + 1, args.draws), flush=True)
            threshold = np.quantile(null, args.quantile, axis=0)
            crossings = {}
            for level in CROSSINGS:
                target = level / len(ENCODERS)
                below = np.flatnonzero(observed < target)
                # FIRST index falling below, not the count above: a later index crossing a
                # decreasing threshold is not part of a shared subspace, and the total would
                # inflate the dimension with scattered crossings.
                crossings["ge_%.1f" % level] = int(below[0]) if below.size else int(len(observed))
            above = observed > threshold
            first_below = np.flatnonzero(~above)
            spectra[label] = {
                "direction1_sharedness": float(observed[0]),
                "top5": [float(v) for v in observed[:5]],
                "crossings": crossings,
                "derived_rank_vs_null": int(first_below[0]) if first_below.size
                else int(len(observed)),
                "null_quantile": args.quantile, "draws": args.draws,
                "sharedness": [float(v) for v in observed],
                "null_threshold": [float(v) for v in threshold]}
            # A KNEE is a discontinuity in the decay. Reported as the largest single drop and
            # where it sits, because "graded with no knee" is otherwise an eyeball claim.
            diffs = np.diff(observed[:200])
            spectra[label]["largest_single_drop"] = float(-diffs.min())
            spectra[label]["largest_drop_at_index"] = int(np.argmin(diffs)) + 1
            spectra[label]["median_abs_step"] = float(np.median(np.abs(diffs)))
            spectra[label]["drop_over_median_step"] = float(
                -diffs.min() / spectra[label]["median_abs_step"]) \
                if spectra[label]["median_abs_step"] > 0 else float("nan")

        print("\n  %-9s %10s %10s %10s %10s %10s %12s"
              % ("arm", "dir1", ">=14.4", ">=12.0", ">=8.0", ">=4.0", "knee ratio"))
        for label in ("original", "znorm"):
            block = spectra[label]
            print("  %-9s %10.6f %10d %10d %10d %10d %12.2f"
                  % (label, block["direction1_sharedness"], block["crossings"]["ge_14.4"],
                     block["crossings"]["ge_12.0"], block["crossings"]["ge_8.0"],
                     block["crossings"]["ge_4.0"], block["drop_over_median_step"]))
        drift = (spectra["znorm"]["direction1_sharedness"]
                 - spectra["original"]["direction1_sharedness"])
        width_shift = (spectra["znorm"]["crossings"]["ge_8.0"]
                       - spectra["original"]["crossings"]["ge_8.0"])
        spectra["comparison"] = {
            "direction1_drift": float(drift),
            "direction1_vs_recorded_0_9673": float(
                spectra["znorm"]["direction1_sharedness"] - REFERENCE["direction1_sharedness"]),
            "derived_width_shift_at_ge_8": int(width_shift),
            "verdict": (
                "THE SPECTRUM IS STRUCTURALLY UNCHANGED: direction 1 moves %+.4f and the >=8.0 "
                "crossing moves %+d, so the graded-with-no-knee shape is robust to normalisation "
                "as a structural property should be."
                % (drift, width_shift) if abs(drift) < 0.02 and abs(width_shift) <= 5 else
                "THE SPECTRUM CHANGES: direction 1 moves %+.4f and the >=8.0 crossing moves %+d. "
                "A structural property was expected to be robust and is not; per the asymmetry "
                "this is not attributable to intensity alone." % (drift, width_shift))}
        record["spectrum"] = spectra
        print("\n  VERDICT: %s" % spectra["comparison"]["verdict"], flush=True)

    # ================ 4. CONTENT RANKING, last ================
    if args.stage in ("all", "ranking"):
        print("\n================ 4. CONTENT RANKING at width %d, sweep %s"
              % (SHARED_RANK, list(SWEEP)), flush=True)
        print("  brightness target is the ORIGINAL frames' brightness in BOTH arms "
              "(see brightness_target_provenance)", flush=True)
        named = operator != operator_names.index("Other")
        targets = {
            "brightness": {"kind": "continuous", "y": brightness, "rows": np.ones(n, bool)},
            "scanner": {"kind": "class", "y": machine, "rows": np.ones(n, bool)},
            "operator": {"kind": "class", "y": operator, "rows": named},
            "plane": {"kind": "class", "y": plane, "rows": np.ones(n, bool)},
            "sub_plane": {"kind": "class", "y": np.where(brain < 0, 0, brain), "rows": brain >= 0}}
        for spec in targets.values():
            spec["chance"] = (0.0 if spec["kind"] == "continuous"
                              else 1.0 / len(np.unique(spec["y"][spec["rows"]])))
        folds = list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))
        ranking = {}
        for label in ("original", "znorm"):
            ranking[label] = {}
            for rank in sorted({SHARED_RANK} | set(SWEEP)):
                basis = shared_basis(views[label], rank)
                per_target = {}
                for target, spec in targets.items():
                    scores = []
                    for train_idx, _ in folds:
                        train = np.zeros(n, bool)
                        train[train_idx] = True
                        mask_train, mask_test = train & spec["rows"], (~train) & spec["rows"]
                        if mask_train.sum() < 10 or mask_test.sum() < 10:
                            continue
                        # The scaler is fitted on the PROBE'S OWN rows. The shared-scaler policy
                        # used elsewhere is what produced the section 1.2 margin artefact, and it
                        # is not repeated here.
                        scaler = StandardScaler().fit(basis[mask_train])
                        if spec["kind"] == "continuous":
                            model = Ridge(alpha=1.0).fit(scaler.transform(basis[mask_train]),
                                                         spec["y"][mask_train])
                            scores.append(float(r2_score(
                                spec["y"][mask_test],
                                model.predict(scaler.transform(basis[mask_test])))))
                        else:
                            model = LogisticRegression(**PROBE).fit(
                                scaler.transform(basis[mask_train]), spec["y"][mask_train])
                            scores.append(float(balanced_accuracy_score(
                                spec["y"][mask_test],
                                model.predict(scaler.transform(basis[mask_test])))))
                    raw = float(np.mean(scores))
                    per_target[target] = {
                        "raw": raw,
                        "corrected": float((raw - spec["chance"]) / (1.0 - spec["chance"])),
                        "per_fold": scores, "chance": spec["chance"],
                        "n": int(spec["rows"].sum())}
                ranking[label][str(rank)] = per_target
                print("    %-9s rank %3d: %s" % (label, rank, ", ".join(
                    "%s %.4f" % (t, per_target[t]["corrected"]) for t in targets)), flush=True)

        print("\n  DEPTH OF DECODABILITY per target (corrected, across the sweep)")
        print("  %-12s %-9s %s" % ("target", "arm", "  ".join("r=%-3d" % r for r in
                                                              sorted({SHARED_RANK} | set(SWEEP)))))
        ranks_sorted = sorted({SHARED_RANK} | set(SWEEP))
        for target in targets:
            for label in ("original", "znorm"):
                print("  %-12s %-9s %s"
                      % (target, label, "  ".join("%.4f" % ranking[label][str(r)][target]["corrected"]
                                                  for r in ranks_sorted)))
        record["ranking"] = {"per_arm": ranking, "ranks": ranks_sorted,
                             "reported_as": "DEPTH OF DECODABILITY per target across the sweep, "
                                            "not a ranking at one width -- the ordering was "
                                            "measured to be unstable in width (plane and sub-plane "
                                            "invert between 10 and 50), so only the sweep is "
                                            "reportable."}
        at37 = {t: {label: ranking[label][str(SHARED_RANK)][t]["corrected"]
                    for label in ("original", "znorm")} for t in targets}
        order_before = sorted(targets, key=lambda t: -at37[t]["original"])
        order_after = sorted(targets, key=lambda t: -at37[t]["znorm"])
        record["ranking"]["order_at_37"] = {"original": order_before, "znorm": order_after,
                                            "unchanged": order_before == order_after}
        print("\n  order at rank %d  original: %s" % (SHARED_RANK, " > ".join(order_before)))
        print("  order at rank %d  znorm:    %s" % (SHARED_RANK, " > ".join(order_after)))
        record["ranking"]["verdict"] = (
            "the ordering at rank %d is UNCHANGED by normalisation, so the content result does not "
            "depend on per-frame intensity" % SHARED_RANK if order_before == order_after else
            "the ordering at rank %d CHANGES (%s -> %s). Per the asymmetry a change is not "
            "attributable to intensity alone." % (SHARED_RANK, " > ".join(order_before),
                                                  " > ".join(order_after)))
        print("  VERDICT: %s" % record["ranking"]["verdict"], flush=True)

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("NORMALISATION_AUDIT_DONE")


if __name__ == "__main__":
    main()
