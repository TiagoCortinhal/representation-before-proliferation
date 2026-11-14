#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Frames as points: per-encoder embeddings, the shared-space embedding, and the exact projection.

**The metric is INHERITED, not chosen.** `Similarity.linear_gram` is the inner product of
MEAN-CENTRED, UNWHITENED rows, and every mutual k-NN and CKNNA number in the paper is built from it.
The distance it induces is `d^2(i,j) = G_ii + G_jj - 2 G_ij`, which is plain EUCLIDEAN distance on
the mean-centred 150 components. So that is what is used here.

Cosine was the obvious default and would have been wrong. It discards magnitude; the components are
unwhitened, so magnitude is dominated by the leading components; and brightness has the largest
decodability margin of any target in this project. Normalising magnitude away could suppress exactly
the structure the figure exists to show, and it would also have been a third distance convention to
reconcile against the neighbour statistics.

**The subsample is STRATIFIED by scanner x plane, not patient-random.** A patient-grouped random
draw follows the cohort, and the cohort is unbalanced -- Voluson S10 has 1,082 frames against
Voluson E6's 5,862. Scanner separation is the question being asked, so a draw that under-represents
a scanner by five to one answers it badly. Patients are still kept whole; the quota is applied
per cell and the ACHIEVED counts are reported, including any cell that could not be filled.

**Panels are Procrustes-aligned to one reference.** Each embedding's rotation and reflection are
arbitrary, and unaligned panels invite comparisons of orientation that mean nothing. The
shared-space embedding is the reference.

**Three objects, and the differences matter.**

``scatter``   frames projected onto shared directions 1 and 2. An EXACT linear projection: nothing
              fitted, no stress, no optimiser. It can be wrong in fewer ways than anything else here
              and it is the one to trust if they disagree.
``shared``    frames embedded from a distance matrix over all 37 shared directions. A fitted
              embedding with a stress and a matched permuted null.
``<encoder>`` the same frames embedded from one encoder's own 150 components.

**Encoder selection is a STATED RULE, not a judgement.** My first proposal picked "the
best-behaved member of each family", which flatters by construction. The rule here is: the
ALPHABETICALLY FIRST member of each objective family. That is arbitrary but it cannot favour an
outcome, and it covers every objective rather than four of six -- two extra panels for complete
coverage is a better trade than a defensible-looking subset.
"""

from __future__ import annotations

import gc
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import frozen

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = frozen.axis("analysis_space", "components")
SHARED_RANK = None  # DERIVED at runtime; see derive_shared_rank below
RESTARTS = 64


def derive_shared_rank(views, names) -> int:
    """The majority crossing, DERIVED from the spectrum at runtime. Never a constant.

    The crossing moved 37 -> 38 on the SD-DIFT swap, and sharedness falls only about 0.006 per
    direction where it meets the 0.5 threshold, so the width is a function of the cache and
    hard-coding it reproduces the fault at the next change. Sharedness is the eigenvalues of
    sum_i U_i U_i^T over orthonormal bases of each view's column space, divided by the number of
    views; the crossing is the first index below 0.5, i.e. the last direction spanned by at least
    half the encoders. Raises rather than falling back to a default, because a silent default is
    the defect class this replaces.
    """
    import numpy as _np

    bases = []
    for name in names:
        view = views[name]
        centred = view - view.mean(0, keepdims=True)
        left, singular, _ = _np.linalg.svd(centred, full_matrices=False)
        bases.append(left[:, singular > singular[0] * 1e-8])
    stacked = _np.concatenate(bases, axis=1)
    eigen = _np.clip(_np.linalg.eigvalsh(stacked.T @ stacked)[::-1], 0.0, None)
    sharedness = eigen / float(len(names))
    if not (sharedness < 0.5).any():
        raise SystemExit('REFUSING: sharedness never falls below 0.5, so the majority crossing '
                         'is undefined on this cache and no width can be derived')
    crossing = int(_np.argmax(sharedness < 0.5))
    print('  DERIVED majority crossing = %d (sharedness %.4f -> %.4f across it)'
          % (crossing, float(sharedness[crossing - 1]), float(sharedness[crossing])), flush=True)
    return crossing


def euclidean(rows: np.ndarray) -> np.ndarray:
    """Distance induced by `linear_gram`: Euclidean on mean-centred, unwhitened components."""
    centred = rows - rows.mean(axis=0, keepdims=True)
    gram = centred @ centred.T
    diagonal = np.diag(gram)
    squared = np.clip(diagonal[:, None] + diagonal[None, :] - 2 * gram, 0.0, None)
    distance = np.sqrt(squared)
    np.fill_diagonal(distance, 0.0)
    return (distance + distance.T) / 2.0


def embed(d: np.ndarray, seed: int) -> np.ndarray:
    """One metric-MDS embedding. MODULE LEVEL so the null worker can call it.

    Closes over nothing but RESTARTS. `n_jobs` is deliberately not passed: scikit-learn seeds its
    restarts differently in the parallel branch, which already cost one failed equivalence check,
    so every fit stays internally serial and parallelism happens over the draws instead.
    """
    from sklearn.manifold import MDS
    return MDS(n_components=2, dissimilarity="precomputed", random_state=seed,
               n_init=RESTARTS, max_iter=600, metric=True,
               normalized_stress=False).fit_transform(d)


def _null_one(sample, seed):
    """One null draw: embed the permuted matrix and return its stress.

    Module level so it is picklable by joblib. It calls the same `embed`/`stress_of` the serial
    path uses, and `embed` is internally serial, so a worker reproduces the serial value exactly.
    """
    return stress_of(sample, embed(sample, seed))


def stress_of(d: np.ndarray, coordinates: np.ndarray) -> float:
    upper = np.triu_indices(len(d), 1)
    target = d[upper]
    embedded = np.linalg.norm(coordinates[upper[0]] - coordinates[upper[1]], axis=1)
    scale = float((target * embedded).sum() / (embedded ** 2).sum())
    return float(np.sqrt(((target - scale * embedded) ** 2).sum() / (target ** 2).sum()))


def align(moving: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    a = moving - moving.mean(0, keepdims=True)
    b = fixed - fixed.mean(0, keepdims=True)
    u, _, vt = np.linalg.svd(a.T @ b)
    return a @ (u @ vt) + fixed.mean(0, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--pooling", choices=("native", "mean"), default=frozen.axis("pooling", "canonical"),
                    help="native (CANONICAL, each model's own pooling from E_*.npy) or mean (the "
                         "spatial mean over the dense grid). S4 was previously mean only.")
    ap.add_argument("--cache", default="/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/"
                                       "data_paper_ISBI/fp_emb_notext")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--null-workers", type=int, default=1,
                    help="processes over the NULL DRAWS only. The permutations are still drawn "
                         "serially from one generator, because they share a stream; only the MDS "
                         "fits are distributed, and each stays internally serial. 1 = unchanged.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-sixteen", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from sklearn.manifold import MDS

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.encoders import registry
    from representation_analysis.space import ReleaseSpace
    from dense_mask_probe import pool_feature_grid

    config = Config()
    config.apply_threads()
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    patient = np.array([str(p) for p in stored["patient"][keep]])
    plane = stored["plane"][keep].astype(int)
    scanner = np.array([cohort.machine_names[m] for m in cohort.machine])
    n_total = int(keep.sum())
    print("%d rows, %d scanners, %d planes" % (n_total, len(set(scanner)), len(set(plane))),
          flush=True)

    # ---- STRATIFIED by scanner x plane, patients kept whole ----
    scanners, planes = sorted(set(scanner)), sorted(set(plane))
    cells = [(s, p) for s in scanners for p in planes]
    quota = max(1, args.frames // len(cells))
    rng = np.random.default_rng(args.seed)
    chosen, used_patients = [], set()
    achieved = {}
    for s, p in cells:
        here = np.flatnonzero((scanner == s) & (plane == p))
        if here.size == 0:
            achieved["%s|%d" % (s, p)] = 0
            continue
        subjects = rng.permutation(np.unique(patient[here]))
        taken = []
        for subject in subjects:
            if subject in used_patients:
                continue
            rows_here = here[patient[here] == subject]
            if len(taken) + len(rows_here) > quota and taken:
                continue
            taken.extend(rows_here.tolist())
            used_patients.add(subject)
            if len(taken) >= quota:
                break
        achieved["%s|%d" % (s, p)] = len(taken)
        chosen.extend(taken)
    rows = np.sort(np.array(sorted(set(chosen))))
    print("stratified subsample: %d frames, quota %d per cell over %d cells, %d patients"
          % (len(rows), quota, len(cells), len(set(patient[rows]))), flush=True)
    short = {k: v for k, v in achieved.items() if v < quota}
    if short:
        print("  cells BELOW quota (reported, not hidden): %s" % short, flush=True)

    # ---- reduced views ----
    views = {}
    for name in PANEL:
        if args.pooling == "native":
            pooled = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep][rows].astype(
                np.float64)
        else:
            block = np.load(Path(args.dense) / ("%s_final.npy" % name), mmap_mode="r")
            chunk = np.asarray(block[rows], dtype=np.float32)
            del block
            pooled = pool_feature_grid(chunk, 1, 1).reshape(len(rows), -1).astype(np.float64)
            del chunk
        if not np.isfinite(pooled).all():
            raise SystemExit("REFUSING: %d non-finite values in %s under %s pooling"
                             % (int((~np.isfinite(pooled)).sum()), name, args.pooling))
        views[name] = builder.build(name, pooled).unwhitened
        del pooled
        gc.collect()
    print("reduced %d encoders" % len(views), flush=True)

    # ---- the shared basis: frame coordinates on the 37 shared directions ----
    concatenated = np.concatenate([views[n] for n in PANEL], axis=1)
    centred = concatenated - concatenated.mean(0, keepdims=True)
    left, singular, _ = np.linalg.svd(centred, full_matrices=False)
    shared_rank = derive_shared_rank(views, PANEL)
    shared_coordinates = left[:, :shared_rank] * singular[:shared_rank]
    del concatenated, centred, left
    gc.collect()

    # ---- selection rule: alphabetically first per objective family ----
    objective = {n: str(getattr(registry.get(n), "objective", "UNRECORDED")) for n in PANEL}
    families = {}
    for name in PANEL:
        families.setdefault(objective[name], []).append(name)
    selected = (list(PANEL) if args.all_sixteen
                else [sorted(members)[0] for _, members in sorted(families.items())])
    print("selection rule: alphabetically first per objective family -> %s" % selected,
          flush=True)

    def draw_plan(d: np.ndarray) -> list:
        """Every permuted matrix for ONE embedding, drawn serially from its own generator.

        The generator is re-seeded per embedding, exactly as before, so the sequence depends only
        on this embedding's `values` and the fixed seed. Calling this for all seven BEFORE any fit
        is distributed makes the independence from embedding order explicit.
        """
        upper = np.triu_indices(len(d), 1)
        values = d[upper]
        generator = np.random.default_rng(args.seed + 3)
        out = []
        for _ in range(args.draws):
            sample = np.zeros_like(d)
            sample[upper] = generator.permutation(values)
            out.append(sample + sample.T)
        return out

    def with_null(d: np.ndarray, tag: str, samples=None) -> dict:
        coordinates = embed(d, args.seed)
        observed = stress_of(d, coordinates)
        if samples is None:
            raise SystemExit("REFUSING: with_null requires a pre-drawn sample plan. Drawing "
                             "inside the fit loop is what made the permutations depend on "
                             "scheduling.")
        if args.null_workers and args.null_workers > 1:
            from joblib import Parallel, delayed
            null = list(Parallel(n_jobs=args.null_workers, prefer="processes")(
                delayed(_null_one)(samples[draw], args.seed + draw) for draw in
                range(args.draws)))
        else:
            null = [stress_of(samples[draw], embed(samples[draw], args.seed + draw))
                    for draw in range(args.draws)]
        del samples
        null = np.array(null)
        print("  %-14s stress %.4f, null %.4f +/- %.4f, z %+.2f"
              % (tag, observed, null.mean(), null.std(ddof=1),
                 (observed - null.mean()) / null.std(ddof=1)), flush=True)
        return {"coordinates": coordinates, "stress_1": observed,
                "null_stresses": [float(v) for v in null],
                "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                "z": float((observed - null.mean()) / null.std(ddof=1))}

    print("\nembedding (metric MDS, %d restarts, %d permuted draws each):"
          % (RESTARTS, args.draws), flush=True)
    # PERSIST PER EMBEDDING. Seven embeddings at over an hour each against a wall clock means a
    # run that writes only at the end can burn its whole allocation and produce nothing. Each
    # one is therefore flushed as it completes, so a killed run keeps what it finished.
    import json as _json
    _partial = Path(args.out).with_suffix(".partial.json")
    _partial_coords = Path(args.out).with_suffix(".partial.coords.npz")

    # The partial's IDENTITY. A partial from a different seed, frame set, draw count or selection
    # describes a different experiment, and resuming across one would merge two experiments into a
    # single record. Mismatch refuses.
    # POOLING is part of the identity. Without it, a native rerun resumes mean-pooled embeddings
    # and mixes two conventions in one figure -- the exact merging this guard exists to prevent.
    _identity = {"seed": int(args.seed), "draws": int(args.draws),
                 "n_frames": int(len(rows)), "restarts": int(RESTARTS),
                 "pooling": str(args.pooling),
                 "selected": list(selected)}

    def _flush(done):
        """Write metrics to JSON and coordinates to npz, so the partial can be RESUMED."""
        try:
            summary = {tag: {key: value for key, value in block.items() if key != "coordinates"}
                       for tag, block in done.items()}
            np.savez_compressed(_partial_coords,
                                **{tag: np.asarray(block["coordinates"])
                                   for tag, block in done.items()})
            _partial.write_text(frozen.dumps(
                {"note": "incremental and RESUMABLE: embeddings completed so far. Coordinates "
                         "are in the sibling .partial.coords.npz. Resubmitting the same command "
                         "continues from here.",
                 "identity": _identity,
                 "completed": len(summary), "expected": 1 + len(selected),
                 "embeddings": summary}, indent=1, default=str))
            print("    flushed %d/%d to %s (+ coordinates)"
                  % (len(summary), 1 + len(selected), _partial.name), flush=True)
        except Exception as error:                      # never let the flush kill the run
            print("    WARNING flush failed: %s: %s" % (type(error).__name__, error), flush=True)

    def _load_partial():
        """Completed embeddings from a previous run, or {} -- refusing on an identity mismatch."""
        if not (_partial.exists() and _partial_coords.exists()):
            return {}
        stored = _json.loads(_partial.read_text())
        if stored.get("identity") != _identity:
            raise SystemExit(
                "REFUSING to resume: the partial at %s was written for %s but this run is %s. A "
                "partial from a different experiment would merge two records under one label, so "
                "this is a stop. Move the partial aside to start fresh."
                % (_partial, stored.get("identity"), _identity))
        recovered = {}
        with np.load(_partial_coords) as grid:
            for tag, block in stored.get("embeddings", {}).items():
                if tag not in grid:
                    print("    partial lists %s without coordinates; it will be recomputed"
                          % tag, flush=True)
                    continue
                recovered[tag] = dict(block)
                recovered[tag]["coordinates"] = np.asarray(grid[tag])
        return recovered

    _recovered = _load_partial()
    if _recovered:
        print("  RESUMING: %d of %d embeddings read from %s"
              % (len(_recovered), 1 + len(selected), _partial.name), flush=True)
    _loaded, _computed = [], []

    # EVERY permutation for ALL SEVEN embeddings, drawn serially, before a single fit is
    # distributed. The generator is per-embedding, so this changes no value; it makes the
    # independence from embedding order a property of the code.
    _dissimilarity = {"shared": euclidean(shared_coordinates)}
    for name in selected:
        _dissimilarity[name] = euclidean(views[name])
    _plan, _drawn = {}, 0
    for key in ["shared"] + list(selected):
        _plan[key] = draw_plan(_dissimilarity[key])
        _drawn += len(_plan[key])
    print("  pre-drew %d permutations across %d embeddings before any fit was distributed"
          % (_drawn, len(_plan)), flush=True)

    if "shared" in _recovered:
        results = {"shared": _recovered["shared"]}
        _loaded.append("shared(37)")
    else:
        results = {"shared": with_null(_dissimilarity["shared"], "shared(37)",
                                       samples=_plan["shared"])}
        _computed.append("shared(37)")
        _flush(results)
    reference = results["shared"]["coordinates"]
    for name in selected:
        if name in _recovered:
            results[name] = _recovered[name]
            _loaded.append(name)
            continue
        results[name] = with_null(_dissimilarity[name], name, samples=_plan[name])
        results[name]["coordinates"] = align(results[name]["coordinates"], reference)
        _computed.append(name)
        _flush(results)
    del _plan, _dissimilarity

    # A resumed run states its own provenance rather than looking identical to a fresh one.
    print("\n  PROVENANCE: %d read from the partial %s; %d computed in this run %s"
          % (len(_loaded), _loaded or "[]", len(_computed), _computed or "[]"), flush=True)

    # ---- the exact projection, for comparison ----
    scatter = shared_coordinates[:, :2]
    total_variance = float((shared_coordinates ** 2).sum())
    record = {"design": __doc__,
              "metric": "EUCLIDEAN on mean-centred unwhitened 150 components -- the distance "
                        "induced by Similarity.linear_gram, which every mutual k-NN and CKNNA "
                        "number in the paper uses. NOT cosine.",
              "n_frames": int(len(rows)), "n_patients": int(len(set(patient[rows]))),
              "quota_per_cell": quota, "achieved_per_cell": achieved,
              "cells_below_quota": short,
              "selection_rule": "alphabetically first member of each objective family",
              "families": families, "selected": selected,
              "alignment": "all panels Procrustes-aligned to the shared-space embedding",
              "relationship": "`scatter` is an EXACT linear projection onto shared directions 1 "
                              "and 2 with nothing fitted; `shared` is an EMBEDDING of a distance "
                              "matrix over all 37. If they disagree, the scatter is the one that "
                              "can be wrong in fewer ways.",
              "scatter_variance_share": float((scatter ** 2).sum() / total_variance),
              "embeddings": {k: {m: v[m] for m in ("stress_1", "null_mean", "null_sd", "z")}
                             for k, v in results.items()}}

    # ---- how much scanner and plane do directions 1-2 alone explain? ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, GroupKFold
    groups = patient[rows]
    for target, values in (("scanner", scanner[rows]), ("plane", plane[rows])):
        folds = GroupKFold(min(5, len(set(groups))))
        scores = cross_val_score(
            LogisticRegression(max_iter=500, multi_class="multinomial"),
            scatter, values, groups=groups, cv=folds)
        majority = float(max(np.bincount(
            np.unique(values, return_inverse=True)[1])) / len(values))
        record.setdefault("directions_1_2_decodability", {})[target] = {
            "accuracy": float(scores.mean()), "sd": float(scores.std()),
            "majority_baseline": majority,
            "above_baseline": float(scores.mean() - majority)}
        print("  directions 1-2 alone decode %-8s %.4f (majority %.4f, +%.4f)"
              % (target, scores.mean(), majority, scores.mean() - majority), flush=True)

    # Per-frame identity comes from the SAME interface that selected the rows, so a point on a
    # map can be traced to a frame without a second lookup that could drift out of alignment.
    import frame_lists
    _fl_spec, _fl_paths, _fl_rows, _fl_patient, _fl_plane = frame_lists.build("FETAL_PLANES")
    if len(_fl_paths) != len(keep.nonzero()[0]):
        raise SystemExit("REFUSING: the frame list has %d entries but the analysis mask keeps %d; "
                         "per-frame identity would be misaligned"
                         % (len(_fl_paths), len(keep.nonzero()[0])))
    _plane_vocab = _fl_spec.get("plane_vocabulary") or []
    np.savez_compressed(Path(args.out).with_suffix(".coords.npz"),
                        scatter=scatter, rows=rows, scanner=scanner[rows], plane=plane[rows],
                        patient=_fl_patient[rows], frame_path=_fl_paths[rows],
                        plane_vocabulary=np.array([str(v) for v in _plane_vocab]),
                        **{("coords_%s" % k): v["coordinates"] for k, v in results.items()})
    print("  coords file carries %d frames x %d embeddings, with patient, path, plane and scanner"
          % (len(rows), len(results)), flush=True)
    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frozen.write_json(args.out, record)
    print("\nwrote %s and .coords.npz" % args.out)
    print("FRAME_MAPS_DONE")


if __name__ == "__main__":
    main()
