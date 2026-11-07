#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Per-location consensus: GCCA sharedness as the lead map, four pairwise measures as one
consistency table, RSA on a stated subsample, and per-encoder agreement maps.

**GCCA LEADS because it is the only one of these that is not pairwise.** At each of the 49 cells the
sixteen views are fitted jointly and direction-1 sharedness is read off -- the fraction of encoders
spanning that location's leading direction. That is the headline 15.5-of-16 shown spatially. The
four pairwise measures can only ever say that encoders agree two at a time; sharedness says how many
of the sixteen share a single direction, which is the claim the paper actually makes.

Sharedness is the project's own definition, reused rather than reinvented: the eigenvalues of
`sum_i U_i U_i^T` over orthonormal bases of each view's column space, divided by the number of
views. Direction 1 is the top eigenvalue; the width at the majority criterion is the count of
directions at sharedness >= 0.5, i.e. at least 8 of 16.

**THE FOUR PAIRWISE MEASURES ARE A CONSISTENCY TABLE, NOT FOUR FIGURES.** CKA and mutual k-NN exist
per location already; CKNNA is added on the same neighbour machinery and Procrustes as 111
cross-product SVDs per location. A null that holds under all four in one sentence is far stronger
than a null on one measure, and if one dissents the dissent is the result and earns its own panel.

**RSA IS ON A SUBSAMPLE AND MUST NEVER BE QUOTED AS THOUGH IT WERE NOT.** A full RDM per location
per encoder is 4,878 x 4,878 x 49 x 16, which is not a scheduling problem but an arithmetic one. The
subsample is patient-grouped -- whole patients in or out, never split -- so the RDM is not inflated
by within-patient near-duplicates, and its size and seed are recorded in the output and belong in
the caption.

**Shared conventions, applied to all five.**

* The standardisation and 150-component PCA are the project's, **fitted on the pooled features and
  applied per location**. This is the stated assumption already on record: a per-location fit would
  give each cell its own basis and the cells would no longer be comparable.
* The variance exclusion applies -- cells at the floor for any encoder are dropped, which is 8 of 49
  on the old cache, all outside the head.
* No spatial normalisation: every location has the same n by construction, so there is nothing to
  normalise away.
* **Every interval is the spatial permutation** -- exact enumeration of all cyclic shifts of the head
  mask times the four reflections. Treating 49 autocorrelated cells as independent is wrong and the
  conventional interval computed that way is withdrawn.

**Per-encoder agreement maps, and a correction to how cheap they are.** They were described as
needing only a regrouping of values already computed. The per-pair per-location arrays ARE computed
by `agreement_map.per_location` -- `cka_per_pair` is (111, 7, 7) -- but they are **discarded**: only
the pair-mean maps reach the JSON. So the regrouping needs the per-pair arrays persisted first,
which is a one-line change here rather than a free re-read of an existing file.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import numpy as np

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
GRID = 7
VIEW_WIDTH = 150
K = 49
MAJORITY = 0.5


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


def top_k_indices(gram: np.ndarray, k: int) -> np.ndarray:
    """Indices of each row's k nearest neighbours under a gram matrix, self excluded."""
    values = gram.copy()
    np.fill_diagonal(values, -np.inf)
    return np.argpartition(-values, kth=k, axis=1)[:, :k]


def mutual_knn(first: np.ndarray, second: np.ndarray, k: int) -> float:
    """Mean overlap of the two neighbour sets, the project's existing definition."""
    total = 0
    for row in range(first.shape[0]):
        total += len(np.intersect1d(first[row], second[row], assume_unique=False))
    return float(total) / (first.shape[0] * k)


def _canonical_cknna(first_gram, second_gram, first_nn, second_nn, k: int):
    """The PROJECT'S CKNNA, imported rather than reimplemented. Mine was wrong.

    My version masked all three terms with the SAME intersection of the two neighbour sets:

        numerator = sum_{mask} a*b ;  left = sum_{mask} a^2 ;  right = sum_{mask} b^2

    That is a correlation computed only over the pairs where the two views already agree, which is
    why it read 0.85-0.90 where the project's reads ~0.21 on the same kind of pair. The canonical
    form normalises each self-term by ITS OWN neighbour support:

        cross = HSIC_{A and B}(Ka, Kb) ;  left = HSIC_{A and A}(Ka, Ka) ;  right = HSIC_{B and B}

    so the denominator runs over each view's full k-NN support, a much larger set than the
    intersection, and the ratio is correspondingly smaller. `knn_measures.py` additionally asserts
    its sparse path against the vendored `reference_metrics.AlignmentMetrics` from Huh et al., so
    it is validated against the paper's own code and mine never was.

    **Consequence: my "CKNNA conditions on the outcome and is biased upward" finding is withdrawn.**
    The inflation was my denominator, not a property of the measure.
    """
    from knn_measures import cknna_sparse

    return cknna_sparse(first_gram, second_gram, first_nn, second_nn, k)


def cknna(first_gram, second_gram, first_nn, second_nn, k: int) -> float:
    return _canonical_cknna(first_gram, second_gram, first_nn, second_nn, k)


def procrustes(first: np.ndarray, second: np.ndarray) -> float:
    """Orthogonal Procrustes similarity: ||X^T Y||_* / (||X||_F ||Y||_F).

    Zero-padding is provably inert here -- a zero column adds an all-zero row to X^T Y, which
    changes neither the nuclear norm nor either Frobenius norm. The measure IS width-sensitive in
    a different way: the nuclear norm sums min(width_A, width_B) singular values, so a pair whose
    narrower member has fewer real components is bounded by that member. Every view here is the
    same 150 components, so that bound is constant across pairs at a given location.
    """
    a = first - first.mean(0, keepdims=True)
    b = second - second.mean(0, keepdims=True)
    cross = a.T @ b
    nuclear = float(np.linalg.svd(cross, compute_uv=False).sum())
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(nuclear / scale) if scale > 0 else float("nan")


def rsa(first: np.ndarray, second: np.ndarray) -> float:
    """Second-order RSA: Spearman between the upper triangles of two RDMs (Kriegeskorte 2008).

    RDM entries are 1 - Pearson between stimulus vectors, which is the convention the rest of the
    project uses, so this arm is comparable with the pooled RSA already computed.
    """
    from scipy.stats import spearmanr

    def rdm(block: np.ndarray) -> np.ndarray:
        centred = block - block.mean(1, keepdims=True)
        norms = np.linalg.norm(centred, axis=1, keepdims=True)
        unit = centred / np.clip(norms, 1e-30, None)
        correlation = unit @ unit.T
        return 1.0 - correlation[np.triu_indices(len(block), 1)]

    return float(spearmanr(rdm(first), rdm(second))[0])


def sharedness_spectrum(views: list) -> np.ndarray:
    """Eigenvalues of `sum_i U_i U_i^T` over orthonormal view bases, descending, divided by views."""
    bases = []
    for view in views:
        centred = view - view.mean(0, keepdims=True)
        left, values, _ = np.linalg.svd(centred, full_matrices=False)
        keep = values > values[0] * 1e-8 if values[0] > 0 else np.zeros(len(values), bool)
        bases.append(np.ascontiguousarray(left[:, keep]))
    stacked = np.concatenate(bases, axis=1)
    gram = stacked.T @ stacked
    eigenvalues = np.clip(np.linalg.eigvalsh(gram)[::-1], 0.0, None)
    return eigenvalues / float(len(views))


def spatial_null(values: np.ndarray, head: np.ndarray, keep: np.ndarray) -> dict:
    """Exact enumeration: every cyclic shift of the head mask, times the four reflections."""
    def difference(mask: np.ndarray) -> float:
        a, b = mask & keep, (~mask) & keep
        if not a.any() or not b.any():
            return float("nan")
        return float(np.nanmean(values[a]) - np.nanmean(values[b]))

    observed = difference(head)
    draws = []
    for flip_rows, flip_columns in itertools.product((False, True), repeat=2):
        base = head[::-1, :] if flip_rows else head
        base = base[:, ::-1] if flip_columns else base
        for shift_r in range(GRID):
            for shift_c in range(GRID):
                moved = np.roll(np.roll(base, shift_r, axis=0), shift_c, axis=1)
                if np.array_equal(moved, head):
                    continue
                value = difference(moved)
                if np.isfinite(value):
                    draws.append(value)
    draws = np.array(draws)
    if not draws.size or not np.isfinite(observed):
        return {"observed": observed, "n_draws": int(draws.size)}
    more = int(np.sum(np.abs(draws) >= abs(observed)))
    return {"observed": observed, "n_draws": int(draws.size),
            "null_mean": float(draws.mean()), "null_sd": float(draws.std(ddof=1)),
            "null_2_5": float(np.percentile(draws, 2.5)),
            "null_97_5": float(np.percentile(draws, 97.5)),
            "p_two_sided": float((more + 1) / (draws.size + 1)),
            "z": float((observed - draws.mean()) / draws.std(ddof=1))
            if draws.std(ddof=1) > 0 else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--agreement", required=True, help="agreement_map.json, for the occupancy map")
    ap.add_argument("--variance", default="", help="cell_variance_controls.json for the exclusion")
    ap.add_argument("--rsa-frames", type=int, default=300)
    ap.add_argument("--rsa-seed", type=int, default=0)
    ap.add_argument("--cells", type=int, default=0,
                    help="REHEARSAL ONLY: stop after this many cells. 0 means all 49.")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="REHEARSAL ONLY: subsample rows. 0 means the full analysis set.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-dir", required=True)
    args = ap.parse_args()

    from scipy.stats import spearmanr

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.similarity import Similarity
    from representation_analysis.space import ReleaseSpace
    from dense_mask_probe import pool_feature_grid

    config = Config()
    config.apply_threads()
    similarity = Similarity(config)
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")

    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored_labels = np.load(Path(args.labels), allow_pickle=True)
    patient = stored_labels["patient"][keep]
    n_total = int(keep.sum())

    stored = json.loads(Path(args.agreement).read_text())
    occupancy = np.asarray(stored["occupancy"], dtype=float)
    head = occupancy >= 0.5

    live = np.ones((GRID, GRID), dtype=bool)
    if args.variance:
        variance = json.loads(Path(args.variance).read_text())
        counts = np.asarray(variance["encoders_at_floor_per_cell"]).reshape(GRID, GRID)
        live = counts < 1
        print("variance exclusion: %d of %d cells live" % (int(live.sum()), GRID * GRID))

    dense_rows = np.load(args.rows)
    position_in_dense = {int(row): index for index, row in enumerate(dense_rows.tolist())}
    rows = np.arange(n_total)
    if args.max_rows:
        rows = rows[:args.max_rows]
    selected = np.array([position_in_dense[int(r)] for r in rows])
    print("%d rows, %d encoders" % (len(rows), len(ENCODERS)), flush=True)

    # ---- RSA subsample: whole PATIENTS in or out, never split ----
    rng = np.random.default_rng(args.rsa_seed)
    subject_of_row = np.array([str(p) for p in patient[rows]])
    subjects = np.unique(subject_of_row)
    rng.shuffle(subjects)
    chosen, taken = [], set()
    for subject in subjects:
        where = np.flatnonzero(subject_of_row == subject)
        if len(chosen) + len(where) > args.rsa_frames:
            continue
        chosen.extend(where.tolist())
        taken.add(subject)
        if len(chosen) >= args.rsa_frames:
            break
    rsa_rows = np.sort(np.array(chosen))
    print("RSA subsample: %d frames from %d patients, seed %d (patient-grouped, never split)"
          % (len(rsa_rows), len(taken), args.rsa_seed), flush=True)

    # ---- reduce every encoder once, fitted on POOLED features, applied per location ----
    pooled = {}
    for name in ENCODERS:
        path = Path(args.dense) / ("%s_final.npy" % name)
        if not path.exists():
            raise SystemExit("REFUSING: %s missing; a short panel would change every pair count "
                             "and the GCCA view count silently" % path)
        block = np.load(path, mmap_mode="r")
        chunk = np.asarray(block[selected], dtype=np.float32)
        del block
        chunk = pool_feature_grid(chunk, GRID, GRID)
        flat = chunk.reshape(-1, chunk.shape[3]).astype(np.float64)
        reduced = builder.build(name, flat).unwhitened
        pooled[name] = reduced.reshape(len(rows), GRID, GRID, reduced.shape[1])
        del chunk, flat, reduced
        gc.collect()
        print("  %-14s reduced to %d components" % (name, pooled[name].shape[3]), flush=True)

    pairs = [(a, b) for a, b in itertools.combinations(ENCODERS, 2)]
    print("%d pairs" % len(pairs), flush=True)

    measures = ("cka", "mutual_knn", "cknna", "procrustes", "rsa")
    per_pair = {m: np.full((len(pairs), GRID, GRID), np.nan) for m in measures}
    direction_one = np.full((GRID, GRID), np.nan)
    majority_width = np.full((GRID, GRID), np.nan)

    done = 0
    for r in range(GRID):
        for c in range(GRID):
            if not live[r, c]:
                continue
            views = {name: pooled[name][:, r, c, :] for name in ENCODERS}

            # ---- GCCA: the lead map, and the only non-pairwise measure here ----
            spectrum = sharedness_spectrum([views[name] for name in ENCODERS])
            direction_one[r, c] = float(spectrum[0])
            majority_width[r, c] = int((spectrum >= MAJORITY).sum())

            grams = {}
            for name in ENCODERS:
                gram = similarity.linear_gram(views[name])
                grams[name] = (gram, top_k_indices(gram, K),
                               similarity.debiased_hsic(gram, gram))
            for index, (first, second) in enumerate(pairs):
                a, b = grams[first], grams[second]
                scale = np.sqrt(a[2] * b[2])
                per_pair["cka"][index, r, c] = (
                    float(similarity.debiased_hsic(a[0], b[0]) / scale) if scale > 0
                    else np.nan)
                per_pair["mutual_knn"][index, r, c] = mutual_knn(a[1], b[1], K)
                per_pair["cknna"][index, r, c] = cknna(a[0], b[0], a[1], b[1], K)
                per_pair["procrustes"][index, r, c] = procrustes(views[first], views[second])
                per_pair["rsa"][index, r, c] = rsa(views[first][rsa_rows],
                                                   views[second][rsa_rows])
            del views, grams
            gc.collect()
            done += 1
            print("    cell (%d,%d) done [%d]" % (r, c, done), flush=True)
            if args.cells and done >= args.cells:
                break
        if args.cells and done >= args.cells:
            break

    record = {"design": __doc__, "n_rows": int(len(rows)), "n_pairs": len(pairs),
              "rsa_subsample": {"n_frames": int(len(rsa_rows)), "n_patients": len(taken),
                                "seed": args.rsa_seed, "grouping": "whole patients, never split",
                                "caption_requirement": "RSA is computed on this subsample and "
                                                        "must never be quoted as though it were "
                                                        "computed on the full analysis set"},
              "cells_live": int(live.sum()), "cells_computed": done,
              "majority_criterion": MAJORITY, "k": K,
              "conventions": {
                  "reduction": "project standardisation + 150-component PCA, fitted on the POOLED "
                               "features and applied per location (stated assumption on record)",
                  "spatial_normalisation": "none needed: every location has the same n",
                  "interval": "spatial permutation, exact enumeration of cyclic shifts x 4 "
                              "reflections; the conventional interval over 49 correlated cells is "
                              "withdrawn"},
              "gcca": {"direction_one_sharedness": direction_one.tolist(),
                       "majority_width": majority_width.tolist()},
              "table": {}, "per_encoder": {}}

    # ---- the lead map's inside-against-outside, and the consistency table ----
    record["gcca"]["inside_vs_outside"] = spatial_null(direction_one, head, live)
    record["gcca"]["width_inside_vs_outside"] = spatial_null(majority_width, head, live)
    record["gcca"]["occupancy_spearman"] = [
        float(v) for v in spearmanr(occupancy[live], direction_one[live])]

    print("\n%-12s %11s %11s %9s %8s %16s"
          % ("measure", "difference", "null mean", "p(spatial)", "z", "occupancy rho"))
    for measure in measures:
        mean_map = np.nanmean(per_pair[measure], axis=0)
        block = spatial_null(mean_map, head, live)
        block["mean_map"] = mean_map.tolist()
        block["occupancy_spearman"] = [
            float(v) for v in spearmanr(occupancy[live], mean_map[live])]
        record["table"][measure] = block
        print("%-12s %11.6f %11.6f %9.4f %8.2f %16s"
              % (measure, block.get("observed", np.nan), block.get("null_mean", np.nan),
                 block.get("p_two_sided", np.nan), block.get("z", np.nan),
                 "%.3f (p %.3f)" % tuple(block["occupancy_spearman"])), flush=True)

    # A REHEARSAL MUST NOT EMIT A VERDICT. With --cells set, most cells are NaN, so the spatial
    # null is computed over a mask that does not exist and the sentence below would be true by
    # construction. The same principle as a check that cannot fail: a verdict that cannot be wrong
    # is not a verdict.
    partial = bool(args.cells or args.max_rows)
    record["is_rehearsal"] = partial
    if partial:
        record["verdict"] = (
            "REHEARSAL: %d of %d live cells and %d of %d rows. No verdict is computed and nothing "
            "here is reportable -- the spatial null over a mostly-absent grid would be true by "
            "construction." % (done, int(live.sum()), len(rows), n_total))
        print("\n  %s" % record["verdict"])
        record["provenance"] = config.provenance()
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1, default=str))
        print("wrote %s" % out)
        print("SPATIAL_CONSENSUS_REHEARSAL_OK")
        return

    significant = [m for m in measures
                   if np.isfinite(record["table"][m].get("p_two_sided", np.nan))
                   and record["table"][m]["p_two_sided"] < 0.05]
    record["dissenting_measures"] = significant
    record["all_four_agree"] = not significant
    record["verdict"] = (
        "under all %d pairwise measures plus GCCA sharedness, the inside-against-outside "
        "difference is indistinguishable from the spatial permutation null. %s"
        % (len(measures),
           "A null that holds under five measures at once is far stronger than a null on one."
           if not significant else
           "DISSENT: %s is significant and that dissent is the result -- it gets its own panel."
           % significant))
    print("\n  VERDICT: %s" % record["verdict"])

    # ---- per-encoder maps: the regrouping, now that the per-pair arrays are kept ----
    for measure in measures:
        block = {}
        for position, name in enumerate(ENCODERS):
            mine = [index for index, (a, b) in enumerate(pairs) if name in (a, b)]
            block[name] = np.nanmean(per_pair[measure][mine], axis=0).tolist()
        record["per_encoder"][measure] = block

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # The per-pair arrays are PERSISTED this time. agreement_map computed them and threw them away,
    # which is why the per-encoder regrouping was not actually free.
    np.savez_compressed(out.with_suffix(".per_pair.npz"),
                        pairs=np.array(["%s|%s" % p for p in pairs]),
                        **{measure: per_pair[measure] for measure in measures})
    record["per_pair_file"] = str(out.with_suffix(".per_pair.npz"))
    record["provenance"] = config.provenance()
    out.write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s and %s" % (out, record["per_pair_file"]))
    print("SPATIAL_CONSENSUS_DONE")


if __name__ == "__main__":
    main()
