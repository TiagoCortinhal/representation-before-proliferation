#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E2: panel agreement on four measures, in the frozen 150-component unwhitened space.

Fresh producer, written from the frozen specification and the producer table of 7 November 2026.
Nothing is copied from cka_two_intervals.py or procrustes_calibrated.py; the tested pieces are
IMPORTED:

  pair_sets.all_120 / without_lineage_117 / lineage   the pair-set layer, one definition each
  frozen.neighbourhood                                k, its category and the chance level
  frozen.encoder_bootstrap                            the 2,000-draw encoder interval
  frozen.stamp / frozen.realised / frozen.write_json  the configuration block and the gate
  reference_metrics.AlignmentMetrics                  vendored mutual k-NN and CKNNA
  procrustes_calibrated.procrustes_similarity         the nuclear-norm Procrustes similarity
  representation_analysis.similarity.Similarity       debiased linear CKA
  representation_analysis.space.ReleaseSpace          the only route to the analysis space

What it writes, per the table:

* for each of debiased CKA, Procrustes, mutual k-NN and CKNNA: the full 16x16 matrix with its
  encoder order; the mean over all 120 pairs, over the 117 without the lineage stratum, and each
  of the 3 lineage pairs individually;
* a 2,000-draw encoder-bootstrap 95% interval on the 120 and the 117 means;
* a patient-bootstrap interval on the 3-pair mean, FETAL PLANES only;
* for the neighbour measures, k, the chance level and the enrichment over it;
* every cell carries n, k and chance, so no value can be read at the wrong scale.

The patient arm refits the analysis space on every replicate, because resampling patients changes
the rows the space is fitted on; a space fitted once and reused would make the interval narrower
than the estimator it describes. That is the expensive half, so the record is FLUSHED after the
panel stage and again at the end: a failure in the patient arm cannot cost the matrices.

Scope limits, stated rather than implied. One space (150 components, standardise, unwhitened):
`midl_frozen_config.json` fixes it, and the resolved majority crossing is a reported dimension,
not a space to measure in. The patient arm covers the 3-pair lineage stratum only: at full n the
same arm over all 120 cells was measured at about 300 h, and the stratum is where the ruling
assigns the patient unit.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

import frozen

import knn_measures


def masked_top_k(gram: np.ndarray, k: int, origin: np.ndarray) -> np.ndarray:
    """Each row's k largest entries, with the row's own copies excluded.

    `origin` is each replicate row's index in the cohort, so rows with equal `origin` are copies of
    one frame. The diagonal is excluded as `knn_measures.top_k_indices` does it, and so is every
    other row sharing the same origin: a copy is otherwise its own twin's nearest neighbour and the
    measure reads the resampling, not the representation.
    """
    work = gram.copy()
    np.fill_diagonal(work, -np.inf)
    order = np.argsort(origin, kind="stable")
    boundaries = np.flatnonzero(np.diff(origin[order])) + 1
    for group in np.split(order, boundaries):
        if len(group) > 1:
            work[np.ix_(group, group)] = -np.inf
    return np.argsort(-np.round(work, 12), axis=1, kind="stable")[:, :k]


def replicate_chance(origin: np.ndarray, k: int) -> float:
    """Mean chance level under the copy exclusion: k/(n - c) averaged over rows."""
    _unique, counts = np.unique(origin, return_counts=True)
    per_row = np.repeat(counts, counts).astype(np.float64)
    return float(np.mean(k / (len(origin) - per_row)))
import pair_sets
from fast_calibrate import cka_from_grams, centred_gram, hsic_unbiased_fast
from procrustes_calibrated import procrustes_similarity
from reference_metrics import AlignmentMetrics
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.similarity import Similarity
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
MEASURES = ("debiased_cka", "procrustes", "mutual_knn", "cknna")
NEIGHBOUR_MEASURES = ("mutual_knn", "cknna")
TOLERANCE = 1e-9
"""The tolerance every reproduction and route check in this producer is judged against, matching
E16's band. Named once: a tolerance baked into a field name is a tolerance nobody can see."""


def build_args():
    ap = argparse.ArgumentParser(description="E2: panel agreement, four measures")
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"))
    ap.add_argument("--frame-list", default=None,
                    help="npz frame list; required for any cohort other than FETAL PLANES, and "
                         "the route E7 and E20 reuse this producer through")
    ap.add_argument("--pooling", default="native", choices=("native", "mean"),
                    help="S1 reuses this producer with mean pooling")
    ap.add_argument("--encoder-replicates", type=int, default=2000)
    ap.add_argument("--patient-replicates", type=int, default=200)
    ap.add_argument("--group-from", default=None,
                    help="npz with a row-aligned `group` label: one patient unit per cohort. African uses its merged patient-and-duplicate groups; FETAL PLANES and UCL use their patient column; HC18 has no identifiers.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="smoke only: cap the rows. A capped run is marked in the record and must "
                         "never be quoted")
    ap.add_argument("--skip-patient", action="store_true",
                    help="write the panel stage only; the patient arm is the hours-long half")
    ap.add_argument("--check-against", default=None,
                    help="an existing JSON whose CKA numbers this run must reproduce; the "
                         "comparison is printed and recorded, and nothing is loaded from it")
    ap.add_argument("--k", type=int, default=0,
                    help="pin the neighbourhood k (the k=5 cross-cohort arm). 0 keeps the frozen "
                         "n-derived k. Recorded in the stamp; chance becomes k/(n-1).")
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="L2-normalise features before mutual_knn and cknna (decision A). "
                         "none reproduces v1; CKA, Procrustes and RSA are unaffected either way.")
    ap.add_argument("--out", required=True)
    return ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")


def views_for(args, keep, cache: Path, builder) -> dict:
    out = {}
    for name in PANEL:
        path = cache / ("E_%s.npy" % name)
        if not path.exists():
            raise SystemExit("REFUSING: no cache for %s at %s" % (name, path))
        block = np.load(path)
        if keep is not None:
            block = block[keep]
        out[name] = builder.build(name, block.astype(np.float64)).unwhitened
        del block
        gc.collect()
    widths = {name: int(matrix.shape[1]) for name, matrix in out.items()}
    if len(set(widths.values())) != 1:
        raise SystemExit("REFUSING: mismatched widths %s; Procrustes is undefined across them"
                         % widths)
    return out


class GramCache:
    """Centred Grams and self-HSICs, each computed once per encoder.

    The library route rebuilds both Grams per pair and recomputes each self-term fifteen times
    over the panel. At n = 12,058 that is the difference between a run that fits its wall and one
    that does not; the arithmetic is identical.
    """

    def __init__(self, views: dict):
        self.views = views
        self.grams = {}
        self.selfs = {}

    def gram(self, name: str):
        if name not in self.grams:
            self.grams[name] = centred_gram(self.views[name])
            self.selfs[name] = hsic_unbiased_fast(self.grams[name], self.grams[name])
        return self.grams[name], self.selfs[name]

    def cka(self, left: str, right: str) -> float:
        gram_left, self_left = self.gram(left)
        gram_right, self_right = self.gram(right)
        return float(cka_from_grams(gram_left, gram_right, self_left, self_right))


def _l2(x, normalise):
    if normalise != "l2":
        return x
    import numpy as _np
    return x / (_np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def measure_functions(similarity: Similarity, k: int, normalise: str = "l2") -> dict:
    """One callable per measure. The neighbour measures take k; the spectral ones do not.

    normalise applies to mutual_knn and cknna ONLY (decision A): l2 L2-normalises each feature
    vector first (Huh et al. / Tayebi Arasteh preprocessing); none is the v1 inner-product route.
    CKA and Procrustes are unaffected.
    """
    def cka(left, right):
        return float(similarity.debiased_cka(left, right))

    def procrustes(left, right):
        return float(procrustes_similarity(left, right))

    def mutual_knn(left, right):
        left, right = _l2(left, normalise), _l2(right, normalise)
        return float(AlignmentMetrics.mutual_knn(torch.from_numpy(left), torch.from_numpy(right),
                                                 topk=k))

    def cknna(left, right):
        left, right = _l2(left, normalise), _l2(right, normalise)
        # The frozen rule: never clamp k. Below CKNNA's minimum the measure is NOT ESTIMABLE and
        # the value is NaN, which the write gate nulls with its reason recorded.
        if int(k) < int(frozen.K_MIN.get("cknna", 2)):
            return float("nan")
        return float(AlignmentMetrics.cknna(torch.from_numpy(left), torch.from_numpy(right),
                                            topk=k))

    return {"debiased_cka": cka, "procrustes": procrustes, "mutual_knn": mutual_knn,
            "cknna": cknna}


def matrix_for(values: dict, order) -> list:
    size = len(order)
    out = np.full((size, size), np.nan)
    position = {name: i for i, name in enumerate(order)}
    for (a, b), value in values.items():
        i, j = position[a], position[b]
        out[i, j] = out[j, i] = value
    np.fill_diagonal(out, 1.0)
    return out.tolist()


def main() -> None:
    args = build_args()
    config = Config()
    config.apply_threads()
    similarity = Similarity(config)
    source = FrameSource(config, condition="no-text")

    if args.frame_list:
        import frame_lists
        spec, _paths, rows, patient, _plane = frame_lists.read(args.frame_list)
        keep = np.asarray(rows, dtype=int)
        patient = np.asarray(patient)
        cohort_name = frozen.cohort_of(args.frame_list)
    else:
        if args.cohort != "FETAL_PLANES":
            raise SystemExit("REFUSING: --frame-list is required for cohort %s" % args.cohort)
        cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
        keep = np.asarray(cohort.keep)
        patient = np.load(args.labels, allow_pickle=True)["patient"][keep]
        cohort_name = "FETAL_PLANES"

    if args.max_rows and args.max_rows < (len(keep) if keep.dtype != bool else int(keep.sum())):
        if keep.dtype == bool:
            chosen = np.flatnonzero(keep)[: args.max_rows]
            keep = np.zeros_like(keep)
            keep[chosen] = True
            patient = np.load(args.labels, allow_pickle=True)["patient"][keep]
        else:
            keep = keep[: args.max_rows]
            patient = patient[: args.max_rows]
        print("SMOKE: rows capped at %d. This record is marked capped and must not be quoted."
              % args.max_rows, flush=True)

    n_rows = int(keep.sum()) if keep.dtype == bool else int(len(keep))
    hood = frozen.neighbourhood(n_rows, "mutual_knn")
    k, chance = int(hood["k"]), float(hood["chance"])
    k_override = None
    if args.k:
        k_override = {"requested_k": int(args.k), "frozen_k": int(hood["k"]) if hood["k"] else None,
                      "frozen_chance": (float(hood["chance"]) if hood["chance"] else None),
                      "method": "k pinned by --k (the k=5 cross-cohort arm); chance recomputed as "
                                "k/(n-1); the frozen neighbourhood is recorded beside it"}
        k = int(args.k)
        chance = float(k) / float(n_rows - 1)
    components = int(frozen.axis("analysis_space", "components"))
    import patient_unit

    patient, patient_unit_record = patient_unit.apply(args.group_from, patient)
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    print("E2 CONFIGURATION", flush=True)
    print("  cohort      %s | rows %d | patients %d"
          % (cohort_name, n_rows, len(set(np.asarray(patient).tolist()))), flush=True)
    print("  space       standardise -> %d components -> unwhitened (the frozen space)"
          % components, flush=True)
    print("  k / chance  %d / %.6f  (%s)" % (k, chance, hood.get("category")), flush=True)
    print("  measures    %s" % ", ".join(MEASURES), flush=True)
    print("  cache       %s" % args.cache, flush=True)

    views = views_for(args, keep, Path(args.cache), builder)
    functions = measure_functions(similarity, k, args.normalise)

    sets = {"all_120": [tuple(p) for p in pair_sets.all_120()],
            "without_lineage_117": [tuple(p) for p in pair_sets.without_lineage_117()],
            "lineage_measured_3": [tuple(p) for p in pair_sets.lineage()]}
    for label, pairs in sets.items():
        print("  pair set    %-22s %3d pairs" % (label, len(pairs)), flush=True)
    if len(sets["all_120"]) != len(list(itertools.combinations(PANEL, 2))):
        raise SystemExit("REFUSING: all_120 holds %d pairs, the panel gives %d"
                         % (len(sets["all_120"]), len(list(itertools.combinations(PANEL, 2)))))

    record = {
        "cohort": cohort_name,
        "n_rows": n_rows,
        "n_patients": int(len(set(np.asarray(patient).tolist()))),
        "k": k,
        "chance_level": chance,
        "k_category": hood.get("category"),
        "components": components,
        "space": "standardise -> %d -> unwhitened" % components,
        "pooling": args.pooling,
        "d_over_n": components / float(n_rows),
        "rows_capped_for_smoke": bool(args.max_rows),
        "measure_source": "Similarity.debiased_cka and procrustes_similarity here; mutual_knn and "
                          "cknna from the vendored reference_metrics.py",
        "pair_set_sizes": {label: len(pairs) for label, pairs in sets.items()},
        "measures": {},
    }

    # ---------------- stage 1: matrices, means, encoder intervals ----------------
    grams = GramCache(views)
    for measure in MEASURES:
        began = time.time()
        function = functions[measure]
        cells = {}
        for index, (a, b) in enumerate(sets["all_120"]):
            if measure == "debiased_cka":
                value = grams.cka(a, b)          # the cached-Gram route, O(n^2) per pair
            else:
                value = function(views[a], views[b])
            cells[(a, b)] = value
            if index < 2 or (index + 1) % 20 == 0:
                each = (time.time() - began) / (index + 1)
                print("    %-14s %3d/%d pairs  %.2f s each  projected %.1f min"
                      % (measure, index + 1, len(sets["all_120"]), each,
                         each * len(sets["all_120"]) / 60.0), flush=True)
        entry = {
            "matrix_16x16": matrix_for(cells, PANEL),
            "encoder_order": list(PANEL),
            "cells": {"%s|%s" % (a, b): {"value": value, "n": n_rows, "k": k,
                                         "chance_level": chance}
                      for (a, b), value in cells.items()},
            "means": {}, "encoder_interval": {},
        }
        for label, pairs in sets.items():
            values = np.asarray([cells[pair] for pair in pairs], dtype=float)
            entry["means"][label] = {"mean": float(np.mean(values)), "n_pairs": len(pairs),
                                     "n": n_rows, "k": k, "chance_level": chance}
        entry["lineage_pairs_individually"] = {
            "%s|%s" % (a, b): {"value": cells[(a, b)], "n": n_rows, "k": k,
                               "chance_level": chance}
            for a, b in sets["lineage_measured_3"]}
        for label in ("all_120", "without_lineage_117"):
            pairs = sets[label]
            values = np.asarray([cells[pair] for pair in pairs], dtype=float)
            entry["encoder_interval"][label] = frozen.encoder_bootstrap(
                pairs, values, encoders=list(PANEL), draws=args.encoder_replicates,
                seed=args.seed)
        if measure in NEIGHBOUR_MEASURES:
            for label in sets:
                mean = entry["means"][label]["mean"]
                entry["means"][label]["enrichment_over_chance"] = float(mean / chance)
        entry["seconds"] = time.time() - began
        record["measures"][measure] = entry
        print("  %-14s all_120 %.6f  without_lineage_117 %.6f  lineage_3 %.6f  [%.1f s]"
              % (measure, entry["means"]["all_120"]["mean"],
                 entry["means"]["without_lineage_117"]["mean"],
                 entry["means"]["lineage_measured_3"]["mean"], entry["seconds"]), flush=True)

    # ---- the route check: the fast CKA against the library's own, at this run's n ----
    sample = sets["all_120"][:: max(1, len(sets["all_120"]) // 6)][:6]
    differences = []
    for a, b in sample:
        fast = grams.cka(a, b)
        exact = float(similarity.debiased_cka(views[a], views[b]))
        differences.append({"pair": "%s|%s" % (a, b), "fast": fast, "library": exact,
                            "abs_difference": abs(fast - exact)})
        print("  ROUTE CHECK %-26s fast %.12f  library %.12f  |diff| %.3e"
              % ("%s|%s" % (a, b), fast, exact, abs(fast - exact)), flush=True)
    worst = max(d["abs_difference"] for d in differences) if differences else float("nan")
    record["cka_route_check"] = {
        "pairs_checked": len(differences), "per_pair": differences,
        "max_abs_difference": worst, "tolerance": TOLERANCE,
        "passes": bool(worst < TOLERANCE),
        "limitation": "cka_from_grams divides by scale + 1e-6 where the library divides by "
                      "scale, so the two agree only to that regularisation",
        "measure_source": "fast_calibrate.cka_from_grams against Similarity.debiased_cka"}
    print("  ROUTE CHECK worst |diff| %.3e against tolerance 1e-09: %s"
          % (worst, "passes" if worst < 1e-9 else "FAILS"), flush=True)

    partial = Path(args.out).with_suffix(".partial.json")
    frozen.stamp(record, cohort_name, n_rows, width=components, k=k, chance=chance,
                 width_criterion="analysis_space_components",
                 encoder_order=list(PANEL), extra={"stage": "panel_only"})
    if k_override is not None:
        record["k_override"] = k_override
    record["normalise_method"] = ("mutual_knn and cknna on L2-normalised features (decision A); "
                                  "CKA and Procrustes unaffected" if args.normalise == "l2"
                                  else "inner product, unnormalised (v1)")
    record["outlier_removal_method"] = ("we do NOT remove outliers; Huh et al. remove at q=0.95 "
                                        "in prepare_features; see the E2 outlier sensitivity")
    record["realised"] = frozen.realised(cohort=cohort_name, frame_list=args.frame_list,
                                         cache=args.cache, n_rows=n_rows,
                                         extra={"pooling": args.pooling,
                                                "measures": list(MEASURES)})
    frozen.write_json(str(partial), record)
    print("  flushed the panel stage to %s" % partial.name, flush=True)

    # ---------------- the reproduction check, if asked ----------------
    if args.check_against:
        other = json.loads(Path(args.check_against).read_text())
        block = (other.get("widths") or {}).get("pc150", {})
        theirs = block.get("observed_means", {})
        ours = {label: record["measures"]["debiased_cka"]["means"][label]["mean"]
                for label in sets}
        comparison = {}
        # A stored value at a different n is not a reproduction target. Comparing across n would
        # print DIFFERS for a run that is behaving correctly, which is worse than not comparing.
        comparable = (int(other.get("n_frames") or -1) == n_rows) and not args.max_rows
        for label in ("all_120", "without_lineage_117", "lineage_measured_3"):
            if label in theirs:
                difference = abs(float(theirs[label]) - ours[label])
                comparison[label] = {"theirs": float(theirs[label]), "ours": ours[label],
                                     "abs_difference": difference,
                                     "comparable": bool(comparable),
                                     "tolerance": TOLERANCE,
                                     "agrees": bool(comparable and difference < TOLERANCE)}
        record["cka_reproduction_check"] = {
            "source_path": str(args.check_against),
            "rows_theirs": other.get("n_frames"), "rows_ours": n_rows,
            "per_set": comparison,
            "comparable": bool(comparable),
            "scope": "the stored file is one measure in one space with two interval units; only "
                     "its CKA means are comparable, only at equal n, and nothing is loaded from it"}
        if not comparable:
            print("  CHECK NOT COMPARABLE: stored record is at n=%s, this run is at n=%d%s. "
                  "Differences below are expected and are not a reproduction failure."
                  % (other.get("n_frames"), n_rows,
                     " (rows capped for smoke)" if args.max_rows else ""), flush=True)
        for label, cell in comparison.items():
            print("  CHECK %-22s stored %.12f  ours %.12f  |diff| %.3e  %s"
                  % (label, cell["theirs"], cell["ours"], cell["abs_difference"],
                     ("agrees" if cell["agrees"] else "DIFFERS") if comparable
                     else "not comparable"), flush=True)

    # ---------------- stage 2: the patient arm on the 3-pair stratum ----------------
    if args.skip_patient or cohort_name != "FETAL_PLANES":
        record["patient_interval"] = {
            "status": "not run",
            "reason": ("FETAL PLANES only, by the table" if cohort_name != "FETAL_PLANES"
                       else "--skip-patient")}
        print("  patient arm NOT run: %s" % record["patient_interval"]["reason"], flush=True)
    else:
        lineage = sets["lineage_measured_3"]
        subjects = np.array(sorted(set(np.asarray(patient).tolist())))
        index_of = {s: np.flatnonzero(np.asarray(patient) == s) for s in subjects}
        rng = np.random.default_rng(args.seed)
        draws = {measure: [] for measure in MEASURES}
        copies_excluded, chance_under_exclusion = [], []
        # The raw blocks for the encoders in the stratum are read ONCE. Reading them inside the
        # replicate loop would re-read about 30 MB per encoder per replicate -- tens of GB of
        # identical bytes for a result that cannot change.
        needed = sorted({name for pair in lineage for name in pair})
        raw_blocks = {}
        for name in needed:
            block = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep]
            raw_blocks[name] = block.astype(np.float64)
            del block
            gc.collect()
        print("  patient arm: %d encoders in the stratum, blocks held in memory (%s)"
              % (len(needed), ", ".join(needed)), flush=True)
        began = time.time()
        for replicate in range(args.patient_replicates):
            drawn = rng.choice(len(subjects), size=len(subjects), replace=True)
            rows = np.concatenate([index_of[subjects[i]] for i in drawn])
            refit = {}
            for a, b in lineage:
                for name in (a, b):
                    if name not in refit:
                        refit[name] = builder.build(
                            name, raw_blocks[name][rows]).unwhitened
            # k is PINNED at the panel's k. frozen.neighbourhood(len(rows)) would move it with
            # the replicate's row count, so two replicates would not be measuring the same thing.
            functions_replicate = measure_functions(similarity, int(k), args.normalise)
            grams_replicate = GramCache(refit)
            refit_knn = ({name: _l2(refit[name], args.normalise) for name in refit}
                         if args.normalise == "l2" else refit)
            grams_knn = GramCache(refit_knn)
            neighbours_replicate = {}
            for name in refit:
                neighbours_replicate[name] = masked_top_k(grams_knn.gram(name)[0], int(k), rows)
            for measure in MEASURES:
                if measure == "debiased_cka":
                    values = [grams_replicate.cka(a, b) for a, b in lineage]
                elif measure == "procrustes":
                    values = [functions_replicate[measure](refit[a], refit[b])
                              for a, b in lineage]
                elif measure == "mutual_knn":
                    values = [knn_measures.mutual_knn_sparse(neighbours_replicate[a],
                                                             neighbours_replicate[b], int(k))
                              for a, b in lineage]
                else:
                    values = [knn_measures.cknna_sparse(grams_knn.gram(a)[0],
                                                        grams_knn.gram(b)[0],
                                                        neighbours_replicate[a],
                                                        neighbours_replicate[b], int(k))
                              for a, b in lineage]
                draws[measure].append(float(np.mean(values)))
            copies_excluded.append(int(len(rows) - len(set(rows.tolist()))))
            chance_under_exclusion.append(replicate_chance(rows, int(k)))
            del neighbours_replicate
            del grams_replicate
            del refit
            gc.collect()
            if replicate < 3 or (replicate + 1) % 20 == 0:
                each = (time.time() - began) / (replicate + 1)
                print("    %d/%d patient replicates  %.1f s each  projected %.1f min"
                      % (replicate + 1, args.patient_replicates, each,
                         each * args.patient_replicates / 60.0), flush=True)
        record["patient_interval"] = {
            "status": "ok", "draws": args.patient_replicates,
            "scope": "the 3-pair lineage stratum, at full n",
            "unit": "patient (resampled with replacement, the analysis space refitted on each "
                    "replicate)",
            "k": int(k),
            "k_method": "pinned at the panel's k, not recomputed from each replicate's row count",
            "copies_excluded_mean": float(np.mean(copies_excluded)) if copies_excluded else None,
            "copies_excluded_min": int(np.min(copies_excluded)) if copies_excluded else None,
            "copies_excluded_max": int(np.max(copies_excluded)) if copies_excluded else None,
            "chance_under_exclusion_mean": (float(np.mean(chance_under_exclusion))
                                            if chance_under_exclusion else None),
            "chance_without_exclusion": float(chance),
            "exclusion_method": "within a replicate, every row sharing a row's original cohort "
                                "index -- itself and its copies -- is excluded before the top-k "
                                "selection, so a duplicated frame cannot be its own twin's "
                                "neighbour; n keeps the copies and k is unchanged, so the chance "
                                "level is the mean of k/(n - c) over rows with c copies",
            "neighbour_measures_affected": ["mutual_knn", "cknna"],
            "spectral_measures_unchanged": ["debiased_cka", "procrustes"],
            "per_measure": {}}
        for measure in MEASURES:
            series = np.asarray(draws[measure], dtype=float)
            usable = series[np.isfinite(series)]
            observed = record["measures"][measure]["means"]["lineage_measured_3"]["mean"]
            interval = ([float(np.percentile(usable, 2.5)), float(np.percentile(usable, 97.5))]
                        if usable.size else [float("nan"), float("nan")])
            record["patient_interval"]["per_measure"][measure] = {
                "observed": float(observed),
                "observed_method": "the three-pair mean from the same matrices as "
                                   "means.lineage_measured_3; this is the point value",
                "interval": interval,
                "mean_of_draws": float(np.mean(usable)) if usable.size else float("nan"),
                "mean_of_draws_method": "the mean over bootstrap replicates, NOT the point value",
                "observed_inside_interval": bool(interval[0] <= observed <= interval[1]),
                "n": int(n_rows), "k": int(k),
                "chance_level": (float(np.mean(chance_under_exclusion))
                                 if chance_under_exclusion else float(chance)),
                "replicates_usable": int(usable.size)}
            cell = record["patient_interval"]["per_measure"][measure]
            print("  patient %-14s observed %.6f  95%% [%.6f, %.6f]  draw mean %.6f  "
                  "inside %s  (%d usable)"
                  % (measure, cell["observed"], cell["interval"][0], cell["interval"][1],
                     cell["mean_of_draws"], cell["observed_inside_interval"],
                     cell["replicates_usable"]), flush=True)
        outside = sorted(name for name, cell
                         in record["patient_interval"]["per_measure"].items()
                         if not cell["observed_inside_interval"])
        record["patient_interval"]["acceptance_observed_inside_interval"] = not outside
        record["patient_interval"]["acceptance_failed_measures"] = outside
        print("  copies excluded per draw: mean %.1f [%d, %d] | chance under exclusion %.6f "
              "against %.6f without"
              % (record["patient_interval"]["copies_excluded_mean"],
                 record["patient_interval"]["copies_excluded_min"],
                 record["patient_interval"]["copies_excluded_max"],
                 record["patient_interval"]["chance_under_exclusion_mean"], chance), flush=True)
        if outside:
            print("  ACCEPTANCE FAILED: the observed value is outside its interval for %s"
                  % ", ".join(outside), flush=True)

    frozen.stamp(record, cohort_name, n_rows, width=components, k=k, chance=chance,
                 width_criterion="analysis_space_components",
                 encoder_order=list(PANEL),
                 extra={"stage": "complete" if not args.skip_patient else "panel_only",
                        "encoder_replicates": args.encoder_replicates,
                        "patient_replicates": args.patient_replicates})
    record["tie_policy_method"] = (
        "the vendored AlignmentMetrics route (torch.topk) selects the k "
        "largest off-diagonal entries; ties resolve as torch does. This is "
        "the REFERENCE route for every reported mutual k-NN and CKNNA value. "
        "E4/E9 uses a stable argsort and differs by at most 2e-05 per pair")
    record["space_fit_rows"] = frozen.space_fit(np.flatnonzero(keep), "the cohort rows")
    record["quotation_method"] = (
        "E2's vendored AlignmentMetrics values are the quoted ones for the k = 49 headline; E4/E9's stable-sort values are quoted for the k = 1-49 curve and the same-patient-barred arm, and the two differ by at most 2e-05 per pair")
    record["patient_unit"] = patient_unit_record
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record)
    print("\nwrote %s" % args.out, flush=True)
    print("E2_AGREEMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
