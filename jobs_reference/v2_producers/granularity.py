#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Agreement as a function of GRANULARITY: do sixteen encoders agree about coarse structure?

Mutual k-NN at frame level is 0.1242, and the obvious reviewer question is whether that is low.
It is not low against the right comparison -- the published cross-model means in chest and
mammography are 0.091, and the same-recipe band of 0.245-0.603 describes a DIFFERENT RELATION,
models sharing a training recipe, which sixteen unrelated encoders are not. But the better answer
is to show what the number is measuring rather than to defend it.

Frame-level mutual k-NN asks whether two encoders pick the SAME INDIVIDUAL FRAMES as neighbours.
In a cohort with 1,670 patients and many near-duplicate frames per patient, that is a demanding
question: two encoders can agree completely about what a fetal abdomen looks like and still rank
near-identical frames from one patient differently. Coarser groupings ask whether they agree about
structure at a scale where that cannot happen.

**The floor moves with the granularity and that is the whole difficulty.** With G items and k
neighbours, chance overlap is k/(G-1) -- so at five scanners with k=1 the floor is 0.25, and a
naive reading would see "agreement rises from 0.12 to 0.4" where most of the rise is the floor.
Two things are done about it. k is scaled to hold the neighbourhood at a constant FRACTION of the
items, so the chance level stays near-constant where G permits; and the chance level is printed at
every level with the EXCESS over it reported beside the raw value. Where G is too small to hold the
fraction, that is stated and the level is read from RSA instead.

**RSA carries the levels where mutual k-NN cannot.** Spearman between two RDMs' upper triangles has
chance zero at every G, so it is the measure that compares across granularities without a moving
floor. It is reported at every level beside the neighbour statistic.

**THE RANDOM-GROUPING CONTROL DECIDES WHETHER ANY OF THIS MEANS ANYTHING.** Averaging within
groups reduces noise, and two cleaner estimates correlate more than two noisier ones -- so
agreement can rise with coarseness as pure arithmetic, with no shared structure involved. At every
level the group assignments are therefore SHUFFLED into random groups of identical sizes and the
whole curve recomputed. The reported result is the EXCESS of the real grouping over the shuffled
one. If the shuffled curve rises the same way, the finding is noise reduction and the curve is
withdrawn.

**Pair counts are printed and the coarse levels are indicative only.** Six planes give fifteen
pairs and five scanners give ten; a Spearman over ten values says almost nothing whatever its
chance level. The informative span is frame -> patient -> scanner x plane, where the last has 435
pairs.

**An interval at every level, bootstrapped over the 111 ENCODER PAIRS**, so the curve shows which
encoders we happen to have rather than reading as exact.

**Q1 only: the granularity EFFECT.** The breakdown by scanner categories against plane categories
is Q2 and is deliberately not computed here.
"""

from __future__ import annotations

import gc
import argparse
import itertools
import json
import time
from pathlib import Path

import zlib

import numpy as np
import frozen

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = frozen.axis("analysis_space", "components")
NEIGHBOUR_FRACTION = frozen.axis("neighbourhood", "granularity_lattice_fraction")
"""The lattice fraction for THIS script, from the frozen config rather than a literal. Its value
is 0.01, exactly what F5 ran. Whether the granularity lattice should instead use the canonical
cohort fraction of 0.00406 is a ruling and is deliberately not decided by a bug fix."""


def top_k(gram: np.ndarray, k: int) -> np.ndarray:
    values = gram.copy()
    np.fill_diagonal(values, -np.inf)
    # determinism: round to 12 dp then a STABLE argsort, ties broken by ascending frame index
    return np.argsort(-np.round(values, 12), axis=1, kind="stable")[:, :k]


def overlap(first: np.ndarray, second: np.ndarray, k: int) -> float:
    n = first.shape[0]
    rows = np.repeat(np.arange(n), k)
    a = np.zeros((n, n), dtype=bool)
    a[rows, first.ravel()] = True
    b = np.zeros((n, n), dtype=bool)
    b[rows, second.ravel()] = True
    return float(np.count_nonzero(a & b)) / (n * k)


def rdm(rows: np.ndarray) -> np.ndarray:
    centred = rows - rows.mean(1, keepdims=True)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    unit = centred / np.clip(norms, 1e-30, None)
    return 1.0 - (unit @ unit.T)[np.triu_indices(len(rows), 1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--frame-list", default=None)
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="L2-normalise before mutual_knn/cknna (decision A); RSA unchanged; none=v1")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="0 means ALL 12,058 analysis rows. The finest and "
                         "next-finest levels must come from ONE cohort: the 4,878 "
                         "holdout contains only 668 patients, so a frame level at "
                         "4,878 against a patient level at 1,670 would compare "
                         "two different samples.")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--pooling", choices=("native", "mean"), default=frozen.axis("pooling", "canonical"),
                    help="native (CANONICAL, each model's own pooling from E_*.npy) or mean "
                         "(the spatial mean over the dense grid, a labelled sensitivity). F5 was "
                         "previously computed on mean only, which is the sensitivity convention.")
    ap.add_argument("--cache", default="/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/"
                                       "data_paper_ISBI/fp_emb_notext",
                    help="native pooled cache directory, holding E_<encoder>.npy")
    ap.add_argument("--partition", choices=("named5", "all6"), default="named5",
                    help="named5 (PRIMARY): the five named planes, Other excluded. "
                         "all6: every label including the Other catch-all, reported as a "
                         "labelled SENSITIVITY. Primary is named5 because Other is 34.8%% of "
                         "the data and is not an anatomical category.")
    ap.add_argument("--levels", default=None,
                    help="comma-separated subset of the levels to compute, e.g. "
                         "'patient,scanner x plane,plane'. Default is every level. The selection "
                         "is written into the record and the stamp, so two runs of this producer "
                         "with different subsets can never be mistaken for one another.")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed. 0 reproduces every number written before the flag existed, "
                         "because the stream it replaces was default_rng(0).")
    ap.add_argument("--shuffles", type=int, default=200,
                    help="draws of the shuffled control per level. One draw of a control with this "
                         "much spread is not a control; the mean over draws is reported with its "
                         "2.5th and 97.5th percentiles.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ceiling-only", action="store_true",
                    help="Compute ONLY E6's between-model split-half ceiling at each level, and "
                         "skip the k-NN, the RSA, the shuffled control and the bootstrap. Cheap: "
                         "the ceiling reads views directly and never builds the aggregated "
                         "matrices or the full-cohort grams. The output is a ceiling report, NOT "
                         "a granularity curve, and says so in its own design field.")
    args = ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    import torch
    from scipy.stats import spearmanr

    from reference_metrics import AlignmentMetrics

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
    stored = np.load(Path(args.labels), allow_pickle=True)
    if args.frame_list:
        import frame_lists as _fl
        _s, _p2, _rows, _pt, _pl = _fl.read(args.frame_list)
        keep = np.asarray(_rows, dtype=int)
    else:
        keep = np.asarray(cohort.keep)
    patient = np.array([str(p) for p in np.asarray(stored["patient"])[keep]])
    plane = np.asarray(stored["plane"])[keep].astype(int)
    scanner = np.array([cohort.machine_names[m]
                        for m in np.asarray(stored["machine"])[keep].astype(int)])
    _n_keep = int(keep.sum()) if keep.dtype == bool else int(len(keep))
    rows = (np.arange(_n_keep) if not args.max_rows
            else np.arange(_n_keep)[:args.max_rows])
    patient, plane, scanner = patient[rows], plane[rows], scanner[rows]

    # ---- PARTITION. Other is a catch-all, not a category. Its code is derived, never literal. ----
    plane_names = [str(name) for name in stored["plane_names"]] if "plane_names" in stored else []
    other_codes = [index for index, name in enumerate(plane_names)
                   if name.strip().lower() == "other"]
    if args.partition == "named5":
        if len(other_codes) != 1:
            raise SystemExit("REFUSING: expected exactly one 'Other' label in plane_names, found "
                             "%s in %s. The code must be derived, so an ambiguous vocabulary is a "
                             "stop rather than a guess." % (other_codes, plane_names))
        named = plane != other_codes[0]
        dropped = int((~named).sum())
        rows = rows[named]
        patient, plane, scanner = patient[named], plane[named], scanner[named]
        print("PARTITION named5 (PRIMARY): dropped %d '%s' frames, %d remain in %d classes"
              % (dropped, plane_names[other_codes[0]], len(rows), len(set(plane.tolist()))),
              flush=True)
    else:
        print("PARTITION all6 (SENSITIVITY, includes the Other catch-all): %d frames in %d classes"
              % (len(rows), len(set(plane.tolist()))), flush=True)

    # n changed with the partition, so d/n and the fraction-scaled k change with it and are
    # recomputed here rather than inherited from the 12,058 run.
    _k = max(1, int(round(0.00406 * len(rows))))
    print("CONFIGURATION: cohort FETAL PLANES | partition %s | %d frames | %d patients | "
          "d/n at 150 = %.6f | pooling %s | k %d | chance %.5f"
          % (args.partition, len(rows), len(set(patient.tolist())), 150.0 / len(rows),
             args.pooling, _k, _k / float(len(rows) - 1)), flush=True)

    views = {}
    for name in PANEL:
        if args.pooling == "native":
            # Each model's OWN pooling, which is what every agreement measure in the paper uses.
            block = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep][rows]
            pooled = block.astype(np.float64)
            del block
        else:
            block = np.load(Path(args.dense) / ("%s_final.npy" % name), mmap_mode="r")
            chunk = np.asarray(block[rows], dtype=np.float32)
            del block
            pooled = pool_feature_grid(chunk, 1, 1).reshape(len(rows), -1).astype(np.float64)
            del chunk
        if not np.isfinite(pooled).all():
            raise SystemExit("REFUSING: %d non-finite values in %s under %s pooling; a NaN row is "
                             "the swap's marker for a non-analysis frame, so the selection is "
                             "wrong rather than the data"
                             % (int((~np.isfinite(pooled)).sum()), name, args.pooling))
        views[name] = builder.build(name, pooled).unwhitened
        del pooled
        gc.collect()
    print("POOLING: %s (%s)" % (args.pooling,
                                "canonical" if args.pooling == "native"
                                else "LABELLED SENSITIVITY, not the paper's convention"),
          flush=True)
    print("%d frames, %d encoders" % (len(rows), len(views)), flush=True)

    architecture = {n: str(getattr(registry.get(n), "architecture", n)) for n in PANEL}
    pairs = [(a, b) for a, b in itertools.combinations(PANEL, 2)
             if architecture.get(a) != architecture.get(b)]
    if len(pairs) != 111:
        pairs = [(a, b) for a, b in itertools.combinations(PANEL, 2)]
    print("%d pairs" % len(pairs), flush=True)

    cell = np.array(["%s|%d" % (s, p) for s, p in zip(scanner, plane)])
    levels = [("frame", np.arange(len(rows))),
              ("patient", patient),
              ("scanner x plane", cell),
              ("plane", plane.astype(str)),
              ("scanner", scanner)]

    if args.levels:
        wanted = [name.strip() for name in args.levels.split(",") if name.strip()]
        known = [name for name, _ in levels]
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise SystemExit("REFUSING: unknown level(s) %s; this producer knows %s"
                             % (unknown, known))
        levels = [(name, assignment) for name, assignment in levels if name in wanted]
        print("LEVELS restricted to %s by --levels" % ", ".join(n for n, _ in levels), flush=True)

    record = {"design": __doc__, "n_frames": int(len(rows)), "n_pairs": len(pairs),
              "neighbour_fraction": NEIGHBOUR_FRACTION,
              "normalise_method": ("mutual_knn and cknna on L2-normalised features (decision A); "
                                   "RSA unchanged" if args.normalise == "l2"
                                   else "inner product, unnormalised (v1)"),
              "outlier_removal_method": "we do NOT remove outliers (Huh et al. remove at q=0.95)",
              "levels_requested": ([name for name, _ in levels] if args.levels
                                   else "every level this producer knows"),
              "levels_selection_method": ("--levels was passed, so this record holds a SUBSET of "
                                          "E6's levels and must be read beside the record that "
                                          "holds the rest" if args.levels
                                          else "no selection: every level is in this record"),
              "levels": {}}

    rng = np.random.default_rng(args.seed)

    def ceiling_for(assignment, groups):
        """BETWEEN-MODEL CEILING at one granularity. Extracted verbatim from curve_for so that the
        full path and --ceiling-only share ONE implementation and cannot diverge.

        Each model's RDM on two patient-disjoint halves, correlated: that is what the model agrees
        with ITSELF at this granularity, and no between-model RSA can exceed it. Patient-disjoint
        rather than random, because the same patient on both sides inflates the reliability and so
        deflates the normalised RSA.

        A split-half reliability needs each group to have members on BOTH sides. Whether that holds
        is a property of the level, so it is MEASURED here rather than assumed: spanning_groups
        counts the groups containing more than one patient, and usable counts those with a finite
        mean on both halves. Both are reported, and they are the reason a level is not estimable.
        """
        subjects = np.unique(patient)
        side = {s: (index % 2) for index, s in enumerate(subjects)}
        half = np.array([side[s] for s in patient])

        spanning = 0
        for g in groups:
            if len(np.unique(patient[assignment == g])) > 1:
                spanning += 1

        reliability, usable_counts = {}, {}
        for name in PANEL:
            halves = []
            for which in (0, 1):
                take = half == which
                blocks = []
                for g in groups:
                    members = take & (assignment == g)
                    blocks.append(views[name][members].mean(axis=0) if members.any()
                                  else np.full(views[name].shape[1], np.nan))
                halves.append(np.stack(blocks))
            usable = np.isfinite(halves[0]).all(1) & np.isfinite(halves[1]).all(1)
            usable_counts[name] = int(usable.sum())
            if usable.sum() < 4:
                reliability[name] = float("nan")
                continue
            first, second = rdm(halves[0][usable]), rdm(halves[1][usable])
            reliability[name] = float(spearmanr(first, second)[0])

        ceiling = np.array([float(np.sqrt(max(reliability[a], 0.0) * max(reliability[b], 0.0)))
                            if np.isfinite(reliability[a]) and np.isfinite(reliability[b])
                            else np.nan for a, b in pairs])
        finite_ceiling = ceiling[np.isfinite(ceiling)]
        counts = sorted(usable_counts.values())
        estimable = bool(finite_ceiling.size)

        reason = None
        if not estimable:
            reason = ("NOT ESTIMABLE at this level. A split-half reliability needs each group to "
                      "have members in both patient-disjoint halves. Measured here: %d of %d "
                      "groups contain more than one patient, and the best model has a finite mean "
                      "on both halves for %d groups, below the 4 required, so every one of the %d "
                      "models returns nan and no pair has a ceiling. The ceiling is undefined at "
                      "this granularity rather than merely unmeasured."
                      % (spanning, len(groups), counts[-1] if counts else 0, len(PANEL)))

        return {"ceiling_per_pair": ceiling,
                "ceiling_estimable": estimable,
                "ceiling_not_estimable_method": reason,
                "ceiling_per_model": {name: value for name, value in reliability.items()},
                "ceiling_usable_groups_per_model": usable_counts,
                "ceiling_usable_groups_min": counts[0] if counts else 0,
                "ceiling_usable_groups_max": counts[-1] if counts else 0,
                "n_groups_spanning_more_than_one_patient": int(spanning),
                "n_groups_total": int(len(groups)),
                "n_pairs_with_ceiling": int(finite_ceiling.size),
                "ceiling_mean_over_pairs": (float(finite_ceiling.mean())
                                            if finite_ceiling.size else float("nan")),
                "ceiling_min": (float(finite_ceiling.min())
                                if finite_ceiling.size else float("nan")),
                "ceiling_max": (float(finite_ceiling.max())
                                if finite_ceiling.size else float("nan")),
                "ceiling_definition": "split-half reliability of each model's own RDM over "
                                      "patient-disjoint halves; a pair's ceiling is the geometric "
                                      "mean of its two reliabilities"}

    def curve_for(assignment, label, quiet=False):
        """Agreement at one granularity: mutual k-NN with its chance level, and RSA."""
        groups = np.unique(assignment)
        size = len(groups)
        if size < 4:
            return None
        aggregated = {n: np.stack([views[n][assignment == g].mean(axis=0) for g in groups])
                      for n in PANEL}
        # The neighbourhood is the frozen rule's, not this script's. The previous local
        # expression had no k_min, no n - 1 cap and no not-estimable category, which is how the
        # header could print the cohort k of 49 while the body ran at 121.
        hood = frozen.neighbourhood(size, "mutual_knn", fraction=NEIGHBOUR_FRACTION)
        if not hood["estimable"]:
            print("%-16s %6d  -- %s" % (label, size, hood["reason"]))
            return None
        k = hood["k"]
        chance = hood["chance"]
        neighbourhood_category = hood["category"]
        neighbours, distances = {}, {}
        for name in PANEL:
            knn_src = (aggregated[name] / (np.linalg.norm(aggregated[name], axis=1, keepdims=True) + 1e-12)
                       if args.normalise == "l2" else aggregated[name])
            centred = knn_src - knn_src.mean(0, keepdims=True)
            gram = centred @ centred.T
            neighbours[name] = top_k(gram, k)
            distances[name] = rdm(aggregated[name])
            del gram
        knn = np.array([overlap(neighbours[a], neighbours[b], k) for a, b in pairs])
        # Per-pair progress. Two frame-level jobs printed nothing for 39 minutes, so work could
        # not be told from a stall without attaching to the allocation.
        _began_pairs = time.time()
        rsa = np.empty(len(pairs))
        for _index, (_a, _b) in enumerate(pairs):
            rsa[_index] = float(spearmanr(distances[_a], distances[_b])[0])
            if not quiet and (_index < 2 or (_index + 1) % 10 == 0):
                _each = (time.time() - _began_pairs) / (_index + 1)
                print("    %-16s RSA %3d/%d pairs  %.2f s each  projected %.1f min"
                      % (label, _index + 1, len(pairs), _each,
                         _each * len(pairs) / 60.0), flush=True)
        # CKNNA at its OWN neighbourhood: k_min is 2 because it is undefined at k = 1, so its k
        # and its chance differ from mutual k-NN's at the same level and must be carried per value.
        hood_cknna = frozen.neighbourhood(size, "cknna", fraction=NEIGHBOUR_FRACTION)
        if hood_cknna["estimable"]:
            tensors = {n: torch.from_numpy(np.ascontiguousarray(
                aggregated[n] / (np.linalg.norm(aggregated[n], axis=1, keepdims=True) + 1e-12)
                if args.normalise == "l2" else aggregated[n]))
                       for n in PANEL}
            cknna = np.array([float(AlignmentMetrics.cknna(tensors[a], tensors[b],
                                                           topk=int(hood_cknna["k"])))
                              for a, b in pairs])
            del tensors
        else:
            cknna = np.full(len(pairs), np.nan)
        del aggregated, neighbours, distances
        gc.collect()
        ceil = ceiling_for(assignment, groups)
        normalised = np.array([r / c if np.isfinite(c) and c > 0 else np.nan
                               for r, c in zip(rsa, ceil["ceiling_per_pair"])])
        finite_normalised = normalised[np.isfinite(normalised)]
        out = {"n_items": int(size), "k": int(k), "chance": float(chance),
               "cknna_per_pair": cknna,
               "cknna": float(np.nanmean(cknna)) if np.isfinite(cknna).any() else float("nan"),
               "cknna_k": (int(hood_cknna["k"]) if hood_cknna["estimable"] else None),
               "cknna_chance": (float(hood_cknna["chance"]) if hood_cknna["estimable"] else None),
               "cknna_estimable": bool(hood_cknna["estimable"]),
               "cknna_not_estimable_reason": (None if hood_cknna["estimable"]
                                              else hood_cknna["reason"]),
               "cknna_neighbourhood_category": hood_cknna.get("category"),
               "n_pairs": int(len(pairs)),
               "n_groups": int(size),
               "n_unique_offdiagonal": int(size * (size - 1) // 2),
               "knn_per_pair": knn, "rsa_per_pair": rsa,
               "mutual_knn": float(np.mean(knn)), "rsa": float(np.nanmean(rsa)),
               # An explicit finite test rather than nanmean over a possibly all-nan array, which
               # is what raised "Mean of empty slice" and hid the fact that nothing was estimated.
               "rsa_normalised_by_ceiling": (float(finite_normalised.mean())
                                             if finite_normalised.size else float("nan")),
               "n_pairs_normalisable": int(finite_normalised.size)}
        out.update({key: value for key, value in ceil.items() if key != "ceiling_per_pair"})
        return out

    def level_stream(label):
        """A stream that depends on the level NAME, not on the walk order.

        Seeding one stream for the whole walk made every level's draw a function of which levels
        ran before it, so `--levels` silently changed the control at the levels it did keep.
        """
        return np.random.default_rng([args.seed, zlib.crc32(label.encode("utf-8"))])

    def shuffled_like(assignment, stream=None):
        """Random groups of IDENTICAL sizes. Same arithmetic, no shared structure."""
        groups, counts = np.unique(assignment, return_counts=True)
        order = (stream or rng).permutation(len(assignment))
        out = np.empty(len(assignment), dtype=object)
        at = 0
        for g, c in zip(groups, counts):
            out[order[at:at + c]] = "shuf_%s" % g
            at += c
        return out

    print("\n%-16s %6s %5s %8s %10s %9s %22s %9s %9s"
          % ("level", "items", "k", "pairs", "chance", "mutual kNN", "RSA [95% over pairs]",
             "RSA shuf", "EXCESS"))
    for label, assignment in levels:
        if args.ceiling_only:
            groups = np.unique(assignment)
            if len(groups) < 4:
                print("%-16s %6d  -- too few items" % (label, len(groups)))
                continue
            ceil = ceiling_for(assignment, groups)
            record["levels"][label] = {key: value for key, value in ceil.items()
                                       if key != "ceiling_per_pair"}
            if ceil["ceiling_estimable"]:
                print("%-16s %6d groups | ceiling mean %.4f [%.4f, %.4f] over %d pairs | "
                      "usable groups <= %d | spanning %d"
                      % (label, len(groups), ceil["ceiling_mean_over_pairs"],
                         ceil["ceiling_min"], ceil["ceiling_max"],
                         ceil["n_pairs_with_ceiling"], ceil["ceiling_usable_groups_max"],
                         ceil["n_groups_spanning_more_than_one_patient"]))
            else:
                print("%-16s %6d groups | NOT ESTIMABLE" % (label, len(groups)))
                print("      %s" % ceil["ceiling_not_estimable_method"])
            continue
        real = curve_for(assignment, label)
        if real is None:
            print("%-16s %6d  -- too few items" % (label, len(np.unique(assignment))))
            continue
        stream = level_stream(label)
        singleton_groups_early = int(real["n_items"]) == int(len(assignment))
        shuffles = []
        if not singleton_groups_early:
            for draw in range(args.shuffles):
                got = curve_for(shuffled_like(assignment, stream),
                                label + " (shuffled %d)" % (draw + 1), quiet=draw > 0)
                if got is not None:
                    shuffles.append(got)
                if draw == 0 or (draw + 1) % 25 == 0:
                    print("    %-16s shuffle %3d/%d  RSA mean so far %.4f"
                          % (label, draw + 1, args.shuffles,
                             float(np.mean([s["rsa"] for s in shuffles]))), flush=True)
        shuffled = shuffles[0] if shuffles else None

        def spread(key, estimable=True):
            """mean, percentiles and sd of one measure over the shuffled draws."""
            if not shuffles or not estimable:
                return None
            values = np.asarray([s[key] for s in shuffles], dtype=np.float64)
            values = values[np.isfinite(values)]
            if not len(values):
                return None
            return {"n_shuffles": int(len(values)), "mean": float(values.mean()),
                    "p2p5": float(np.percentile(values, 2.5)),
                    "p97p5": float(np.percentile(values, 97.5)),
                    "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                    "min": float(values.min()), "max": float(values.max()),
                    "first_draw": float(values[0])}

        rsa_spread = spread("rsa")
        knn_spread = spread("mutual_knn")
        cknna_spread = spread("cknna", estimable=bool(real["cknna_estimable"]))
        # A PAIR bootstrap of the mean: pair indices resampled with replacement, each draw
        # collapsed to its mean. It assumes the 120 pairs are exchangeable, which they are not --
        # each encoder appears in 15 of them -- so it UNDERSTATES the uncertainty of the mean.
        # Kept because earlier numbers were quoted with it; the encoder bootstrap is the interval
        # to report.
        pair_boot = np.array([np.nanmean(real["rsa_per_pair"][stream.integers(0, len(pairs),
                                                                             len(pairs))])
                              for _ in range(args.boot)])
        low, high = float(np.percentile(pair_boot, 2.5)), float(np.percentile(pair_boot, 97.5))
        # The INTERVAL for the mean, which Section 1 requires for a panel-level statement: the
        # sixteen encoder labels resampled, self-pairs dropped, retained count reported.
        rsa_interval = frozen.encoder_bootstrap(pairs, real["rsa_per_pair"], encoders=PANEL)
        knn_interval = frozen.encoder_bootstrap(pairs, real["knn_per_pair"], encoders=PANEL)
        cknna_interval = (frozen.encoder_bootstrap(pairs, real["cknna_per_pair"], encoders=PANEL)
                          if real["cknna_estimable"] else None)
        # Every group is a single frame at the frame level, so permuting the labels permutes
        # nothing: the control is not a weak control, it does not exist. Reporting the difference
        # as an excess of +0.0000 reads as a measured null effect, which is why it is refused here.
        singleton_groups = int(real["n_items"]) == int(len(assignment))
        if singleton_groups:
            excess = float("nan")
            shuffled_statement = "no shuffled control possible at frame level"
        else:
            excess = real["rsa"] - (rsa_spread["mean"] if rsa_spread else np.nan)
            shuffled_statement = ("mean over %d shuffled regroupings; the excess is taken against "
                                  "that mean, not against one draw" % args.shuffles)
        record["levels"][label] = {
            "n_items": real["n_items"], "k": real["k"], "chance": real["chance"],
            "n_pairs": real["n_pairs"],
            "mutual_knn": real["mutual_knn"],
            "mutual_knn_excess_over_chance": real["mutual_knn"] - real["chance"],
            "rsa": real["rsa"],
            "ci95_pair_bootstrap": [low, high],
            "ci95_pair_bootstrap_method": "2.5 and 97.5 percentiles of the mean over PAIR "
                                              "indices resampled with replacement. Pairs are not "
                                              "exchangeable: each encoder appears in 15 of the "
                                              "120, so this UNDERSTATES the uncertainty of the "
                                              "mean. Reported for continuity with earlier "
                                              "numbers; the encoder bootstrap is the interval to "
                                              "report",
            "rsa_ci95_encoder_bootstrap": rsa_interval["interval"],
            "rsa_encoder_bootstrap": rsa_interval,
            "mutual_knn_ci95_encoder_bootstrap": knn_interval["interval"],
            "mutual_knn_encoder_bootstrap": knn_interval,
            "rsa_shuffled": (None if singleton_groups or not rsa_spread
                             else rsa_spread["mean"]),
            "rsa_shuffled_spread": rsa_spread,
            "rsa_shuffled_first_draw": (None if singleton_groups or not rsa_spread
                                        else rsa_spread["first_draw"]),
            "shuffles_requested": int(args.shuffles),
            "shuffle_method": "the GROUP ASSIGNMENT is permuted into random groups of identical "
                              "sizes; features and group sizes are untouched, so only which items "
                              "share a group changes",
            "shuffle_stream_method": "one stream per level, seeded from the level name, so the "
                                     "control at a level does not depend on which other levels "
                                     "the run computed",
            "rsa_excess_over_shuffled": (None if singleton_groups else float(excess)),
            "shuffled_control_method": shuffled_statement,
            "knn_shuffled": (None if singleton_groups or not knn_spread
                             else knn_spread["mean"]),
            "knn_shuffled_spread": knn_spread,
            "cknna": real["cknna"],
            "cknna_k": real["cknna_k"],
            "cknna_chance": real["cknna_chance"],
            "cknna_estimable": real["cknna_estimable"],
            "cknna_not_estimable_reason": real["cknna_not_estimable_reason"],
            "cknna_neighbourhood_category": real["cknna_neighbourhood_category"],
            "cknna_excess_over_chance": (None if not real["cknna_estimable"]
                                         else real["cknna"] - real["cknna_chance"]),
            "cknna_shuffled": (None if singleton_groups or not cknna_spread
                               else cknna_spread["mean"]),
            "cknna_shuffled_spread": cknna_spread,
            "cknna_ci95_encoder_bootstrap": (cknna_interval["interval"] if cknna_interval
                                             else None),
            "cknna_encoder_bootstrap": cknna_interval,
            # Added 7 Nov, EXPLORATORY: the per-pair values behind each mean, in pair order, with
            # the order written beside them. Both were computed already and thrown away.
            "pair_order": ["%s|%s" % (a, b) for a, b in pairs],
            "rsa_per_pair": [float(v) for v in real["rsa_per_pair"]],
            "rsa_shuffled_per_pair": (None if singleton_groups or not shuffled else
                                      [float(v) for v in shuffled["rsa_per_pair"]]),
            "per_pair_arms_added": "7 Nov 2026, exploratory",
            "indicative_only": bool(real["n_pairs"] < 100 or real["n_items"] < 10),
            # E6. Reported at EVERY level: the value, or not-estimable with its measured reason.
            "ceiling_estimable": real["ceiling_estimable"],
            "ceiling_not_estimable_method": real["ceiling_not_estimable_method"],
            "ceiling_mean_over_pairs": real["ceiling_mean_over_pairs"],
            "ceiling_min": real["ceiling_min"],
            "ceiling_max": real["ceiling_max"],
            "ceiling_per_model": real["ceiling_per_model"],
            "ceiling_usable_groups_per_model": real["ceiling_usable_groups_per_model"],
            "ceiling_usable_groups_max": real["ceiling_usable_groups_max"],
            "n_groups_spanning_more_than_one_patient":
                real["n_groups_spanning_more_than_one_patient"],
            "n_pairs_with_ceiling": real["n_pairs_with_ceiling"],
            "rsa_normalised_by_ceiling": real["rsa_normalised_by_ceiling"],
            "n_pairs_normalisable": real["n_pairs_normalisable"],
            "ceiling_definition": real["ceiling_definition"],
            "neighbourhood_category": real.get("neighbourhood_category")}
        print("%-16s %6d %5d %8d %10.4f %9.4f  %.4f [%.4f, %.4f] %9.4f %+9.4f%s"
              % (label, real["n_items"], real["k"], real["n_pairs"], real["chance"],
                 real["mutual_knn"], real["rsa"], low, high,
                 shuffled["rsa"] if shuffled else float("nan"), excess,
                 "  INDICATIVE" if record["levels"][label]["indicative_only"] else ""),
              flush=True)
        gc.collect()

    # ---- the control decides it ----
    informative = [l for l in ("frame", "patient", "scanner x plane")
                   if l in record["levels"]]
    real_rise = shuf_rise = None
    if len(informative) >= 2 and not args.ceiling_only:
        first, last = informative[0], informative[-1]
        real_rise = record["levels"][last]["rsa"] - record["levels"][first]["rsa"]
        shuf_rise = ((record["levels"][last]["rsa_shuffled"] or 0)
                     - (record["levels"][first]["rsa_shuffled"] or 0))
        record["granularity_effect"] = {
            "span": "%s -> %s" % (first, last),
            "real_rise": float(real_rise), "shuffled_rise": float(shuf_rise),
            "excess_rise": float(real_rise - shuf_rise),
            "real_exceeds_shuffled": bool(real_rise > shuf_rise)}
        print("\n  RSA rise across %s -> %s: real %+.4f, shuffled %+.4f, excess %+.4f"
              % (first, last, real_rise, shuf_rise, real_rise - shuf_rise))

    if args.ceiling_only:
        record["report"] = (
            "E6 BETWEEN-MODEL CEILING ONLY. This output is NOT a granularity curve: no k-NN, no "
            "RSA, no shuffled control and no bootstrap were computed, so granularity_effect and "
            "verdict are absent by design rather than missing. Levels carry the ceiling, or "
            "ceiling_estimable false with the measured reason.")
    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    _rows = int(len(rows))
    _hood = frozen.neighbourhood(_rows, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", _rows, width=VIEW_WIDTH,
                 k=int(_hood["k"]), chance=float(_hood["chance"]),
                 width_criterion="analysis_space_components",
                 encoder_order=list(PANEL),
                 extra={"partition": args.partition, "pooling": args.pooling,
                        "levels_written": sorted(record["levels"]),
                        "levels_requested": record["levels_requested"],
                        "measures": ["rsa", "mutual_knn", "cknna"]})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", cache=args.cache, n_rows=_rows,
                                         extra={"partition": args.partition,
                                                "pooling": args.pooling})
    frozen.write_json(args.out, record)
    print("\nwrote %s" % args.out)
    print("GRANULARITY_DONE")


if __name__ == "__main__":
    main()
