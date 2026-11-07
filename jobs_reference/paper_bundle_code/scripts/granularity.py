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
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150
NEIGHBOUR_FRACTION = 0.01
PUBLISHED_CROSS_MODEL = 0.091
PUBLISHED_SAME_RECIPE = (0.245, 0.603)


def top_k(gram: np.ndarray, k: int) -> np.ndarray:
    values = gram.copy()
    np.fill_diagonal(values, -np.inf)
    return np.argpartition(-values, kth=min(k, len(values) - 2), axis=1)[:, :k]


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
    ap.add_argument("--labels", required=True)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="0 means ALL 12,058 analysis rows. The finest and "
                         "next-finest levels must come from ONE cohort: the 4,878 "
                         "holdout contains only 668 patients, so a frame level at "
                         "4,878 against a patient level at 1,670 would compare "
                         "two different samples.")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--partition", choices=("named5", "all6"), default="named5",
                    help="named5 (PRIMARY): the five named planes, Other excluded. "
                         "all6: every label including the Other catch-all, reported as a "
                         "labelled SENSITIVITY. Primary is named5 because Other is 34.8%% of "
                         "the data and is not an anatomical category.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from scipy.stats import spearmanr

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
    rows = (np.arange(int(keep.sum())) if not args.max_rows
            else np.arange(int(keep.sum()))[:args.max_rows])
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
          "d/n at 150 = %.6f | pooling native | k %d | chance %.5f"
          % (args.partition, len(rows), len(set(patient.tolist())), 150.0 / len(rows), _k,
             _k / float(len(rows) - 1)), flush=True)

    views = {}
    for name in PANEL:
        block = np.load(Path(args.dense) / ("%s_final.npy" % name), mmap_mode="r")
        chunk = np.asarray(block[rows], dtype=np.float32)
        del block
        pooled = pool_feature_grid(chunk, 1, 1).reshape(len(rows), -1).astype(np.float64)
        del chunk
        views[name] = builder.build(name, pooled).unwhitened
        del pooled
        gc.collect()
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

    record = {"design": __doc__, "n_frames": int(len(rows)), "n_pairs": len(pairs),
              "neighbour_fraction": NEIGHBOUR_FRACTION,
              "framing": {
                  "our_frame_level_mutual_knn": 0.1242,
                  "published_cross_model_mean": PUBLISHED_CROSS_MODEL,
                  "published_same_recipe_band": list(PUBLISHED_SAME_RECIPE),
                  "reading": "0.1242 sits ABOVE the published chest and mammography cross-model "
                             "means of 0.091 and below the same-recipe band, which describes a "
                             "different relation. It is where sixteen unrelated models should "
                             "sit, not a shortfall."},
              "levels": {}}

    rng = np.random.default_rng(0)

    def curve_for(assignment, label):
        """Agreement at one granularity: mutual k-NN with its chance level, and RSA."""
        groups = np.unique(assignment)
        size = len(groups)
        if size < 4:
            return None
        aggregated = {n: np.stack([views[n][assignment == g].mean(axis=0) for g in groups])
                      for n in PANEL}
        k = max(1, int(round(NEIGHBOUR_FRACTION * size)))
        chance = k / float(size - 1)
        neighbours, distances = {}, {}
        for name in PANEL:
            centred = aggregated[name] - aggregated[name].mean(0, keepdims=True)
            gram = centred @ centred.T
            neighbours[name] = top_k(gram, k)
            distances[name] = rdm(aggregated[name])
            del gram
        knn = np.array([overlap(neighbours[a], neighbours[b], k) for a, b in pairs])
        rsa = np.array([float(spearmanr(distances[a], distances[b])[0]) for a, b in pairs])
        del aggregated, neighbours, distances
        gc.collect()
        return {"n_items": int(size), "k": int(k), "chance": float(chance),
                "n_pairs": int(len(pairs)),
                "knn_per_pair": knn, "rsa_per_pair": rsa,
                "mutual_knn": float(np.mean(knn)), "rsa": float(np.nanmean(rsa))}

    def shuffled_like(assignment):
        """Random groups of IDENTICAL sizes. Same arithmetic, no shared structure."""
        groups, counts = np.unique(assignment, return_counts=True)
        order = rng.permutation(len(assignment))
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
        real = curve_for(assignment, label)
        if real is None:
            print("%-16s %6d  -- too few items" % (label, len(np.unique(assignment))))
            continue
        shuffled = curve_for(shuffled_like(assignment), label + " (shuffled)")
        boot = np.array([np.nanmean(real["rsa_per_pair"][rng.integers(0, len(pairs), len(pairs))])
                         for _ in range(args.boot)])
        low, high = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        excess = real["rsa"] - (shuffled["rsa"] if shuffled else np.nan)
        record["levels"][label] = {
            "n_items": real["n_items"], "k": real["k"], "chance": real["chance"],
            "n_pairs": real["n_pairs"],
            "mutual_knn": real["mutual_knn"],
            "mutual_knn_excess_over_chance": real["mutual_knn"] - real["chance"],
            "rsa": real["rsa"], "rsa_ci95_over_encoder_pairs": [low, high],
            "rsa_shuffled": shuffled["rsa"] if shuffled else None,
            "rsa_excess_over_shuffled": float(excess),
            "knn_shuffled": shuffled["mutual_knn"] if shuffled else None,
            "indicative_only": bool(real["n_pairs"] < 100 or real["n_items"] < 10)}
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
    if len(informative) >= 2:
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
        record["verdict"] = (
            "the real grouping rises %+.4f against the shuffled control's %+.4f, an excess of "
            "%+.4f. %s"
            % (real_rise, shuf_rise, real_rise - shuf_rise,
               "Coarse agreement is higher than noise reduction alone explains, so the "
               "frame-level number is a statement about GRANULARITY rather than about "
               "convergence."
               if real_rise - shuf_rise > 0.05 else
               "The shuffled control rises comparably, so the effect is NOISE REDUCTION and the "
               "curve is WITHDRAWN. The answer to the 0.1242 question is the published-comparison "
               "framing alone, which is already sufficient.")
            )
        print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("GRANULARITY_DONE")


if __name__ == "__main__":
    main()
