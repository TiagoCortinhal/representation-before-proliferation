#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Round 47, item 1: does the scanner still dominate WITHIN one anatomical plane?

Run::

    PYTHONPATH=src:scripts python scripts/run_brain_subplane.py \\
        --out results/brain_subplane.json

CPU only, no GPU, no new embeddings: every number comes from the cached vectors.

**Why the question matters.** Every result in the paper compares the scanner against the plane,
and a sceptic can answer that the six planes are grossly different images while the three scanners
differ subtly, so of course the coarse label is easier. Restricting to the fetal brain removes that
asymmetry: the three sub-planes are the same anatomy at three section levels, a distinction a
clinician makes and a nuisance factor should not. If the scanner still beats the sub-plane here,
the result is not an artefact of label granularity.

The five parts are round 47's, in its order:

1. image and patient counts per scanner and sub-plane, with every scanner-by-sub-plane cell under
   ``--min-cell`` images dropped and named, as for the RSA;
2. chance-corrected sub-plane and scanner accuracy on the same brain images, per model, with the
   count of models where scanner > sub-plane;
3. the unseen-scanner decrease of the sub-plane probe against a patient split of equal size, per
   model, with the count where the decrease exceeds the split;
4. scanner against sub-plane purity among brain images only, neighbours drawn from brain images of
   other patients, with the count where scanner > sub-plane;
5. sub-plane retention under the linear maps, over the 240 directed pairs.

Part 5 is the expensive one: 240 ridge fits over roughly three thousand rows. It is on by default
because that is minutes rather than hours, and ``--skip-maps`` turns it off.

**Where the labels come from, and why it is not the obvious place.** The three columns, their two
exclusions and the cell counts live in ``acquisition_audit.cohorts.BrainSubplanes``; this script
reads them and measures. That class uses ``load_fp_labels`` in preference to the cohort loader,
because it is the route that *verifies* alignment: when a cache carries no label file of its own it
borrows one and checks the row count, the patient column and the machine column against the cache's
own frames, raising ``LabelMismatch`` rather than returning a plausible mismatch. This matters here
more than usual, since ``afr_emb`` in the sibling cohort is a known permutation of its cohort
order; assuming row-for-row agreement is not safe in general. The sub-plane column is taken from
the same verified arrays when it is present, and only falls back to ``FetalPlanes.cache_order()``
when it is not, which is recorded in the output.

``subplane_map`` keeps Trans-thalamic, Trans-cerebellum and Trans-ventricular and sends everything
else, i.e. both "Other" and "Not A Brain", to ``other``. Excluding ``other`` is therefore exactly
round 47's exclusion rather than an interpretation of it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.legacy import environment, paths
from representation_analysis.legacy.cohorts import SUBPLANES, BrainSubplanes
from representation_analysis.legacy.encoders import registry
from representation_analysis.legacy.experiments import stitching
from representation_analysis.legacy.fp_labels import add_labels_argument
from representation_analysis.legacy.probing import GroupedProbe, balanced_accuracy

NEIGHBOUR_WIDTH = 150
"""The paper's neighbourhood space, as in run_robustness_row.py."""


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=paths.cohort_root("FETAL_PLANES"))
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument(
        "--min-cell",
        type=int,
        default=40,
        help="drop any scanner-by-sub-plane cell with fewer images, as for the RSA",
    )
    parser.add_argument("--k", type=int, default=10, help="neighbours, as in the paper")
    parser.add_argument("--skip-maps", action="store_true", help="skip part 5, the 240 ridge fits")
    parser.add_argument("--out", type=Path, required=True)
    environment.add_thread_argument(parser)
    add_labels_argument(parser)
    return parser.parse_args()


def corrected(accuracy: float, classes: int) -> float:
    """The paper's chance correction, (a - 1/k) / (1 - 1/k)."""
    chance = 1.0 / classes
    return (accuracy - chance) / (1.0 - chance)


def decodability(
    features: dict, subplane: np.ndarray, machine: np.ndarray, patient: np.ndarray
) -> dict:
    """Part 2. Sub-plane against scanner on the same brain images, chance-corrected."""
    probe = GroupedProbe()
    rows, n_sub, n_mach = {}, len(set(subplane.tolist())), len(set(machine.tolist()))
    for name, values in features.items():
        sub = balanced_accuracy(subplane, probe.out_of_fold(values, subplane, patient))
        mach = balanced_accuracy(machine, probe.out_of_fold(values, machine, patient))
        rows[name] = {
            "subplane": sub,
            "scanner": mach,
            "subplane_corrected": corrected(sub, n_sub),
            "scanner_corrected": corrected(mach, n_mach),
        }
    beats = [n for n, r in rows.items() if r["scanner_corrected"] > r["subplane_corrected"]]
    return {
        "n_subplane_classes": n_sub,
        "n_scanner_classes": n_mach,
        "mean_subplane_corrected": float(np.mean([r["subplane_corrected"] for r in rows.values()])),
        "mean_scanner_corrected": float(np.mean([r["scanner_corrected"] for r in rows.values()])),
        "models_scanner_above_subplane": "%d/%d" % (len(beats), len(rows)),
        "exceptions": sorted(set(rows) - set(beats)),
        "per_model": rows,
    }


def unseen_scanner(
    features: dict, subplane: np.ndarray, machine: np.ndarray, patient: np.ndarray, seed: int = 0
) -> dict:
    """Part 3. Train the sub-plane probe on two scanners, test on the third.

    The patient split is the reference the decrease must beat: an unseen scanner is also unseen
    patients, because almost no patient in FETAL PLANES was imaged on more than one scanner, so a
    decrease on its own says nothing until the same-sized split of the same patients is subtracted.
    """
    scanners = sorted(set(machine.tolist()))
    probe = GroupedProbe()
    rng = np.random.default_rng(seed)
    rows = {}
    for name, values in features.items():
        held, splits = [], []
        for scanner in scanners:
            train, test = machine != scanner, machine == scanner
            if np.unique(subplane[train]).size < 2 or not test.any():
                continue
            fitted = probe.fit(values[train], subplane[train])
            held.append(balanced_accuracy(subplane[test], fitted.predict(values[test])))

            # A random split of the same patients into parts of the same sizes.
            people = np.unique(patient)
            shuffled = rng.permutation(people)
            want = np.unique(patient[test]).size
            in_test = np.isin(patient, shuffled[:want])
            if np.unique(subplane[~in_test]).size < 2 or not in_test.any():
                continue
            fitted = probe.fit(values[~in_test], subplane[~in_test])
            splits.append(balanced_accuracy(subplane[in_test], fitted.predict(values[in_test])))
        pooled = balanced_accuracy(subplane, probe.out_of_fold(values, subplane, patient))
        rows[name] = {
            "pooled": pooled,
            "unseen_scanner": float(np.mean(held)) if held else float("nan"),
            "patient_split": float(np.mean(splits)) if splits else float("nan"),
        }
        rows[name]["decrease_unseen"] = pooled - rows[name]["unseen_scanner"]
        rows[name]["decrease_patient_split"] = pooled - rows[name]["patient_split"]
        rows[name]["beyond_the_split"] = (
            rows[name]["decrease_unseen"] - rows[name]["decrease_patient_split"]
        )
    worse = [n for n, r in rows.items() if r["beyond_the_split"] > 0]
    return {
        "scanners": scanners,
        "seed": seed,
        "mean_decrease_unseen": float(np.nanmean([r["decrease_unseen"] for r in rows.values()])),
        "mean_decrease_patient_split": float(
            np.nanmean([r["decrease_patient_split"] for r in rows.values()])
        ),
        "models_decrease_exceeds_the_split": "%d/%d" % (len(worse), len(rows)),
        "exceptions": sorted(set(rows) - set(worse)),
        "per_model": rows,
    }


def purity_of(values: np.ndarray, labels: np.ndarray, patient: np.ndarray, k: int) -> float:
    """Chance-corrected purity in the paper's neighbourhood space, neighbours from other patients.

    Chance is the probability that two images drawn at random match in the label, i.e. the sum of
    squared class shares, NOT 1/k. Under the FETAL PLANES scanner imbalance those differ a lot, and
    using 1/k here would make the purities disagree with the paper's.
    """
    found = stitching.neighbours_outside_group(
        stitching.whitened(values, NEIGHBOUR_WIDTH), patient, k
    )
    shares = np.array([float((labels == value).mean()) for value in np.unique(labels)])
    return stitching.purity(found, labels, float((shares**2).sum()))["corrected"]


def purity(
    features: dict, subplane: np.ndarray, machine: np.ndarray, patient: np.ndarray, k: int
) -> dict:
    """Part 4. Scanner against sub-plane purity, among brain images only."""
    rows = {
        name: {
            "scanner": purity_of(values, machine, patient, k),
            "subplane": purity_of(values, subplane, patient, k),
        }
        for name, values in features.items()
    }
    beats = [n for n, r in rows.items() if r["scanner"] > r["subplane"]]
    return {
        "k": k,
        "space": "%d whitened components" % NEIGHBOUR_WIDTH,
        "neighbours": "drawn from brain images of other patients only",
        "mean_scanner": float(np.mean([r["scanner"] for r in rows.values()])),
        "mean_subplane": float(np.mean([r["subplane"] for r in rows.values()])),
        "models_scanner_above_subplane": "%d/%d" % (len(beats), len(rows)),
        "exceptions": sorted(set(rows) - set(beats)),
        "per_model": rows,
    }


def retention(features: dict, subplane: np.ndarray, patient: np.ndarray) -> dict:
    """Part 5. The target's sub-plane probe applied to embeddings mapped from the source."""
    folds = stitching.patient_folds(subplane, patient)
    whitened = {name: stitching.whitened(values) for name, values in features.items()}
    pairs = {}
    for source in sorted(whitened):
        for target in sorted(whitened):
            if source == target:
                continue
            got, own = [], []
            for fold in folds:
                mapping = stitching.RidgeMap.fit(
                    whitened[source][fold.train], whitened[target][fold.train]
                )
                probe = GroupedProbe().fit(whitened[target][fold.train], subplane[fold.train])
                mapped = mapping.apply(whitened[source][fold.test])
                got.append(balanced_accuracy(subplane[fold.test], probe.predict(mapped)))
                own.append(
                    balanced_accuracy(
                        subplane[fold.test], probe.predict(whitened[target][fold.test])
                    )
                )
            mean_got, mean_own = float(np.mean(got)), float(np.mean(own))
            pairs["%s->%s" % (source, target)] = {
                "stitched": mean_got,
                "target_own": mean_own,
                "retention": mean_got / mean_own if mean_own > 0 else float("nan"),
            }
    values = np.array([p["retention"] for p in pairs.values()])
    return {
        "n_directed_pairs": len(pairs),
        "mean_retention": float(np.nanmean(values)),
        "per_pair": pairs,
    }


def main() -> None:
    args = parse()
    environment.require_single_thread(args.allow_threads)
    view = BrainSubplanes.from_labels(
        args.cache, args.labels, args.cache.parent / paths.RAW_FETAL_PLANES_CACHE, args.root
    )
    brain = view.brain_rows

    cells = view.cells(brain, args.min_cell)
    part_one = cells.to_json()
    print(
        "part 1: %d brain images, %d cells, dropped %s"
        % (brain.sum(), len(cells.per_cell), cells.cells_dropped or "nothing"),
        flush=True,
    )

    full = brain & view.keep_full_cells(cells.cells_dropped)
    subplane, machine, patient = view.restricted(full)
    print(
        "        %d images kept after the %d-image floor" % (full.sum(), args.min_cell), flush=True
    )

    features = {}
    for name in args.encoders:
        path = args.cache / ("E_%s.npy" % name)
        if path.exists():
            features[name] = np.load(path)[full]
    if not features:
        raise SystemExit("no cached embeddings found in %s" % args.cache)
    print("        %d encoders" % len(features), flush=True)

    report = {
        "design": __doc__,
        "cache": args.cache.name,
        "cohort": args.root.name,
        "provenance": {**dict(view.provenance), "environment": environment.describe()},
        "n_brain_images": int(brain.sum()),
        "n_kept": int(full.sum()),
        "subplanes": list(SUBPLANES),
        "item1_counts": part_one,
    }

    report["item2_decodability"] = decodability(features, subplane, machine, patient)
    print(
        "part 2: scanner %.4f against sub-plane %.4f, scanner wins in %s"
        % (
            report["item2_decodability"]["mean_scanner_corrected"],
            report["item2_decodability"]["mean_subplane_corrected"],
            report["item2_decodability"]["models_scanner_above_subplane"],
        ),
        flush=True,
    )

    report["item3_unseen_scanner"] = unseen_scanner(features, subplane, machine, patient)
    print(
        "part 3: unseen-scanner decrease %.4f against a patient split %.4f, exceeds it in %s"
        % (
            report["item3_unseen_scanner"]["mean_decrease_unseen"],
            report["item3_unseen_scanner"]["mean_decrease_patient_split"],
            report["item3_unseen_scanner"]["models_decrease_exceeds_the_split"],
        ),
        flush=True,
    )

    report["item4_purity"] = purity(features, subplane, machine, patient, args.k)
    print(
        "part 4: scanner purity %.4f against sub-plane %.4f, scanner wins in %s"
        % (
            report["item4_purity"]["mean_scanner"],
            report["item4_purity"]["mean_subplane"],
            report["item4_purity"]["models_scanner_above_subplane"],
        ),
        flush=True,
    )

    if args.skip_maps:
        report["item5_retention"] = {"skipped": "--skip-maps"}
        print("part 5: skipped", flush=True)
    else:
        report["item5_retention"] = retention(features, subplane, patient)
        print(
            "part 5: sub-plane retention %.4f over %d directed pairs"
            % (
                report["item5_retention"]["mean_retention"],
                report["item5_retention"]["n_directed_pairs"],
            ),
            flush=True,
        )

    args.out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
