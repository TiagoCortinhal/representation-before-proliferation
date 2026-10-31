#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Plane accuracy under an unseen scanner and a patient split, and neighbourhood purity.

Run::

    PYTHONPATH=src:scripts python scripts/run_robustness_row.py \\
        --out results/robustness_row.json

Per model, on the text-filled cache with the catch-all scanner dropped (n = 12,058):

- pooled plane accuracy over patient-grouped folds, and leave-one-scanner-out accuracy;
- the same probe on random held-out patients, matched to each scanner's patient count, which
  measures the part of the decrease due to training on fewer patients;
- chance-corrected scanner and plane purity of the ten nearest neighbours from other patients,
  in 150 whitened components.

Logistic probe at C = 0.1 on the full embedding, balanced accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.experiments.agreement import stitching
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource

NEIGHBOURS = 10
NEIGHBOUR_WIDTH = 150
"""Width of the whitened space used for neighbourhoods."""


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--k", type=int, default=NEIGHBOURS)
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def purity(rows: np.ndarray, values: np.ndarray, patient: np.ndarray, k: int) -> float:
    """Chance-corrected neighbourhood purity on 150 whitened components."""
    found = stitching.neighbours_outside_group(
        stitching.whitened(rows, NEIGHBOUR_WIDTH), patient, k
    )
    chance = stitching.chance_factor_rates({"f": values}, patient)["f"]
    return stitching.purity(found, values, chance)["corrected"]


def leave_one_machine_out(
    rows: np.ndarray, plane: np.ndarray, machine: np.ndarray, probe: ProbeSuite
) -> tuple[float, dict]:
    """Return pooled leave-one-scanner-out balanced accuracy and the per-scanner values."""
    prediction = np.empty_like(plane)
    per_machine = {}
    for held in np.unique(machine):
        train = machine != held
        fitted = probe.fit(rows[train], plane[train])
        prediction[~train] = fitted.predict(rows[~train])
        per_machine[str(held)] = float(ProbeSuite.balanced_accuracy(plane[~train], prediction[~train]))
    return ProbeSuite.balanced_accuracy(plane, prediction), per_machine


def random_split_like_a_machine(
    rows: np.ndarray,
    plane: np.ndarray,
    machine: np.ndarray,
    patient: np.ndarray,
    probe: ProbeSuite,
    draws: int = 10,
    seed: int = 0,
) -> dict:
    """Accuracy on random held-out patients, matched to each scanner's patient count."""
    rng = np.random.default_rng(seed)
    out = {}
    for held in np.unique(machine):
        size = int(len(np.unique(patient[machine == held])))
        scores = []
        for _ in range(draws):
            chosen = set(rng.choice(np.unique(patient), size, replace=False).tolist())
            mask = np.array([p in chosen for p in patient])
            if mask.all() or not mask.any():
                continue
            fitted = probe.fit(rows[~mask], plane[~mask])
            scores.append(float(ProbeSuite.balanced_accuracy(plane[mask], fitted.predict(rows[mask]))))
        out[str(held)] = {
            "mean": float(np.mean(scores)),
            "sd": float(np.std(scores)),
            "patients_held": size,
            "draws": len(scores),
        }
    out["mean_over_machines"] = float(
        np.mean([v["mean"] for k, v in out.items() if isinstance(v, dict)])
    )
    return out


def cell(
    rows: np.ndarray,
    plane: np.ndarray,
    machine: np.ndarray,
    patient: np.ndarray,
    probe: ProbeSuite,
    k: int,
) -> dict:
    pooled = ProbeSuite.balanced_accuracy(plane, probe.out_of_fold(rows, plane, patient))
    unseen, per_machine = leave_one_machine_out(rows, plane, machine, probe)
    control = random_split_like_a_machine(rows, plane, machine, patient, probe)
    return {
        "plane_pooled": pooled,
        "plane_unseen_scanner": unseen,
        "plane_unseen_by_machine": per_machine,
        "unseen_scanner_decrease": pooled - unseen,
        "random_patient_split_same_size": control,
        "random_split_mean": control["mean_over_machines"],
        "decrease_from_a_random_split": pooled - control["mean_over_machines"],
        "decrease_beyond_a_random_split": control["mean_over_machines"] - unseen,
        "scanner_purity": purity(rows, machine, patient, k),
        "plane_purity": purity(rows, plane, patient, k),
    }


def main() -> None:
    args = parse()
    labels, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(labels, include_catch_all=False)
    names = [str(v) for v in labels["mach_names"]]
    plane = labels["plane"][keep].astype(int)
    machine = np.asarray([names[c] for c in labels["machine"][keep]])
    patient = np.asarray(labels["patient"])[keep].astype(str)
    probe = ProbeSuite()

    per_model = {}
    for name in args.encoders:
        path = args.cache / ("E_%s.npy" % name)
        if not path.exists():
            continue
        rows = np.load(path).astype(np.float32)[keep]
        per_model[name] = cell(rows, plane, machine, patient, probe, args.k)
        print("  %-14s done" % name, flush=True)
    if not per_model:
        raise SystemExit("no cached embeddings found in %s" % args.cache)

    first = next(iter(per_model.values()))
    summary = {
        f: float(np.mean([b[f] for b in per_model.values()]))
        for f, v in first.items()
        if isinstance(v, (int, float))
    }
    decrease = np.array([b["unseen_scanner_decrease"] for b in per_model.values()])
    summary["models_with_a_decrease"] = int((decrease > 0).sum())
    wins = [m for m, b in per_model.items() if b["scanner_purity"] > b["plane_purity"]]
    summary["scanner_purity_exceeds_plane"] = len(wins)
    summary["exceptions"] = sorted(set(per_model) - set(wins))
    summary["n_models"] = len(per_model)

    report = {
        "design": __doc__,
        "labels": provenance,
        "probe": probe.label,
        "n_frames": int(keep.sum()),
        "k": args.k,
        "per_model": per_model,
        "summary": summary,
    }
    args.out.write_text(json.dumps(report, indent=1))
    print(
        "\npooled %.4f | unseen %.4f | patient split %.4f | scanner purity %.4f | plane purity "
        "%.4f | scanner above plane in %d of %d"
        % (
            summary["plane_pooled"],
            summary["plane_unseen_scanner"],
            summary["decrease_from_a_random_split"],
            summary["scanner_purity"],
            summary["plane_purity"],
            summary["scanner_purity_exceeds_plane"],
            summary["n_models"],
        )
    )
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
