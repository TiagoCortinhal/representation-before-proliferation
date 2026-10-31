#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Cross-operator plane accuracy on one machine, against a random patient split.

Run::

    PYTHONPATH=src:scripts python scripts/run_operator_shift.py \\
        --out results/operator_shift.json

Two operators acquire only on the Voluson E6. The plane probe is trained on one and tested on the
other, changing the operator with the scanner fixed. A size-matched random patient split on the
same machine is the control, and the operator-specific cost is the difference between the two.
Every probe is C = 0.1 on the full embedding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.encoders import registry
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.config import Config
from representation_analysis.measures import ProbeSuite
from representation_analysis.inputs import FrameSource

MACHINE = "Voluson E6"
SEED = 0
DRAWS = 20


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--machine", default=MACHINE)
    parser.add_argument("--penalty", type=float, default=0.1)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def transfer(rows, plane, train, test, probe) -> float:
    fitted = probe.fit(rows[train], plane[train])
    return ProbeSuite.balanced_accuracy(plane[test], fitted.predict(rows[test]))


def random_split_control(rows, plane, patient, size, probe, draws, seed=SEED) -> dict:
    """Plane accuracy over random patient splits with ``size`` held-out patients."""
    rng = np.random.default_rng(seed)
    unique = np.unique(patient)
    scores = []
    for _ in range(draws):
        chosen = set(rng.choice(unique, size, replace=False).tolist())
        held = np.array([p in chosen for p in patient])
        if held.all() or not held.any():
            continue
        scores.append(transfer(rows, plane, ~held, held, probe))
    return {
        "mean": float(np.mean(scores)),
        "sd": float(np.std(scores)),
        "spread": [float(np.min(scores)), float(np.max(scores))],
        "draws": len(scores),
    }


def main() -> None:
    args = parse()
    labels, provenance = load_fp_labels(args.cache, args.labels)
    keep = FrameSource.restricted(labels, include_catch_all=False)
    machine_names = [str(v) for v in labels["mach_names"]]
    op_names = [str(v) for v in labels["op_names"]]
    machine = np.asarray([machine_names[c] for c in labels["machine"][keep]])
    operator = np.asarray([op_names[c] for c in labels["operator"][keep]])
    plane = labels["plane"][keep].astype(int)
    patient = np.asarray(labels["patient"])[keep].astype(str)

    here = machine == args.machine
    present = sorted({o for o in operator[here] if not o.lower().startswith("other")})
    if len(present) != 2:
        raise SystemExit(
            "%s has %d named operators (%s), expected two"
            % (args.machine, len(present), ", ".join(present))
        )
    first, second = present
    probe = ProbeSuite(Config().with_probes(logistic_c=args.penalty))

    report = {
        "design": __doc__,
        "machine": args.machine,
        "operators": present,
        "probe": probe.label,
        "labels": provenance,
        "n": {o: int(((operator == o) & here).sum()) for o in present},
        "per_encoder": {},
    }
    print(
        "%s | %s n=%d | %s n=%d | probe %s"
        % (args.machine, first, report["n"][first], second, report["n"][second], probe.label),
        flush=True,
    )

    for name in args.encoders:
        path = args.cache / ("E_%s.npy" % name)
        if not path.exists():
            continue
        rows = np.load(path).astype(np.float32)[keep]
        masks = {o: here & (operator == o) for o in present}
        block = {
            "%s_to_%s" % (first, second): transfer(rows, plane, masks[first], masks[second], probe),
            "%s_to_%s" % (second, first): transfer(rows, plane, masks[second], masks[first], probe),
        }
        both = masks[first] | masks[second]
        held_size = int(len(np.unique(patient[masks[second]])))
        block["within_machine_random_patient_split"] = random_split_control(
            rows[both], plane[both], patient[both], held_size, probe, args.draws
        )
        block["cross_operator_mean"] = float(
            np.mean([block["%s_to_%s" % (first, second)], block["%s_to_%s" % (second, first)]])
        )
        block["random_split_mean"] = block["within_machine_random_patient_split"]["mean"]
        block["operator_specific_excess"] = (
            block["random_split_mean"] - block["cross_operator_mean"]
        )
        report["per_encoder"][name] = block
        print(
            "  %-14s cross-operator %.4f | random split %.4f | excess %+.4f"
            % (
                name,
                block["cross_operator_mean"],
                block["random_split_mean"],
                block["operator_specific_excess"],
            ),
            flush=True,
        )

    per = report["per_encoder"]
    excess = [b["operator_specific_excess"] for b in per.values()]
    report["summary"] = {
        "cross_operator_mean": float(np.mean([b["cross_operator_mean"] for b in per.values()])),
        "random_split_mean": float(np.mean([b["random_split_mean"] for b in per.values()])),
        "operator_specific_excess": float(np.mean(excess)),
        "ci95_over_models": [float(np.percentile(excess, 2.5)), float(np.percentile(excess, 97.5))],
        "encoders_where_operator_costs_more_than_random": int(sum(1 for v in excess if v > 0)),
        "n_encoders": len(per),
    }
    args.out.write_text(json.dumps(report, indent=1))
    s = report["summary"]
    print(
        "\ncross-operator %.4f | random split %.4f | operator-specific excess %+.4f %s | %d/%d"
        % (
            s["cross_operator_mean"],
            s["random_split_mean"],
            s["operator_specific_excess"],
            [round(x, 4) for x in s["ci95_over_models"]],
            s["encoders_where_operator_costs_more_than_random"],
            s["n_encoders"],
        )
    )
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
