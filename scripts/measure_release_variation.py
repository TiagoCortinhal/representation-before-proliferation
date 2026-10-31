#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""How much does the RELEASE disagree with itself on the external numbers? CPU, no new science.

`equivalence_external.py` compares the port's pooled cohort accuracies against the values stored
in `gate_baseline_95.json` at 1e-10, and five of six miss by 1.3e-5 to 5.5e-5. Two explanations
fit that equally well from where the check stands:

* the quantity is **not reproducible to 1e-10 at all**, because a patient-grouped logistic probe
  over 4,843 rows is solved iteratively and its last digits move with the BLAS kernel, the thread
  count and the node's instruction set;
* the **port differs from the release** in a fold boundary, a tie-break, a solver setting or a
  library version.

Only the first can be measured without guessing, and measuring it decides between them. Run the
release's own `run_aline_external.py` three times — twice on one node, once on another — and ask
what IT does. If the release cannot reproduce itself to 1e-10, then 1e-10 was never the right
tolerance for a probe-derived quantity and the port is not at fault. If it reproduces itself
exactly and the port does not, the difference is the port's and has to be found.

This script does the arithmetic only; the runs are a job script's business. It takes the stored
release result and the repeat runs, and reports every pairwise difference.

**Exact arithmetic is not in scope here.** Pooling, counts and ratios of stored numbers stay at
1e-10 whatever this measures: they are sums and divisions of numbers already on disk, and no
BLAS kernel makes those move.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

QUANTITIES = ("pooled_source", "pooled_target", "decrease")


def pooled(document: dict) -> dict:
    """The three cohort numbers, pooled over models exactly as the check pools them."""
    rows = document["arm"]["per_model"]
    source = float(np.mean([r["id_balanced"] for r in rows.values()]))
    target = float(np.mean([r["ood_balanced"] for r in rows.values()]))
    return {"pooled_source": source, "pooled_target": target,
            "decrease": target - source, "n_models": len(rows)}


def per_model(document: dict) -> dict:
    """Every per-model number, so a disagreement can be located rather than just totalled."""
    return {name: {k: float(v) for k, v in row.items() if isinstance(v, (int, float))}
            for name, row in document["arm"]["per_model"].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stored", required=True, help="the release's own stored result")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="repeat runs of the release, labelled node:path")
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stored = json.loads(Path(args.stored).read_text())
    runs = {}
    for item in args.runs:
        label, _, path = item.partition("=")
        runs[label] = json.loads(Path(path).read_text())

    report = {"design": __doc__, "target": args.target, "stored": args.stored,
              "stored_pooled": pooled(stored), "runs": {}, "against_stored": {},
              "between_runs": {}, "per_model_worst": {}}

    for label, document in runs.items():
        report["runs"][label] = {"pooled": pooled(document),
                                 "node": document.get("provenance", {}).get("node")
                                 or document.get("provenance", {}).get("hostname")}
        report["against_stored"][label] = {
            q: abs(pooled(document)[q] - pooled(stored)[q]) for q in QUANTITIES}
        mine, theirs = per_model(document), per_model(stored)
        worst, where = 0.0, None
        for name in sorted(set(mine) & set(theirs)):
            for key in sorted(set(mine[name]) & set(theirs[name])):
                difference = abs(mine[name][key] - theirs[name][key])
                if difference > worst:
                    worst, where = difference, "%s.%s" % (name, key)
        report["per_model_worst"][label] = {"worst": worst, "where": where}

    labels = sorted(runs)
    for i, left in enumerate(labels):
        for right in labels[i + 1:]:
            report["between_runs"]["%s vs %s" % (left, right)] = {
                q: abs(pooled(runs[left])[q] - pooled(runs[right])[q]) for q in QUANTITIES}

    everything = [v for d in report["against_stored"].values() for v in d.values()]
    everything += [v for d in report["between_runs"].values() for v in d.values()]
    report["max_release_variation"] = max(everything) if everything else 0.0
    report["reading"] = (
        "If this is near 1e-5 the quantity is solver and BLAS noise and 1e-10 was never the "
        "right tolerance for it. If it is at or below 1e-10 the release reproduces itself and "
        "any disagreement of the port is the port's."
        if everything else "no runs supplied")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))

    print("target %s   stored %s" % (args.target, {k: round(v, 10) for k, v in
                                                   report["stored_pooled"].items()
                                                   if k != "n_models"}))
    print("\n%-14s %-22s %12s %12s %12s" % ("run", "node", *QUANTITIES))
    for label in labels:
        row = report["runs"][label]
        print("%-14s %-22s %12.10f %12.10f %12.10f"
              % (label, row["node"] or "?", *(row["pooled"][q] for q in QUANTITIES)))
    print("\ndifference against the release's stored values:")
    for label in labels:
        print("  %-12s %s" % (label, {q: "%.3e" % v for q, v
                                      in report["against_stored"][label].items()}))
        print("     worst per-model %s at %s"
              % ("%.3e" % report["per_model_worst"][label]["worst"],
                 report["per_model_worst"][label]["where"]))
    print("\nbetween runs:")
    for pair, d in report["between_runs"].items():
        print("  %-24s %s" % (pair, {q: "%.3e" % v for q, v in d.items()}))
    print("\nmax release variation %.3e" % report["max_release_variation"])
    print(report["reading"])


if __name__ == "__main__":
    main()
