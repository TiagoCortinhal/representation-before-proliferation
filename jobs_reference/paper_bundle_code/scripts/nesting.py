#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is the FETAL PLANES design a sequence or a lattice? Nesting of patient, scanner, operator, plane.

A restriction ladder only makes sense if the factors stand in a known relation. We already know
patients never span scanners, which made `both_barred` identical to `same_scanner_barred` to six
decimals and meant no "subject identity" reading could be separated from scanner. The same question
has to be answered for every pair before the ladder is designed, not after.

For an ordered pair (A, B), A is **nested inside** B when every level of A occurs with exactly one
level of B. If some level of A spans several levels of B, the two **cross** at that level. The test
is reported in both directions, with the number of spanning levels and the worst span, because
nesting is not symmetric: patient nested in scanner does not make scanner nested in patient.

Counts are reported on the ANALYSIS rows -- the cohort keep mask, n = 12,058 -- not on the raw file,
because the restrictions will be applied to those rows and a nesting that holds on the full file
could fail on the subset.

The operator field carries an `Other` catch-all bucket that is not a single operator. It is reported
BOTH ways: with the bucket included as a level, and over named operators only, because a catch-all
spanning every scanner would make operator look crossed with scanner for a reason that is an
artefact of the label rather than a fact about the data.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource


def relation(left: np.ndarray, right: np.ndarray) -> dict:
    """Does `left` nest inside `right`? Reported with the spanning levels named."""
    spans = {}
    for value in np.unique(left):
        partners = sorted(set(right[left == value].tolist()))
        if len(partners) > 1:
            spans[str(value)] = {"n_partners": len(partners),
                                 "frames": int((left == value).sum())}
    worst = max((v["n_partners"] for v in spans.values()), default=1)
    return {"n_levels_left": int(len(np.unique(left))),
            "n_levels_right": int(len(np.unique(right))),
            "n_left_levels_spanning": len(spans),
            "worst_span": int(worst),
            "nested": len(spans) == 0,
            "spanning_levels": dict(sorted(spans.items(),
                                           key=lambda kv: -kv[1]["n_partners"])[:12])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    labels_path = config.paths.data / "fp_emb" / "fp_labels.npz"
    cohort = source.cohort("FETAL_PLANES", labels_path=labels_path)
    keep = np.asarray(cohort.keep)
    stored = np.load(labels_path, allow_pickle=True)

    patient = np.asarray(stored["patient"])[keep]
    scanner = np.asarray(stored["machine"])[keep].astype(int)
    operator = np.asarray(stored["operator"])[keep].astype(int)
    plane = np.asarray(stored["plane"])[keep].astype(int)
    scanner_names = [str(x) for x in stored["mach_names"]]
    operator_names = [str(x) for x in stored["op_names"]]
    plane_names = [str(x) for x in stored["plane_names"]]
    n = int(keep.sum())

    catch_all = operator_names.index("Other") if "Other" in operator_names else None
    named = (operator != catch_all) if catch_all is not None else np.ones(n, bool)

    print("n = %d analysis rows" % n)
    print("patients  %d" % len(np.unique(patient)))
    print("scanners  %d: %s" % (len(np.unique(scanner)),
                                {scanner_names[v]: int((scanner == v).sum())
                                 for v in np.unique(scanner)}))
    print("operators %d: %s" % (len(np.unique(operator)),
                                {operator_names[v]: int((operator == v).sum())
                                 for v in np.unique(operator)}))
    print("planes    %d: %s" % (len(np.unique(plane)),
                                {plane_names[v]: int((plane == v).sum())
                                 for v in np.unique(plane)}))
    print("named-operator rows: %d of %d" % (int(named.sum()), n), flush=True)

    factors = {"patient": patient, "scanner": scanner, "operator": operator, "plane": plane}
    record = {"design": __doc__, "n_rows": n,
              "levels": {name: int(len(np.unique(values))) for name, values in factors.items()},
              "counts": {"scanner": {scanner_names[v]: int((scanner == v).sum())
                                     for v in np.unique(scanner)},
                         "operator": {operator_names[v]: int((operator == v).sum())
                                      for v in np.unique(operator)},
                         "plane": {plane_names[v]: int((plane == v).sum())
                                   for v in np.unique(plane)},
                         "patients": int(len(np.unique(patient)))},
              "named_operator_rows": int(named.sum()),
              "relations": {}, "relations_named_operator_only": {}}

    print("\n%-22s %10s %10s %14s %10s %s"
          % ("relation", "levels L", "levels R", "L spanning R", "worst", "verdict"))
    for left_name, right_name in itertools.permutations(factors, 2):
        out = relation(factors[left_name], factors[right_name])
        record["relations"]["%s_in_%s" % (left_name, right_name)] = out
        print("%-22s %10d %10d %14d %10d %s"
              % ("%s in %s" % (left_name, right_name), out["n_levels_left"],
                 out["n_levels_right"], out["n_left_levels_spanning"], out["worst_span"],
                 "NESTED" if out["nested"] else "crosses"))

    print("\nnamed operators only (the 'Other' bucket is not one operator):")
    print("%-22s %10s %10s %14s %10s %s"
          % ("relation", "levels L", "levels R", "L spanning R", "worst", "verdict"))
    sub = {name: values[named] for name, values in factors.items()}
    for left_name, right_name in itertools.permutations(factors, 2):
        out = relation(sub[left_name], sub[right_name])
        record["relations_named_operator_only"]["%s_in_%s" % (left_name, right_name)] = out
        print("%-22s %10d %10d %14d %10d %s"
              % ("%s in %s" % (left_name, right_name), out["n_levels_left"],
                 out["n_levels_right"], out["n_left_levels_spanning"], out["worst_span"],
                 "NESTED" if out["nested"] else "crosses"))

    # Joint cell sizes for every restriction the ladder could use, so item 2's fraction rule can
    # be applied without a second pass.
    print("\njoint cell sizes, for the fraction rule")
    joint = {}
    for combo in (("scanner",), ("operator",), ("plane",), ("scanner", "plane"),
                  ("operator", "plane"), ("scanner", "operator")):
        keys = [factors[name] for name in combo]
        counter = Counter(zip(*[k.tolist() for k in keys]))
        sizes = sorted(counter.values(), reverse=True)
        joint["+".join(combo)] = {"n_cells": len(counter),
                                  "sizes": sizes,
                                  "min": min(sizes), "max": max(sizes),
                                  "median": int(np.median(sizes))}
        print("  %-22s %3d cells, sizes %d..%d (median %d)"
              % ("+".join(combo), len(counter), min(sizes), max(sizes), int(np.median(sizes))))
    record["joint_cells"] = joint

    # The fraction rule, applied: which cells can carry f*pool >= 1 and >= 2 for CKNNA.
    print("\nfraction rule: k = round(f * pool); cells that cannot carry it are EXCLUDED, not capped")
    feasibility = {}
    for label, info in joint.items():
        row = {}
        for fraction in (0.004, 0.01):
            usable = [s for s in info["sizes"] if round(fraction * s) >= 2]
            row["f=%.3f" % fraction] = {
                "cells_usable": len(usable), "cells_total": info["n_cells"],
                "frames_usable": int(sum(usable)),
                "frames_total": int(sum(info["sizes"])),
                "excluded_sizes": [s for s in info["sizes"] if round(fraction * s) < 2]}
            print("  %-22s f=%.3f  %2d/%2d cells usable, %5d/%5d frames, excluded sizes %s"
                  % (label, fraction, len(usable), info["n_cells"], sum(usable),
                     sum(info["sizes"]), row["f=%.3f" % fraction]["excluded_sizes"]))
        feasibility[label] = row
    record["fraction_feasibility"] = feasibility

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("NESTING_DONE")


if __name__ == "__main__":
    main()
