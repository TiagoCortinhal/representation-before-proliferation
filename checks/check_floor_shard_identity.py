#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does a sharded matched-floor run produce the same numbers as the monolithic one?

The gate on the array. Splitting the 120 pairs across tasks is only safe if a pair's record does
not depend on which other pairs were measured beside it, and that is an argument about the code,
not a measurement. This check turns it into a measurement: take a reference produced by a single
process that measured all 120 pairs in one pass, take the shards, and compare every number they
have in common.

**The tolerance is zero by default, and that is the point.** The two runs execute the same
expressions on the same arrays in the same order; the only thing that differs is how many pairs
one process handled. Anything other than an exact match means the loop carried state between
pairs, and a 1e-12 difference would be just as much a defect as a large one. ``--tol`` exists so
that a genuine cross-node comparison can be made separately, not so this gate can be relaxed
until it passes.

Non-numeric fields are compared too, and a mismatch there is a failure: a pair whose status or
architecture changed between the two runs has not been reproduced, however well its floats agree.

    check_floor_shard_identity.py --reference rep_0.json --candidate full.partial.000-005.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def load_pairs(path: Path) -> dict:
    """``{pair name: record}`` from either an assembled result or a shard's partial file."""
    if path.suffix == ".jsonl":
        out = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError:
                print("  ignored a torn line in %s" % path.name)
                continue
            if document.get("record") == "pair":
                out[document["data"]["pair"]] = document["data"]
        return out
    document = json.loads(path.read_text())
    return {record["pair"]: record for record in document["pairs"]}


def leaves(node, trail: str = "") -> dict:
    """Every scalar in a record, keyed by its path, so nothing is compared by eye."""
    out = {}
    if isinstance(node, dict):
        for key, value in node.items():
            out.update(leaves(value, "%s.%s" % (trail, key) if trail else str(key)))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            out.update(leaves(value, "%s[%d]" % (trail, index)))
    else:
        out[trail] = node
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True,
                    help="a result measured in ONE process, e.g. job 5526803_0's rep_0.json")
    ap.add_argument("--candidate", required=True, nargs="+",
                    help="assembled result(s) or shard partial file(s)")
    ap.add_argument("--tol", type=float, default=0.0,
                    help="allowed absolute difference on floats (default 0.0, exact)")
    ap.add_argument("--out", default=None, help="write the comparison as JSON here as well")
    args = ap.parse_args()

    reference = load_pairs(Path(args.reference))
    candidate: dict = {}
    for name in args.candidate:
        for pair, record in load_pairs(Path(name)).items():
            if pair in candidate:
                print("FAIL %s appears in more than one candidate file" % pair)
                return 1
            candidate[pair] = record

    shared = [pair for pair in reference if pair in candidate]
    print("reference %s: %d pairs" % (Path(args.reference).name, len(reference)))
    print("candidate: %d pairs from %d file(s)" % (len(candidate), len(args.candidate)))
    print("compared:  %d pairs present in both\n" % len(shared))
    if not shared:
        print("FAIL nothing to compare: the candidate holds none of the reference's pairs")
        return 1
    only_candidate = sorted(set(candidate) - set(reference))
    if only_candidate:
        print("FAIL the candidate holds pairs the reference does not: %s"
              % ", ".join(only_candidate))
        return 1

    worst = 0.0
    worst_at = ""
    failures, n_floats, n_exact = [], 0, 0
    for pair in shared:
        left, right = leaves(reference[pair]), leaves(candidate[pair])
        if set(left) != set(right):
            failures.append("%s: fields differ (%s)"
                            % (pair, sorted(set(left) ^ set(right))[:6]))
            continue
        for key in sorted(left):
            a, b = left[key], right[key]
            if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) \
                    or not isinstance(b, (int, float)):
                if a != b:
                    failures.append("%s %s: %r vs %r" % (pair, key, a, b))
                continue
            n_floats += 1
            if math.isnan(a) and math.isnan(b):
                n_exact += 1
                continue
            difference = abs(float(a) - float(b))
            if difference == 0.0:
                n_exact += 1
            if difference > worst:
                worst, worst_at = difference, "%s %s" % (pair, key)
            if difference > args.tol:
                failures.append("%s %s: %.17g vs %.17g, |d| = %.3g" % (pair, key, a, b, difference))

    print("floats compared: %d, exactly equal: %d" % (n_floats, n_exact))
    print("maximum absolute difference: %.3g%s"
          % (worst, "" if not worst_at else "   at %s" % worst_at))
    for line in failures[:40]:
        print("  FAIL %s" % line)
    if len(failures) > 40:
        print("  ... and %d more" % (len(failures) - 40))

    verdict = "PASS" if not failures else "FAIL"
    print("\n%s sharded records reproduce the monolithic reference on %d pairs at tol %g"
          % (verdict, len(shared), args.tol))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"reference": args.reference, "candidate": args.candidate, "tol": args.tol,
             "n_pairs_compared": len(shared), "n_floats": n_floats, "n_exact": n_exact,
             "max_abs_difference": worst, "max_at": worst_at,
             "n_failures": len(failures), "failures": failures[:200],
             "verdict": verdict}, indent=1))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
