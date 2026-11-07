#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is the objective ordering real? Permutation test on the objective labels.

Ordered by residual-minus-control delta on plane, the four `segmentation` encoders occupy the top
four of sixteen positions. On sub-plane three of four are in the top four. The top-four-of-sixteen
outcome alone is 1 in C(16,4) = 1,820 by exact combinatorics, but that argument does not extend to
the sub-plane case where the pattern is three of four, and it conditions on a cut-off chosen after
seeing the data. A permutation test handles both without that choice.

**The statistic is the MEAN RANK of the segmentation group**, which uses the whole ordering rather
than a threshold. Ranks run 1 (most negative delta) to 16 (most positive), so a HIGH mean rank is
the hypothesis: segmentation encoders keep information outside the shared subspace. The null
shuffles the objective assignment across the sixteen encoders, holding the deltas and the group
sizes fixed, and recomputes the mean rank.

**One-sided, upper tail, and the direction was fixed before the test**: the hypothesis is that
segmentation-pretrained encoders sit HIGH. The two-sided value is printed beside it.

**Reported on plane and on sub-plane separately, never pooled.** The two targets have different
chance levels (0.1667 and 0.3333), different row counts (12,058 and 2,828) and different numbers of
unresolved intervals (4 and 8 of 16), so a pooled p-value would describe neither.

**Every other objective group gets the same test, unselected.** Reporting only the group that
looked interesting would be the same after-the-fact choice the combinatorial argument makes. The
segmentation group is the pre-registered one; the rest are reported so a reader can see whether
some other group is equally extreme.

Exact combinatorics are printed beside the permutation p-value where the group size allows, as a
check on the sampler rather than as the headline.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encodes-json", required=True, help="gcca_encodes.json with per-fold values")
    ap.add_argument("--group", default="segmentation", help="the pre-registered group")
    ap.add_argument("--conditional-on", default=None,
                    help="hold this group's membership FIXED and permute labels only among the "
                         "remaining encoders. Required before any claim about a LOW group: with "
                         "segmentation occupying the top four by itself, some other group must "
                         "occupy the bottom, so an unconditional low rank is partly mechanical.")
    ap.add_argument("--bonferroni", type=int, default=None,
                    help="number of tests to correct for; prints the corrected threshold beside "
                         "each p so a cell that fails it cannot be read as significant")
    ap.add_argument("--draws", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    source = json.loads(Path(args.encodes_json).read_text())
    objective = source["pretraining_objective"]
    encoders = sorted(objective)
    groups: dict = {}
    for name in encoders:
        groups.setdefault(objective[name], []).append(name)
    print("%d encoders, %d objectives" % (len(encoders), len(groups)))
    for name, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print("  %-26s %d: %s" % (name, len(members), members))
    if args.group not in groups:
        raise SystemExit("REFUSING: pre-registered group %r absent; present: %s"
                         % (args.group, sorted(groups)))

    record = {"design": __doc__, "pre_registered_group": args.group,
              "groups": {k: sorted(v) for k, v in groups.items()},
              "statistic": "mean rank of the group, ranks 1 (most negative delta) to 16",
              "alternative": "upper tail: the group sits HIGH, i.e. keeps information outside "
                             "the shared subspace",
              "draws": args.draws, "targets": {}}

    rng = np.random.default_rng(args.seed)
    for target in ("plane", "sub_plane"):
        deltas, present = [], []
        for name in encoders:
            residual = source["residual"][name].get(target)
            control = source["residual_random"][name].get(target)
            if not residual or not control:
                continue
            deltas.append(residual["corrected_mean"] - control["corrected_mean"])
            present.append(name)
        if len(present) < 4:
            continue
        deltas = np.asarray(deltas)
        ranks = rankdata(deltas)
        rank_of = dict(zip(present, ranks))
        size = len(present)

        entry = {"n_encoders": size, "deltas": dict(zip(present, deltas.tolist())),
                 "ranks": {k: float(v) for k, v in rank_of.items()}, "by_group": {}}
        print("\n================ %s (%d encoders)" % (target, size))
        print("  %-26s %5s %12s %12s %10s %12s %12s"
              % ("objective", "n", "mean rank", "null mean", "null sd", "p upper", "p 2-sided"))

        for group_name, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            inside = [m for m in members if m in rank_of]
            if not inside:
                continue
            observed = float(np.mean([rank_of[m] for m in inside]))
            count = len(inside)
            # The null: which COUNT of the `size` encoders carry this label. Holding the deltas and
            # the group size fixed and shuffling the labels is exactly a uniform draw of a
            # size-`count` subset, so the sampler and the exact enumeration agree by construction.
            # The null pool. Unconditionally it is every rank; CONDITIONALLY it is only the ranks
            # held by encoders outside the fixed group, which is what removes the mechanical part:
            # if segmentation takes the top four, something must take the bottom, and an
            # unconditional test would score that necessity as a finding.
            if args.conditional_on and group_name != args.conditional_on:
                fixed = set(groups.get(args.conditional_on, []))
                pool = np.array([rank_of[m] for m in present if m not in fixed])
            else:
                pool = ranks
            if len(pool) <= count:
                continue
            draws = np.array([np.mean(rng.choice(pool, size=count, replace=False))
                              for _ in range(args.draws)])
            upper = float((1 + int((draws >= observed).sum())) / (1 + args.draws))
            centre = float(np.mean(pool))
            two = float((1 + int((np.abs(draws - centre) >= abs(observed - centre)).sum()))
                        / (1 + args.draws))
            exact = None
            if comb(len(pool), count) <= 500000:
                totals = [np.mean(subset) for subset in combinations(pool.tolist(), count)]
                exact = float(sum(1 for v in totals if v >= observed) / len(totals))
            entry["by_group"][group_name] = {
                "n": count, "members": inside, "mean_rank": observed,
                "null_mean": float(draws.mean()), "null_sd": float(draws.std(ddof=1)),
                "p_upper_permutation": upper, "p_two_sided_permutation": two,
                "p_upper_exact": exact,
                "pre_registered": group_name == args.group,
                "null_pool_size": int(len(pool)),
                "conditional_on": args.conditional_on if (
                    args.conditional_on and group_name != args.conditional_on) else None,
                "bonferroni_tests": args.bonferroni,
                "bonferroni_threshold": (0.05 / args.bonferroni) if args.bonferroni else None,
                "survives_bonferroni_two_sided": (bool(two < 0.05 / args.bonferroni)
                                                  if args.bonferroni else None),
                "significant_at_05": bool(upper < 0.05)}
            print("  %-26s %5d %12.3f %12.3f %10.3f %12.5f %12.5f%s"
                  % (group_name, count, observed, draws.mean(), draws.std(ddof=1), upper, two,
                     "   <- pre-registered" if group_name == args.group else ""))
            if exact is not None:
                print("  %-26s %5s exact upper-tail p = %.6f over C(%d,%d) = %d subsets"
                      % ("", "", exact, size, count, comb(size, count)))
        record["targets"][target] = entry

    print("\n================ the pre-registered group, both targets")
    print("  %-12s %6s %12s %12s %12s %s"
          % ("target", "n", "mean rank", "null mean", "p upper", "verdict"))
    for target, entry in record["targets"].items():
        block = entry["by_group"].get(args.group)
        if not block:
            continue
        print("  %-12s %6d %12.3f %12.3f %12.5f %s"
              % (target, block["n"], block["mean_rank"], block["null_mean"],
                 block["p_upper_permutation"],
                 "significant" if block["significant_at_05"] else "NOT significant"))
    both = [record["targets"][t]["by_group"][args.group]["significant_at_05"]
            for t in record["targets"] if args.group in record["targets"][t]["by_group"]]
    record["significant_on_both_targets"] = bool(both) and all(both)
    record["verdict"] = (
        "the %s group sits significantly high on BOTH targets: the ordering is a result, not a "
        "description" % args.group if record["significant_on_both_targets"] else
        "the %s group is NOT significantly high on both targets; the ordering remains a "
        "description" % args.group)
    print("\n  %s" % record["verdict"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("OBJECTIVE_ORDERING_DONE")


if __name__ == "__main__":
    main()
