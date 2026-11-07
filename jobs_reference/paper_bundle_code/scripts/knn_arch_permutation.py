#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does architecture govern LOCAL neighbourhood structure, where it does not govern global geometry?

Linear CKA put the architecture effect at upper-tail p = 0.2688 unwhitened, indistinguishable from
zero. Every local measure shows the same effect consistently in SIGN across 25 values of k and both
spaces: same-architecture above cross-architecture everywhere, by ~0.025 on mutual k-NN and
~0.05-0.08 on CKNNA. Consistency in sign is not significance, so this tests it.

Identical construction to the linear-CKA test, deliberately, so the two p-values are comparable:
the partition structure is held fixed -- group sizes {1:9, 3:1, 4:1}, hence 9 same-architecture and
111 cross pairs on every draw -- and the sixteen encoder NAMES are permuted across it. The measured
values are relabelled, never resampled, so the null carries the real dependence of a pair table in
which each encoder appears in fifteen pairs and the nine same-architecture pairs come from only
seven encoders.

Reported at **k = 49** and at **k = 27**, the unwhitened CKNNA maximum, for both measures in both
spaces. Upper tail, since the directional question is whether shared architecture RAISES agreement,
with the two-sided value printed beside it and an add-one so a finite draw count never reports zero.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.experiments.matched_floor import MatchedFloor


def same_pairs_for(assignment: dict) -> set:
    groups: dict = {}
    for name, architecture in assignment.items():
        groups.setdefault(architecture, []).append(name)
    out = set()
    for members in groups.values():
        for pair in itertools.combinations(sorted(members), 2):
            out.add(pair)
    return out


def gap(values: dict, same: set) -> tuple:
    inside = [v for key, v in values.items() if key in same]
    outside = [v for key, v in values.items() if key not in same]
    if not inside or not outside:
        return (float("nan"),) * 3
    first, second = float(np.mean(inside)), float(np.mean(outside))
    return first, second, first - second


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--knn-json", required=True, help="knn_measures.json")
    ap.add_argument("--ks", type=int, nargs="*", default=[27, 49])
    ap.add_argument("--draws", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    floor = MatchedFloor(config)
    source = json.loads(Path(args.knn_json).read_text())

    encoders = sorted(source["encoders"])
    architecture = {name: floor.table[name] for name in encoders}
    truth = same_pairs_for(architecture)
    sizes = Counter(Counter(architecture.values()).values())
    print("encoders %d, architectures %d, group sizes %s"
          % (len(encoders), len(set(architecture.values())), dict(sorted(sizes.items()))))
    print("same-architecture pairs %d, cross %d" % (len(truth), 120 - len(truth)), flush=True)

    # One set of draws, reused for every measure / space / k, so the p-values are comparable rather
    # than differing by draw noise.
    rng = np.random.default_rng(args.seed)
    order = list(architecture.values())
    shuffles = [same_pairs_for(dict(zip(list(rng.permutation(encoders)), order)))
                for _ in range(args.draws)]
    print("built %d label permutations" % len(shuffles), flush=True)

    record = {"design": __doc__, "draws": args.draws, "seed": args.seed,
              "architecture": architecture, "ks": list(args.ks),
              "n_same": len(truth), "n_cross": 120 - len(truth),
              "alternative": "upper tail: shared architecture RAISES agreement",
              "linear_cka_reference": {"p_upper_unwhitened": 0.2688, "p_upper_whitened": 0.1159},
              "results": {}}

    print("\n  %-12s %-12s %-4s %10s %10s %11s %8s %10s %10s"
          % ("measure", "space", "k", "same", "cross", "gap", "gap/sd", "p_upper", "p_2sided"))
    for measure in ("mutual_knn", "cknna"):
        for space in ("unwhitened", "whitened"):
            for k in args.ks:
                cells = source["spaces"][space]["ks"][str(k)]["cells"]
                values = {}
                for key, entry in cells.items():
                    left, right = key.split("|", 1)
                    value = entry[measure]
                    if value is None:
                        continue
                    values[(left, right) if left <= right else (right, left)] = float(value)
                if len(values) != 120:
                    raise SystemExit("%s %s k=%d: %d pairs, expected 120"
                                     % (measure, space, k, len(values)))

                same_obs, cross_obs, observed = gap(values, truth)
                null = np.array([gap(values, s)[2] for s in shuffles], dtype=np.float64)
                upper = float((1 + int((null >= observed).sum())) / (1 + args.draws))
                two = float((1 + int((np.abs(null) >= abs(observed)).sum())) / (1 + args.draws))
                standardised = float((observed - null.mean()) / null.std(ddof=1))
                key = "%s|%s|k%d" % (measure, space, k)
                record["results"][key] = {
                    "measure": measure, "space": space, "k": k,
                    "mean_same": same_obs, "mean_cross": cross_obs, "observed_gap": observed,
                    "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                    "null_975": float(np.quantile(null, 0.975)),
                    "gap_in_null_sd": standardised,
                    "p_upper": upper, "p_two_sided": two,
                    "n_draws_at_least_observed": int((null >= observed).sum()),
                    "significant_at_05": bool(upper < 0.05),
                }
                print("  %-12s %-12s %-4d %10.6f %10.6f %+11.6f %8.2f %10.4f %10.4f"
                      % (measure, space, k, same_obs, cross_obs, observed, standardised,
                         upper, two), flush=True)

    significant = sorted(k for k, v in record["results"].items() if v["significant_at_05"])
    record["significant_cells"] = significant
    record["n_significant"] = len(significant)
    record["n_cells"] = len(record["results"])
    record["verdict"] = (
        "architecture governs LOCAL neighbourhood structure where it does not govern global "
        "geometry: %d of %d local cells reach p < 0.05 against linear CKA's 0.2688"
        % (len(significant), len(record["results"])) if significant else
        "the local architecture effect is NOT significant either, despite being consistent in "
        "sign: %d of %d cells reach p < 0.05. Consistency in sign across k is not independent "
        "evidence -- the k values are nested neighbour sets of the same encoders."
        % (len(significant), len(record["results"])))
    print("\n  %d of %d cells significant at 0.05" % (len(significant), len(record["results"])))
    print("  verdict: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("KNN_ARCH_PERMUTATION_DONE")


if __name__ == "__main__":
    main()
