#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Combine the full-sample matched floor with its patient replicates. CPU, arithmetic only.

Three intervals are produced for every arm and the WIDEST is the one quoted, because the three
resample different things and the pairs are not independent:

* **over pairs** — delete one pair at a time. The narrowest and the least honest, because with
  sixteen encoders each one appears in fifteen pairs, so deleting a pair leaves both of its
  encoders in the mean;
* **over encoders** — delete one encoder and every pair it belongs to. The resampling unit the
  dependence actually lives at;
* **over patients** — delete one patient group of twenty and recompute EVERYTHING on the rest,
  floors included. Each replicate is a separate job because one pass costs about ELEVEN HOURS on
  one core: measured, not estimated, by job 5526803_0 (replicate 0, 11:04:27 elapsed against
  11:02:20 of CPU on a single core). The "about ninety minutes" this file and
  ``run_matched_floor.py`` both used to quote was wrong by a factor of seven, and it is what
  sized two jobs that died on the wall clock with nothing written.

Beside each arm goes the count of DISTINCT FLOOR VALUES entering it, which is the number that
stops a tight interval being over-read: ten pairs drawn from two architecture groups carry two
floors between them, and an interval over those ten says the pairs agree with each other rather
than that ten independent floors were measured.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from representation_analysis.experiments.agreement.matched_floor import MatchedFloor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", required=True, help="the full-sample result")
    ap.add_argument("--replicates", nargs="*", default=[],
                    help="per-replicate results, one deleted patient group each")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    full = json.loads(Path(args.full).read_text())
    replicates = {}
    for path in args.replicates:
        document = json.loads(Path(path).read_text())
        replicates[str(document.get("replicate", path))] = document["pairs"]

    summary = MatchedFloor.summarise(full["pairs"], replicates or None)
    measured = [r for r in full["pairs"] if r.get("status") == "measured"]
    groups = full.get("architecture_groups", {})
    covered = {r["left_architecture"] for r in measured} | {r["right_architecture"]
                                                            for r in measured}

    # Coverage is derived from the counts, not passed on the command line: a flag can go stale
    # the moment the run it described finishes, which is exactly what happened to the 120/120
    # run this replaced -- it reported "partial" while its own counts read full. "full" means
    # every pair measured AND every architecture group has an untrained counterpart; anything
    # short of that is "partial", regardless of what a caller believes.
    coverage = ("full" if len(measured) == len(full["pairs"]) and len(covered) >= len(groups)
                else "partial")

    # The open_clip caveat is carried in the output rather than left to a reader's memory: the
    # existing random ViT-B/16 seeds were built with timm preprocessing, so for the two open_clip
    # encoders on that backbone the floor is the right architecture through the wrong input
    # pipeline.
    approximate = sorted({r["pair"] for r in measured
                          if {"BiomedCLIP", "CLIP-LAION-B"} & set(MatchedFloor.members(r))})

    report = {
        "design": __doc__,
        "coverage": coverage,
        "coverage_note": (
            ("FULL COVERAGE. %d of %d pairs measured; %d of %d architecture groups have an "
             "untrained counterpart." if coverage == "full" else
             "PARTIAL COVERAGE. %d of %d pairs measured; %d of %d architecture groups have an "
             "untrained counterpart. Every number here is conditional on that.")
            % (len(measured), len(full["pairs"]), len(covered), len(groups))),
        "n_pairs_measured": len(measured),
        "n_pairs_total": len(full["pairs"]),
        "architecture_groups": groups,
        "groups_covered": sorted(covered),
        "groups_uncovered": sorted(set(groups) - covered),
        "n_patient_replicates": len(replicates),
        "approximate_floors": {
            "pairs": approximate,
            "why": "the untrained ViT-B/16 seeds were built with timm preprocessing; "
                   "BiomedCLIP and CLIP-LAION-B are open_clip, so the floor is the right "
                   "architecture through the wrong input pipeline. Approximate until open_clip "
                   "counterparts exist."},
        "commit": full.get("commit"),
        "machine": full.get("machine"),
        "cache_digests": full.get("cache_digests"),
        "summary": summary,
        "pairs": full["pairs"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))

    print(report["coverage_note"])
    print("patient replicates: %d\n" % len(replicates))
    print("%-16s %5s %7s %9s  %-34s %s"
          % ("arm", "pairs", "floors", "point", "quoted interval", "widest"))
    for key in sorted(summary):
        block = summary[key]
        got = block.get("quoted_interval") or {}
        band = ("[%+.4f, %+.4f]" % tuple(got["ci95"])) if got.get("ci95") else "none"
        print("%-16s %5d %7d %+9.4f  %-34s %s"
              % (key, block["n_pairs"], block["n_distinct_floors"], block["point"],
                 band, block.get("quote")))
        for name, interval in (("pairs", block["over_pairs"]),
                               ("encoders", block["over_encoders"]),
                               ("patients", block["over_patients"])):
            if interval and interval.get("ci95"):
                print("        %-9s [%+.4f, %+.4f]  width %.4f"
                      % (name, interval["ci95"][0], interval["ci95"][1],
                         interval["ci95"][1] - interval["ci95"][0]))
    print()
    for key in sorted(k for k in summary if k.endswith("|same")):
        per_group = summary[key].get("per_group") or {}
        if not per_group:
            continue
        print("%s, per architecture group:" % key)
        for name, block in per_group.items():
            print("   %-26s n=%d floors=%d  floor %+.4f  mean difference %+.4f"
                  % (name, block["n_pairs"], block["n_distinct_floors"],
                     block["floor"], block["mean_difference"]))
    if approximate:
        print("\napproximate floors (open_clip against a timm-built counterpart): %s"
              % ", ".join(approximate))
    if report["groups_uncovered"]:
        print("uncovered architecture groups: %s" % ", ".join(report["groups_uncovered"]))


if __name__ == "__main__":
    main()
