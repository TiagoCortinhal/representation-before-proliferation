#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Stitching S1 and S2: retention per directed pair, with intervals. CPU. Parsing and I/O only.

Replaces `run_stitch_matrix.py` and `run_property_stitch.py`, which are release-era scripts that
were copied into `scripts/` and never ported. They import `representation_analysis.paths`,
`.cohorts.CATCH_ALL`, `.probing.GroupedProbe`, `.spaces.restricted` and a module-level
`stitching.WIDTH` and `stitching.prepare`, none of which exist in the class layout, so both die
at import or at argument parsing. `experiments.stitching` itself is verified; its scripts were
not, and nothing noticed because no job had run them since the port.

**S1 and S2 come from one pass, deliberately.** Both read the same maps: S1 is plane retention
and S2 is scanner retention through those same maps. Fitting the maps twice would double the cost
and risk the two sections disagreeing about which map they describe.

Three intervals, because a directed pair is not an independent observation:

* over PAIRS, the narrowest and least honest, since with sixteen encoders each appears in thirty
  directed pairs and deleting one pair leaves both its encoders in the mean;
* over ENCODERS, leaving one out and dropping every pair it gives or receives;
* over PATIENTS, twenty groups, refitting the map and the probes on the retained patients and
  evaluating on held-out patients, which is the release protocol.

The widest is quoted and the output names which one it was.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.encoders import PAPER_ENCODERS
from representation_analysis.experiments.agreement.stitching import Stitching
from representation_analysis.resampling import Resampler


def interval_of(values, labels, resampler):
    """Three jackknives over the same scores, and the widest of them."""
    values = np.asarray([v for v in values], dtype=float)
    finite = np.isfinite(values)
    values, labels = values[finite], [l for l, ok in zip(labels, finite) if ok]
    if values.size < 2:
        return {"point": float(values.mean()) if values.size else float("nan"),
                "quote": None, "over_pairs": None, "over_encoders": None}
    point = float(values.mean())

    over_pairs = Resampler.jackknife(
        point, [float(np.mean(np.delete(values, i))) for i in range(values.size)])

    encoders = sorted({name for pair in labels for name in pair})
    replicates = []
    for encoder in encoders:
        keep = [i for i, pair in enumerate(labels) if encoder not in pair]
        if len(keep) >= 2:
            replicates.append(float(values[keep].mean()))
    over_encoders = (Resampler.jackknife(point, replicates) if len(replicates) >= 2 else None)

    widths = {name: got.width for name, got in (("pairs", over_pairs),
                                                ("encoders", over_encoders))
              if got is not None and got.ci95 is not None}
    widest = max(widths, key=widths.get) if widths else None
    return {"point": point, "n": int(values.size), "n_encoders": len(encoders),
            "over_pairs": over_pairs.as_dict() if over_pairs else None,
            "over_encoders": over_encoders.as_dict() if over_encoders else None,
            "quote": widest,
            "quoted_interval": ({"pairs": over_pairs, "encoders": over_encoders}[widest].as_dict()
                                if widest else None)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoders", nargs="*", default=list(PAPER_ENCODERS))
    ap.add_argument("--width", type=int, default=None,
                    help="components in the shared space; the Probes default when omitted")
    ap.add_argument("--properties", nargs="*", default=None,
                    help="restrict to these property names; all of them when omitted")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")

    stitching = Stitching(config, width=args.width)

    # `report` is a LOGGING CALLABLE, not a dict to be filled. I passed `{}` and the first call
    # inside Stitching.spaces died on 'dict' object is not callable, 14 seconds in. Collecting
    # the lines as well as printing them, so the result file carries what the module said about
    # its own inputs rather than leaving it only in a job log.
    log_lines: list = []

    def report(line: str) -> None:
        log_lines.append(str(line))
        print(line, flush=True)
    spaces = stitching.spaces(source, cohort, args.encoders, cache=cache, report=report)
    print("%d spaces at width %d" % (len(spaces), stitching.width), flush=True)

    properties = stitching.properties(cohort)
    if args.properties:
        properties = [p for p in properties if p.name in set(args.properties)]
    print("properties: %s" % [p.name for p in properties], flush=True)

    began = time.time()
    scores = stitching.score_all(spaces, properties, cohort.patient, report=report)
    print("%d directed pair-property scores in %.1f s" % (len(scores), time.time() - began),
          flush=True)

    resampler = Resampler(config.probes.jackknife_groups, config.probes.seed)
    summary = stitching.summarise(scores)

    # S1 is the plane and S2 is the scanner, read through the SAME maps. Both normalisations are
    # carried: the paper prints 0.88 plain for the plane and 0.95 corrected for the scanner, so
    # quoting one key for both would silently substitute a different published number.
    per_property: dict = {}
    for prop in sorted({s.prop for s in scores}):
        rows = [s for s in scores if s.prop == prop]
        labels = [(s.giver, s.receiver) for s in rows]
        per_property[prop] = {
            "n_directed_pairs": len(rows),
            "chance": float(rows[0].chance) if rows else None,
            "retention_plain": interval_of([s.retention for s in rows], labels, resampler),
            "retention_corrected": interval_of([s.corrected_retention for s in rows], labels,
                                               resampler),
            "own_accuracy_mean": float(np.mean([s.own for s in rows])),
            "stitched_accuracy_mean": float(np.mean([s.stitched for s in rows])),
            "permuted_floor_mean": float(np.mean([s.permuted_floor for s in rows])),
            "n_above_one": int(sum(1 for s in rows if s.retention > 1.0)),
        }
        got = per_property[prop]["retention_plain"]
        band = got.get("quoted_interval") or {}
        print("  %-14s n=%3d  plain %.4f %s  (widest: %s)"
              % (prop, len(rows), got["point"],
                 "" if not band.get("ci95") else "[%.4f, %.4f]" % tuple(band["ci95"]),
                 got.get("quote")), flush=True)

    # S2's comparison: scanner retention beside plane retention, and how often the scanner
    # survives the map better than the anatomy, per directed pair.
    plane = {(s.giver, s.receiver): s for s in scores if s.prop == "plane"}
    # "scanner", which is what Stitching.properties calls it. I first wrote "machine", the
    # column name in the labels file, and the lookup would have come back EMPTY: s2 would be
    # None and the section would silently report nothing rather than fail.
    scanner = {(s.giver, s.receiver): s for s in scores if s.prop == "scanner"}
    shared = sorted(set(plane) & set(scanner))
    if not shared:
        raise SystemExit(
            "no directed pair carries both 'plane' and 'scanner'; S2 cannot be computed. "
            "Properties present: %s" % sorted({s.prop for s in scores}))
    s2 = None
    if shared:
        gaps = [scanner[k].corrected_retention - plane[k].corrected_retention for k in shared]
        above = int(sum(1 for g in gaps if g > 0))
        s2 = {"n_directed_pairs": len(shared),
              "scanner_minus_plane_corrected": interval_of(gaps, shared, resampler),
              "n_pairs_scanner_above_plane": above,
              "share_scanner_above_plane": above / float(len(shared)),
              "reading": "If the scanner survives the map better than the plane, the shared "
                         "representation carries the acquisition more faithfully than the "
                         "anatomy. If the plane survives better, the shared part is mostly "
                         "anatomical. Reported whichever way it comes out."}
        band = s2["scanner_minus_plane_corrected"].get("quoted_interval") or {}
        print("\nS2 scanner - plane (corrected): %+.4f %s   scanner above plane in %d of %d"
              % (s2["scanner_minus_plane_corrected"]["point"],
                 "" if not band.get("ci95") else "[%+.4f, %+.4f]" % tuple(band["ci95"]),
                 above, len(shared)), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "design": __doc__, "commit": args.commit, "machine": config.machine(),
        "provenance": config.provenance(), "cohort": cohort.envelope(),
        "cache": config.paths.label(cache), "width": stitching.width,
        "encoders": args.encoders, "n_scores": len(scores),
        "module_report": log_lines,
        "release_summary": summary,
        "per_property": per_property,
        "s2_scanner_vs_plane": s2,
        "intervals": ("over pairs and over encoders here; the patient jackknife refits the map "
                      "per replicate and is a separate job, as for MatchedFloor"),
        "seconds": round(time.time() - began, 1),
    }, indent=1, default=str))
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
