#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Per-pair architecture-matched floors for the 120 encoder pairs, as resumable shards.

**One pass costs about eleven hours on one core.** Measured, not estimated: job 5526803_0
(replicate 0) ran 11:04:27 against 11:02:20 of CPU on a single core. The "about ninety minutes"
this file quoted until now was wrong by a factor of seven, and it is what sized the two jobs that
died on the wall clock having written nothing at all: 5526334 (full sample, 6 h limit, 5:59:12 of
real compute thrown away) and the first half of the array it belonged to.

Three things follow, and this script implements all three:

* **the pairs are split**, by index range over :meth:`MatchedFloor.assign`'s fixed order, so a
  Slurm array runs them as short tasks instead of one job that must survive eleven hours;
* **every pair is written the moment it is measured**, to a line-delimited partial file, and a
  restarted shard skips what its own partial already holds. A kill now costs the pair in flight,
  not the day;
* **the result is assembled from the partials in a separate step** that refuses to write while
  any of the 120 indices is missing or present twice. An incomplete mean over pairs is not a
  weaker version of this result, it is a different and wrong one, so the failure is a refusal
  rather than a smaller number.

The watchdog is the fourth thing. Two jobs (5526437_0 and 5526802) reached roughly 6.3 GB of
resident memory and then consumed FIVE MILLISECONDS of CPU across their whole wall clock before
Slurm killed them. Nothing in the log said where they were, because this script printed nothing
between its first line and its last. ``faulthandler.dump_traceback_later`` now writes every
thread's stack every half hour whatever happens, so the next hang names its own line instead of
leaving an accounting record to be guessed at.

Usage, which is three commands and not one:

    # one shard of a Slurm array
    run_matched_floor.py --untrained DIR --pixels PX --commit HASH --out DIR/full.json \
        --shard "$SLURM_ARRAY_TASK_ID" --shard-size 10
    # or an explicit range, which is what a single-pair rerun uses
    run_matched_floor.py ... --pairs 37:38
    # and, once every index exists, the result itself
    run_matched_floor.py --untrained DIR --commit HASH --out DIR/full.json --assemble
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from representation_analysis.config import Config, check_cache
from representation_analysis.inputs import FrameSource
from representation_analysis.experiments.agreement.matched_floor import MatchedFloor
from representation_analysis.measures import Resampler
from representation_analysis.measures import ReleaseSpace

#: Keys a shard header must agree on with every other shard of the same result. Host is NOT among
#: them: the array lands wherever the scheduler puts it, and the port is bit-exact across these
#: nodes. Anything that could change a number is, including the package versions, because a shard
#: run under a different numpy is not a shard of the same measurement.
MUST_AGREE = ("replicate", "commit", "ignore_resolution", "n_rows", "cache_digests",
              "architecture_groups", "untrained_available", "pixel_baseline", "packages")


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def slurm_identity() -> dict:
    """The scheduler's own names for this process, so a log line can be traced to an accounting
    record without a timestamp match."""
    return {key: os.environ.get(key, "") for key in
            ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NAME",
             "SLURM_JOB_NODELIST")}


def partial_path(out: Path, low: int, high: int, total: int) -> Path:
    """Where this shard appends.

    One file per shard, not one file shared by the array. The instruction was a single
    ``full.partial.jsonl`` and this deviates from it on purpose: twelve tasks appending to one
    file on BeeGFS is not a safe write. O_APPEND atomicity for records of this size is a local
    filesystem property, not a parallel one, and a torn line is a corrupted pair that no digest
    downstream would catch because the file is built to be read line by line. The assembler globs
    them back together and the whole-range run still writes exactly ``full.partial.jsonl``.
    """
    if (low, high) == (0, total):
        return out.with_suffix(".partial.jsonl")
    return out.with_suffix(".partial.%03d-%03d.jsonl" % (low, high))


def read_partial(path: Path) -> tuple[dict, dict]:
    """``(header, {index: record})`` from a partial file, or ``({}, {})`` if there is none.

    A truncated final line is tolerated and reported, because that is what a job killed mid-write
    leaves behind and refusing to resume from it would throw away the pairs before it. Anything
    else malformed is not tolerated: it means something other than this writer touched the file.
    """
    if not path.exists() or path.stat().st_size == 0:
        return {}, {}
    header, records = {}, {}
    lines = path.read_text().splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            document = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):
                print("resume: %s ends in a torn line, ignoring it (a kill mid-write)" % path.name,
                      flush=True)
                continue
            raise SystemExit("FATAL %s line %d is not JSON, and it is not the last line. Move the "
                             "file aside rather than letting a run append to it." % (path, number))
        if document.get("record") == "shard":
            header = document
        elif document.get("record") == "pair":
            records[int(document["index"])] = document
        else:
            raise SystemExit("FATAL %s line %d is neither a shard header nor a pair record."
                             % (path, number))
    return header, records


def header_disagreement(existing: dict, current: dict) -> list:
    """Which ``MUST_AGREE`` keys differ between an existing partial and the run about to append."""
    return [key for key in MUST_AGREE if existing.get(key) != current.get(key)]


def assemble(args, config: Config) -> int:
    """Build the result from every partial beside ``--out``, or refuse and say why.

    Runs no measurement and loads no cohort: it reads the shards' own headers. That is what makes
    it cheap enough to be a separate job, and it is also why the agreement check across headers
    matters so much here. Nothing else would notice twelve shards that were not shards of the
    same thing.
    """
    out = Path(args.out)
    found = sorted(out.parent.glob(out.stem + ".partial*.jsonl"))
    if not found:
        raise SystemExit("FATAL no partial files beside %s. Nothing to assemble." % out)

    floor = MatchedFloor(config, ignore_resolution=args.ignore_resolution)
    assigned = floor.assign()
    total = len(assigned)

    headers, records, origin = [], {}, {}
    duplicates = []
    for path in found:
        header, got = read_partial(path)
        if not header:
            raise SystemExit("FATAL %s has no shard header." % path)
        headers.append((path, header))
        for index, document in got.items():
            if index in records:
                duplicates.append((index, origin[index].name, path.name))
                continue
            records[index] = document["data"]
            origin[index] = path

    first_path, first = headers[0]
    for path, header in headers[1:]:
        differ = header_disagreement(first, header)
        if differ:
            raise SystemExit(
                "FATAL %s and %s are not shards of the same measurement; they disagree on %s. "
                "Refusing to assemble: a result stitched from two different runs would carry one "
                "commit in its provenance and numbers from both."
                % (first_path.name, path.name, ", ".join(differ)))

    missing = [index for index in range(total) if index not in records]
    if missing or duplicates:
        for index, left, right in duplicates:
            print("duplicate: pair index %d written by both %s and %s" % (index, left, right))
        if missing:
            print("missing: %d of %d indices, %s"
                  % (len(missing), total,
                     ", ".join(str(i) for i in missing[:20]) + (" ..." if len(missing) > 20 else "")))
        raise SystemExit("FATAL refusing to write %s: %d missing, %d duplicated. Rerun the shards "
                         "that own the missing indices; a mean over the pairs that happen to "
                         "exist is a different quantity, not a partial one." % (out, len(missing),
                                                                                len(duplicates)))

    # The index is the shard's claim about WHICH pair it measured. Check it against the assignment
    # rather than trusting it: a record filed under the wrong index would put one pair's numbers
    # under another pair's name, and every arm downstream would still look perfectly plausible.
    for index, row in enumerate(assigned):
        expected = "%s|%s" % (row.left, row.right)
        if records[index].get("pair") != expected:
            raise SystemExit("FATAL index %d holds pair %r but this assignment has %r there. The "
                             "partials were produced by a different architecture table."
                             % (index, records[index].get("pair"), expected))

    pairs = [records[index] for index in range(total)]
    measured = [r for r in pairs if r.get("status") == "measured"]
    report = {
        "ignore_resolution": first["ignore_resolution"],
        "architecture_groups": first["architecture_groups"],
        "untrained_available": first["untrained_available"],
        "n_rows": first["n_rows"],
        "pairs": pairs,
        "replicate": first["replicate"],
        "commit": first["commit"],
        "machine": first["machine"],
        "provenance": first["provenance"],
        "cohort": first["cohort"],
        "condition": first["condition"],
        "cache_digests": first["cache_digests"],
        "resampling": first["resampling"],
        "pixel_baseline": first["pixel_baseline"],
        # What a monolithic run could not have carried, and a sharded one must: which process
        # measured which pairs, on which host, when. The provenance above is the first shard's;
        # this is the rest of them.
        "shards": [{"pairs": header["pairs"], "host": header["host"],
                    "started": header["started"], "slurm": header["slurm"],
                    "file": path.name,
                    "n_records": sum(1 for i in records if origin[i] == path)}
                   for path, header in headers],
        "assembled": {"host": socket.gethostname(), "at": now(),
                      "n_shards": len(headers), "n_pairs": len(pairs),
                      "slurm": slurm_identity()},
    }
    report["summary"] = ({} if first["replicate"] is not None
                         else MatchedFloor.summarise(pairs))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("assembled %d pairs from %d shards (%d measured); wrote %s"
          % (len(pairs), len(headers), len(measured), out))
    for key, block in sorted(report["summary"].items()):
        got = block.get("quoted_interval")
        print("  %-14s n=%2d floors=%d  %+.4f %s  (widest: %s)"
              % (key, block["n_pairs"], block["n_distinct_floors"], block["point"],
                 "" if not got or got.get("ci95") is None
                 else "[%+.4f, %+.4f]" % tuple(got["ci95"]), block.get("quote")))
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--untrained", required=True, help="directory holding E_random_*.npy")
    ap.add_argument("--pixels", default=None, help="the pixel baseline .npy, for partial RSA")
    ap.add_argument("--ignore-resolution", action="store_true")
    ap.add_argument("--replicate", type=int, default=None,
                    help="compute ONE patient-jackknife replicate: delete this patient group "
                         "and recompute everything, floors included, on the rest. A full pass "
                         "over the 120 pairs costs about ELEVEN HOURS on one core (measured: job "
                         "5526803_0, 11:04:27 elapsed, 11:02:20 CPU), so the 20 replicates are a "
                         "job array rather than a loop, and each replicate is itself sharded "
                         "over pair ranges")
    ap.add_argument("--commit", default="", help="the commit this run was produced from")
    ap.add_argument("--out", required=True,
                    help="the assembled result. A measuring run does NOT write it: it appends to "
                         "the partial file beside it, and --assemble writes this path once every "
                         "index exists")
    ap.add_argument("--pairs", default=None, metavar="LO:HI",
                    help="half-open pair index range over the assignment's fixed order")
    ap.add_argument("--shard", type=int, default=None,
                    help="array task index; with --shard-size it names the pair range")
    ap.add_argument("--shard-size", type=int, default=10,
                    help="pairs per array task (default 10, about an hour of work)")
    ap.add_argument("--assemble", action="store_true",
                    help="write --out from the partials beside it and measure nothing")
    ap.add_argument("--watchdog", type=int, default=1800,
                    help="seconds between stack dumps to stderr; 0 disables (default 1800)")
    args = ap.parse_args()

    # Before anything that can block. Two jobs have already died holding 6.3 GB and no CPU with
    # nothing in the log, and the load phase below is one of the two places that could happen.
    if args.watchdog > 0:
        faulthandler.enable()
        faulthandler.dump_traceback_later(args.watchdog, repeat=True)

    config = Config()
    config.apply_threads()

    floor = MatchedFloor(config, ignore_resolution=args.ignore_resolution)
    assigned = floor.assign()
    total = len(assigned)

    if args.pairs and args.shard is not None:
        raise SystemExit("FATAL --pairs and --shard both name a range. Pass one.")
    if args.pairs:
        text = args.pairs.replace("-", ":")
        low, _, high = text.partition(":")
        low, high = int(low), int(high or total)
    elif args.shard is not None:
        low = args.shard * args.shard_size
        high = min(total, low + args.shard_size)
        if low >= total:
            raise SystemExit("FATAL shard %d of size %d starts at pair %d, past the %d that "
                             "exist. The array is larger than the work." % (args.shard,
                                                                            args.shard_size, low,
                                                                            total))
    else:
        low, high = 0, total
    low, high = max(0, low), min(total, high)

    started = now()
    print("start   %s  host %s  pid %d" % (started, socket.gethostname(), os.getpid()), flush=True)
    print("pairs   [%d, %d) of %d%s" % (low, high, total,
                                        "" if args.replicate is None
                                        else "   replicate %d" % args.replicate), flush=True)
    print("slurm   %s" % json.dumps(slurm_identity()), flush=True)
    print("argv    %s" % " ".join(sys.argv), flush=True)
    if args.watchdog > 0:
        print("watchdog every %ds: a stack below with no 'pair' line after it is a hang, and the "
              "top frame is where." % args.watchdog, flush=True)

    if args.assemble:
        raise SystemExit(assemble(args, config))

    clock = time.monotonic()
    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    digest = check_cache(cache)

    space = ReleaseSpace(config)
    spaces, digests = {}, {"FETAL_PLANES": digest}
    for path in sorted(cache.glob("E_*.npy")):
        name = path.name[2:-4]
        spaces[name] = space.load(cache, name, keep=cohort.keep).whitened

    untrained = Path(args.untrained)
    # BOTH naming conventions, because the directory now holds both. The October caches are
    # E_resnet50_s0.npy and the minimal build writes E_random_SAM_s0.npy. The previous
    # `glob("E_random_*") or glob("E_*")` silently dropped all six October caches the moment the
    # first E_random_* file appeared, which would have halved the floor coverage with no error:
    # `or` only falls through on an EMPTY first glob.
    for path in sorted(set(untrained.glob("E_*.npy"))):
        name = path.name[2:-4]
        if not name.startswith("random"):
            name = "random_" + name
        block = np.load(path)
        spaces[name] = space.build(name, block[cohort.keep] if len(block) == cohort.n_stored
                                   else block).whitened

    pixel = None
    if args.pixels and Path(args.pixels).exists():
        block = np.load(args.pixels)
        pixel = space.build("pixels", block[cohort.keep] if len(block) == cohort.n_stored
                            else block).whitened
    print("loaded  %d spaces in %.1f s" % (len(spaces), time.monotonic() - clock), flush=True)

    resampler = Resampler(config.probes.jackknife_groups, config.probes.seed)
    rows = None
    if args.replicate is not None:
        keeps = list(resampler.leave_one_group_out(cohort.patient))
        if not 0 <= args.replicate < len(keeps):
            raise SystemExit("replicate %d is outside 0..%d" % (args.replicate, len(keeps) - 1))
        rows = keeps[args.replicate]

    n_rows = int(len(rows)) if rows is not None else int(len(cohort.cells))
    # Once: it imports every optional loader to read a version off it, and the header carries the
    # package block separately only so MUST_AGREE can compare it without walking the whole tree.
    provenance = config.provenance()
    header = {
        "record": "shard", "pairs": [low, high], "total": total,
        "replicate": args.replicate, "commit": args.commit,
        "ignore_resolution": args.ignore_resolution,
        "n_rows": n_rows, "cache_digests": digests,
        "architecture_groups": floor.groups(),
        "untrained_available": floor.untrained_by_architecture(),
        "cohort": cohort.envelope(), "condition": "no-text",
        "resampling": {"groups": config.probes.jackknife_groups, "seed": config.probes.seed,
                       "estimator": ("one deleted patient group, floors recomputed"
                                     if args.replicate is not None
                                     else "full sample; see the summary")},
        "pixel_baseline": args.pixels or "absent, partial RSA omitted",
        "machine": config.machine(), "provenance": provenance,
        "packages": provenance.get("packages"),
        "host": socket.gethostname(), "started": started, "slurm": slurm_identity(),
        "argv": sys.argv,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(out, low, high, total)
    existing_header, done = read_partial(partial)
    if existing_header:
        differ = header_disagreement(existing_header, header)
        if differ:
            raise SystemExit(
                "FATAL %s was written by a run that disagrees with this one on %s. Move it to "
                "superseded/ rather than appending: the file would then hold two measurements "
                "under one name and the assembler could not tell them apart."
                % (partial, ", ".join(differ)))
        print("resume  %d of %d pairs already in %s" % (len(done), high - low, partial.name),
              flush=True)

    handle = partial.open("a", encoding="utf-8")
    if not existing_header:
        handle.write(json.dumps(header) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    measured_now = [0]
    pair_clock = [time.monotonic()]

    def on_record(index: int, record: dict) -> None:
        """Write the pair before measuring the next one, and say so in one line.

        fsync per pair, not per shard. The cost is a few milliseconds against about five minutes
        of measurement, and without it a killed job's last writes are in a page cache the node is
        about to forget, which is the same loss this whole design exists to stop.
        """
        handle.write(json.dumps({"record": "pair", "index": index, "pair": record.get("pair"),
                                 "measured_at": now(), "data": record}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        measured_now[0] += 1
        spent = time.monotonic() - pair_clock[0]
        pair_clock[0] = time.monotonic()
        left = (high - low) - len(done) - measured_now[0]
        print("pair    %3d  %-34s %7.1f s  %s  (%d left, about %.1f h)"
              % (index, record.get("pair", "?"), spent, record.get("status", "?"), left,
                 left * spent / 3600.0), flush=True)

    report = floor.measure(spaces, cohort.cells, cohort.categories, cohort.patient, pixel,
                           rows=rows, pairs=(low, high), skip=set(done), on_record=on_record)
    handle.close()

    measured = [r for r in report["pairs"] if r.get("status") == "measured"]
    print("\nshard   [%d, %d) done in %.2f h: %d measured now, %d resumed, %d in %s"
          % (low, high, (time.monotonic() - clock) / 3600.0, len(measured), len(done),
             len(done) + measured_now[0], partial.name), flush=True)
    print("next    %s --assemble, once every index of 0..%d exists beside %s"
          % (Path(sys.argv[0]).name, total - 1, out.name), flush=True)


if __name__ == "__main__":
    main()
