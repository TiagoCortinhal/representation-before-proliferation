#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Do the embeddings this code produces still match the shipped caches, row for row?

The check `equivalence_encoders.py` cannot answer. That one compares registry records and builds
two RANDOMLY INITIALISED timm models on synthetic tensors; it touches no pretrained loader, no
real frame and no cache. So after a config restore it can pass while every published embedding
has moved, and nothing in the suite would notice.

This check re-embeds a small fixed set of real frames with the CURRENT code and config and
compares the result against the cache the paper's numbers were computed from. Per encoder it
reports the maximum absolute difference, the minimum per-row cosine, and how many rows differ at
all. Anything non-zero is a defect to explain, not a tolerance to widen: the caches are float16
and the comparison is against the same frames in the same order, so the only correct answer is
exact equality.

**The shipped cache records no frame list, so alignment is PROVEN, not assumed.** There is no
frames.npz beside the published E_<encoder>.npy files: the release-era `fp_embed.py` built its
rows from `df["path"].tolist()` and saved only `fp_labels.npz`. Row i of a published cache is
therefore identified by nothing the cache itself carries. This check resolves the order with
`cohort.cache_order()` -- raw CSV order, which is what that script used, where `load()` sorts by
image name and agrees with it on only 32.4% of 12,400 positions -- and then VERIFIES the choice
against the shipped labels: for every sampled row, the machine and operator the cohort assigns
that frame must equal the codes `fp_labels.npz` stores at that row. If they disagree the check
refuses and reports UNALIGNED, because a difference measured across two different frame sets is
not a finding about the port.

**The embedding path is theirs, not a reimplementation.** Rows come from
`EmbeddingCache.write_vectors` into a throwaway directory: same loader, same per-encoder batch
size, same PIL conversion, same float16 cast. A check that re-implemented the preprocessing would
be testing the check.

**SD-DIFT cannot be compared against this cache at all, and is skipped by name.** It re-seeds
one noise stream per call, so its row is a function of the image AND of the image's index within
its batch. The shipped cache was written by `fp_embed.py` in batches of **64**; the registry pins
SD-DIFT to **16**. No sample of rows re-embedded through the current code path can reproduce the
batch composition the published rows were produced under, so any number printed for SD-DIFT would
measure the batch size rather than the port.

Rows are a strided sample: 32 indices spread evenly over the cache, which crosses scanners,
patients and planes rather than clustering inside one acquisition. The exact indices are printed
and stored in the report.

A skipped encoder is reported as skipped with its reason, never as a pass.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

from representation_analysis.config import paths as repo_paths
from representation_analysis.cohorts import COHORTS
from representation_analysis.config import Config
from representation_analysis.inputs import EmbeddingCache
from representation_analysis.encoders import registry
from representation_analysis.encoders import PAPER_ENCODERS

#: The three the paper's prose names as applying a normalisation other than the model's own
#: published one. They are reported separately because the restore that prompted this check is
#: what re-declared them, so they are the rows a reader will look for first.
MISMATCH_MODELS = ("Sup-ViT-B", "RAD-DINO", "MedSAM")

def gating_variables(spec) -> list:
    """The environment variables this encoder cannot be built without.

    Read from the registry entry's own ``weights_env`` / ``code_env`` options rather than from a
    table in this file. A hardcoded list would drift from the registry silently, and the drift
    would show up as an encoder reported SKIPPED for a variable it no longer uses -- or worse, as
    one attempted without the variable it does.
    """
    options = getattr(spec, "options", {}) or {}
    return [options[key] for key in ("weights_env", "code_env") if options.get(key)]


#: Why SD-DIFT is excluded by name rather than measured. See the module docstring.
SD_DIFT_REASON = ("batch composition is unreproducible: the shipped cache was written at batch 64 "
                  "by the release-era fp_embed.py and the registry pins SD-DIFT to 16, so any "
                  "difference would measure the batch size rather than the port")


def resolve_frames(cohort_name: str, labels_path: Path, rows: list, root=None) -> tuple:
    """Frame paths in cache row order, with the alignment proven against the shipped labels.

    Returns ``(paths, proof)``. ``proof`` records what was compared; a mismatch raises.
    """
    cohort = COHORTS[cohort_name](Path(root) if root else repo_paths.cohort_root(cohort_name))
    frames = cohort.cache_order()
    labels = np.load(labels_path, allow_pickle=False)
    proof = {"labels": str(labels_path), "n_frames_cohort": len(frames.paths),
             "n_rows_labels": int(len(labels["machine"])), "checked_rows": rows,
             "compared": [], "mismatches": []}
    if len(frames.paths) != len(labels["machine"]):
        raise SystemExit("UNALIGNED: cache_order() yields %d frames and fp_labels.npz holds %d "
                         "rows. These are not the same frame set."
                         % (len(frames.paths), len(labels["machine"])))
    for field, names_key, values in (("machine", "mach_names", frames.machine),
                                     ("operator", "op_names", frames.operator)):
        if values is None or names_key not in labels.files:
            continue
        names = [str(v) for v in labels[names_key]]
        index = {name: position for position, name in enumerate(names)}
        for row in rows:
            want = int(labels[field][row])
            got = index.get(str(values[row]).strip())
            proof["compared"].append({"row": row, "field": field,
                                      "cohort": str(values[row]).strip(),
                                      "cohort_code": got, "cache_code": want})
            if got != want:
                proof["mismatches"].append(proof["compared"][-1])
    if proof["mismatches"]:
        for bad in proof["mismatches"][:8]:
            print("  UNALIGNED row %d %s: cohort %r -> %s, cache stores %s"
                  % (bad["row"], bad["field"], bad["cohort"], bad["cohort_code"],
                     bad["cache_code"]), flush=True)
        raise SystemExit("UNALIGNED: %d of %d label comparisons disagree. cache_order() is not "
                         "the order this cache was written in; refusing to report differences "
                         "measured across two different frame sets."
                         % (len(proof["mismatches"]), len(proof["compared"])))
    print("alignment proven: %d label comparisons over %d rows, 0 disagreements"
          % (len(proof["compared"]), len(rows)), flush=True)
    return np.asarray([str(p) for p in frames.paths]), proof


def strided_rows(total: int, count: int) -> list:
    """``count`` indices spread evenly over ``total``, deterministic and reported in full."""
    return sorted({int(round(i * (total - 1) / (count - 1))) for i in range(count)})


def aligned_rows(total: int, count: int, batch: int, block: int = 0) -> list:
    """One contiguous run of ``count`` rows starting at a multiple of ``batch``.

    This is the row set that can reproduce an ORIGINAL batch exactly: the release-era script
    iterated `range(0, n, 64)`, so rows 64k..64k+63 were embedded together, in that order, with
    nothing else in the batch. Re-embedding exactly those rows at batch 64 therefore puts every
    frame in the same batch, at the same position, as the shipped run did -- which is what makes
    a residual difference attributable to the device and the kernels rather than to the sampling.
    """
    start = (block * batch) % max(1, total - count + 1)
    start = (start // batch) * batch
    return list(range(start, min(start + count, total)))


def compare(shipped: np.ndarray, fresh: np.ndarray) -> dict:
    """Max absolute difference, minimum row cosine, and how many rows differ at all."""
    difference = np.abs(shipped.astype(np.float64) - fresh.astype(np.float64))
    per_row = difference.max(axis=1)
    left = shipped.astype(np.float64)
    right = fresh.astype(np.float64)
    norms = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    cosine = np.where(norms > 0, (left * right).sum(axis=1) / np.maximum(norms, 1e-300), np.nan)
    worst = int(np.argmax(per_row))
    return {"max_abs_difference": float(difference.max()),
            "min_row_cosine": float(np.nanmin(cosine)),
            "n_rows_differing": int((per_row > 0).sum()),
            "n_values_differing": int((difference > 0).sum()),
            "n_rows": int(len(shipped)),
            "width": int(shipped.shape[1]),
            "worst_row_in_sample": worst,
            "worst_row_max_abs": float(per_row[worst])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="the shipped cohort cache directory")
    ap.add_argument("--scratch", required=True, help="throwaway directory for the fresh vectors")
    ap.add_argument("--encoders", nargs="*", default=None, help="default: the 16 paper encoders")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--row-mode", default="strided", choices=("strided", "aligned"),
                    help="strided spreads the sample over the cohort; aligned takes one "
                         "contiguous run at a multiple of --batch, which is the only way to "
                         "reproduce an original batch's composition and ordering")
    ap.add_argument("--batch", type=int, default=None,
                    help="force this batch size for every encoder, overriding the registry and "
                         "the per-encoder table. The shipped cache was written at 64")
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--cohort-root", default=None,
                    help="where the cohort's images and CSV actually are. The default comes from "
                         "paths.cohort_root, which builds it under ACQAUDIT_CACHE; on this host "
                         "the Zenodo release sits outside that tree, so a job must say where")
    ap.add_argument("--labels", default=None,
                    help="the shipped label file that proves row alignment; "
                         "default <cache>/fp_labels.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--block", type=int, default=0,
                    help="which aligned block to take, for --row-mode aligned")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    pinned = Config.pin_determinism()
    print("determinism: %s" % json.dumps(pinned), flush=True)
    print("accelerator: %s" % json.dumps(Config.accelerator()), flush=True)

    cache = EmbeddingCache(Path(args.cache))
    wanted = list(args.encoders or sorted(PAPER_ENCODERS))
    specs = {}
    for name in wanted:
        try:
            specs[name] = registry.get(name)
        except Exception:
            specs[name] = None

    labels_path = Path(args.labels) if args.labels else Path(args.cache) / "fp_labels.npz"
    probe = np.load(labels_path, allow_pickle=False)
    total = int(len(probe["machine"]))
    if args.row_mode == "aligned":
        rows = aligned_rows(total, args.rows, args.batch or 64, args.block)
    else:
        rows = strided_rows(total, args.rows)
    print("cache: %s, %d rows per fp_labels.npz" % (args.cache, total), flush=True)
    print("rows: n=%d  %s" % (len(rows), rows), flush=True)
    paths, alignment = resolve_frames(args.cohort, labels_path, rows, args.cohort_root)
    alignment["cohort_root"] = str(args.cohort_root or repo_paths.cohort_root(args.cohort))

    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    results, skipped = {}, {}

    for name in wanted:
        vectors_path = cache.vectors_path(name)
        if not vectors_path.exists():
            skipped[name] = "no E_%s.npy in the shipped cache" % name
            continue
        spec = specs.get(name)
        if spec is None:
            skipped[name] = "not in the registry at this commit"
            continue
        absent = []
        for variable in gating_variables(spec):
            value = os.environ.get(variable)
            if not value:
                absent.append("%s is unset" % variable)
            elif not Path(value).exists():
                absent.append("%s points at %s, which is absent" % (variable, value))
        if absent:
            skipped[name] = "; ".join(absent)
            continue

        if name == "SD-DIFT":
            skipped[name] = SD_DIFT_REASON
            continue
        shipped = np.load(vectors_path, mmap_mode="r")[rows]
        destination = scratch / name
        destination.mkdir(parents=True, exist_ok=True)
        fresh_cache = EmbeddingCache(destination)
        run_spec = spec
        if args.batch:
            # options["batch"] is what write_vectors consults first, so replacing it is enough and
            # the registry entry itself is left untouched.
            run_spec = dataclasses.replace(
                spec, options={**(getattr(spec, "options", {}) or {}), "batch": int(args.batch)})
        try:
            fresh_cache.write_vectors(run_spec, [str(p) for p in paths[rows]], args.device)
        except Exception as why:  # a loader this environment cannot build
            skipped[name] = "%s: %s" % (type(why).__name__, str(why)[:160])
            continue
        fresh = np.load(fresh_cache.vectors_path(name))
        if fresh.shape != shipped.shape:
            skipped[name] = "shape %s fresh vs %s shipped" % (fresh.shape, shipped.shape)
            continue
        record = compare(np.asarray(shipped), fresh)
        record["row_set"] = args.row_mode
        record["batch"] = int(args.batch) if args.batch else "registry"
        record["rows"] = rows
        record["normalisation_mismatch_model"] = name in MISMATCH_MODELS
        results[name] = record
        print("  %-14s %-8s max|d| %.6g  min cos %.9f  rows differing %d of %d"
              % (name, record["row_set"], record["max_abs_difference"],
                 record["min_row_cosine"],
                 record["n_rows_differing"], record["n_rows"]), flush=True)

    identical = [n for n, r in results.items() if r["max_abs_difference"] == 0.0]
    moved = [n for n, r in results.items() if r["max_abs_difference"] != 0.0]

    print()
    print("=== per encoder, %d compared, %d skipped" % (len(results), len(skipped)))
    print("%-14s %-8s %14s %14s %10s" % ("encoder", "row set", "max|d|", "min cosine", "rows≠"))
    for name in sorted(results):
        record = results[name]
        print("%-14s %-8s %14.6g %14.9f %10d%s"
              % (name, record["row_set"], record["max_abs_difference"],
                 record["min_row_cosine"], record["n_rows_differing"],
                 "   <- normalisation-mismatch model" if record[
                     "normalisation_mismatch_model"] else ""))
    print()
    print("=== the three normalisation-mismatch models, separately")
    for name in MISMATCH_MODELS:
        if name in results:
            record = results[name]
            print("  %-14s max|d| %.6g   min cos %.9f   rows differing %d of %d"
                  % (name, record["max_abs_difference"], record["min_row_cosine"],
                     record["n_rows_differing"], record["n_rows"]))
        else:
            print("  %-14s SKIPPED: %s" % (name, skipped.get(name, "not requested")))
    if skipped:
        print()
        print("=== skipped, which is not a pass")
        for name in sorted(skipped):
            print("  %-14s %s" % (name, skipped[name]))

    payload = {"cache": str(args.cache), "n_frames_in_cache": total,
               "rows": rows, "row_mode": args.row_mode, "batch_override": args.batch,
               "alignment": alignment, "determinism": pinned,
               "accelerator": Config.accelerator(),
               "machine": config.machine(), "provenance": config.provenance(),
               "encoders": results, "skipped": skipped,
               "identical": sorted(identical), "moved": sorted(moved)}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=1, default=str))
        print("\nwrote %s" % args.out)

    print()
    if moved:
        print("REEXTRACTION_DIFFERS %s" % ", ".join(sorted(moved)))
        return 1
    if not results:
        print("REEXTRACTION_EMPTY nothing could be compared")
        return 1
    print("REEXTRACTION_IDENTICAL %d encoder(s) reproduce the shipped cache exactly"
          % len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
