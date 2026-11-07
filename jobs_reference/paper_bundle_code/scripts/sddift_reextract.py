#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""SD-DIFT re-extraction as an N = 16 per-row-keyed ensemble. Everything built on the old cache is
provisional until this lands.

**What was wrong with the stored cache.** `dift.py` re-seeds one noise generator per CALL, so under
the default `per_batch` mode a row's features are a function of the image AND its position in its
extraction batch. The stored cache was built that way and is not reproducible: two rows that swap
places get different features. `set_row_ids()` already exists and keys the noise to the row id,
which makes a row a function of the image alone -- measured 1 Nov, reversed order became bitwise
identical, residual 0.0089 max element from batch SIZE only.

**Why an ensemble on top of per-row keying.** Per-row keying makes the features REPRODUCIBLE but
still arbitrary: one noise draw is one sample of a distribution, and nothing privileges it. Averaging
independent draws keyed by (row, draw) keeps reproducibility and shrinks the arbitrariness. Measured
decay of the spread between two independent ensembles: N=1 gives 0.169 max pair cosine, N=2 0.085,
N=4 0.047, N=8 0.035, **N=16 0.0302**, which is 0.92x the float16 quantisation the project already
accepts everywhere else. It decays as 1/sqrt(N), so reaching the 6.8e-07 determinism floor would
need N ~ 6e10 draws. N = 16 is the point where SD-DIFT's residual arbitrariness stops being its
distinguishing defect and becomes the same magnitude as everyone else's rounding -- not a floor, and
the paper must say so.

**The pooled embedding is DERIVED, not separately extracted.** `dift.py` ends
`return activation.mean(dim=(2,3))`, so the pooled row IS the spatial mean of the dense map. The
mean over draws of a spatial mean equals the spatial mean of the mean over draws -- both are linear
-- so deriving the pooled rows from the dense ensemble is exact, costs no GPU, and makes the two
caches consistent by construction instead of by coincidence. Extracting them separately would risk
the pooled and dense caches disagreeing about which ensemble they came from, which is the class of
defect this whole exercise exists to remove.

**Draws are sliced so the work parallelises and a timeout cannot lose everything.** Each task
accumulates a float32 SUM over its own draw range and writes it with the draw ids it covered. The
combine step asserts that every requested draw is present exactly once before dividing. A partial
set refuses rather than quietly averaging fewer draws than the record claims.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

DRAW_STRIDE = 1_000_003
"""Prime offset between draws, as the remedy run used: row + draw * DRAW_STRIDE keeps each draw a
deterministic function of the row while making the draws independent of one another."""


def checksum(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="")  # accepted, ignored, announced
    ap.add_argument("--cache", default="")  # accepted, ignored, announced
    ap.add_argument("--masks", required=True)
    ap.add_argument("--frame-list", required=True,
                    help="npz written by frame_lists.py: the ONLY way the frame set enters. "
                         "Carries path (for extraction), row (for analysis indexing), patient "
                         "and plane.")
    ap.add_argument("--listing", required=True)
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--draw-from", type=int, default=0)
    ap.add_argument("--draw-to", type=int, default=None,
                    help="exclusive; defaults to --draws so a single task does all of them")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--partials", required=True)
    ap.add_argument("--combine", action="store_true",
                    help="combine the partial sums into the ensemble mean and write the caches")
    ap.add_argument("--out-dense", default="")
    ap.add_argument("--out-pooled", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource

    config = Config()
    config.apply_threads()

    # The FRAME LIST is the only way the frame set enters. No cohort branch: `frame_lists.build`
    # uses a builder where the library has one and the cache's own frames.npz where it does not,
    # so HC18 -- which has no builder -- is handled by the ordinary path rather than an exception.
    import frame_lists
    spec, paths, rows, patient, plane = frame_lists.read(args.frame_list)
    n = len(paths)
    print("FRAME LIST %s" % args.frame_list, flush=True)
    print("  cohort %s | %d frames | %s | d/n at 150 = %.4f | k %d | chance %.5f"
          % (spec["cohort"], n,
             "%d patients" % spec["n_patients"] if spec.get("has_patient_grouping")
             else "NO patient grouping", spec["d_over_n_at_150"], spec["k_at_0p406pct"],
             spec["chance_at_that_k"]), flush=True)
    print("  derivation: %s" % spec["derivation"], flush=True)
    print("  cache rows %d..%d (these index E_<encoder>.npy for the analysis side)"
          % (int(rows.min()), int(rows.max())), flush=True)
    if args.labels or args.cache:
        print("  NOTE --labels/--cache were passed and are IGNORED: the frame list selects the "
              "frame set. Stated rather than silent, because an argument that no longer does "
              "what its name says is how the calibration ended up on 4,878.", flush=True)
    partials = Path(args.partials)
    partials.mkdir(parents=True, exist_ok=True)

    # ================ combine ================
    if args.combine:
        found, covered = {}, []
        for path in sorted(partials.glob("partial_*.npz")):
            with np.load(path) as store:
                ids = [int(d) for d in store["draws"]]
                for draw in ids:
                    if draw in found:
                        raise SystemExit(
                            "REFUSING: draw %d appears in more than one partial (%s and %s), so "
                            "the ensemble would weight it twice"
                            % (draw, found[draw], path.name))
                    found[draw] = path.name
                covered.append((path, ids))
        wanted = set(range(args.draws))
        if set(found) != wanted:
            raise SystemExit(
                "REFUSING: partials cover draws %s but the record would claim N = %d. Missing %s. "
                "Averaging fewer draws than the provenance states is exactly the defect this run "
                "exists to remove."
                % (sorted(found), args.draws, sorted(wanted - set(found))))
        total = None
        for path, ids in covered:
            with np.load(path) as store:
                block = np.asarray(store["sum"], dtype=np.float64)
            total = block if total is None else total + block
            print("  added %s (draws %s)" % (path.name, ids), flush=True)
            del block
            gc.collect()
        mean = total / float(args.draws)
        del total
        gc.collect()
        dense = mean.astype(np.float16)
        pooled = mean.mean(axis=(1, 2)).astype(np.float16)
        record = {"design": __doc__, "n_draws": args.draws, "n_frames": n,
                  "draw_stride": DRAW_STRIDE,
                  "dense_shape": list(dense.shape), "pooled_shape": list(pooled.shape),
                  "dense_checksum": checksum(dense), "pooled_checksum": checksum(pooled),
                  "pooled_is_derived": "spatial mean of the dense ensemble; exact because both "
                                       "the draw average and the spatial mean are linear",
                  "residual_arbitrariness_at_this_N": {
                      "max_abs_pair_cosine": 0.03023,
                      "vs_float16_audit_max": 0.92,
                      "note": "measured 1 Nov on 16 frames; N=16 matches the float16 quantisation "
                              "accepted project-wide and is NOT the determinism floor, which "
                              "would need N ~ 6e10"},
                  "provenance": config.provenance()}
        if args.out_dense:
            Path(args.out_dense).parent.mkdir(parents=True, exist_ok=True)
            np.save(args.out_dense, dense)
            print("wrote %s %s" % (args.out_dense, dense.shape))
        if args.out_pooled:
            Path(args.out_pooled).parent.mkdir(parents=True, exist_ok=True)
            np.save(args.out_pooled, pooled)
            print("wrote %s %s" % (args.out_pooled, pooled.shape))
        Path(args.out).write_text(json.dumps(record, indent=1, default=str))
        print("dense checksum %s, pooled checksum %s"
              % (record["dense_checksum"], record["pooled_checksum"]))
        print("SDDIFT_COMBINE_DONE")
        return

    # ================ extract one slice of draws ================
    import torch
    from PIL import Image

    from representation_analysis.encoders import loading, registry
    from representation_analysis.experiments.detector_masks import masking_transform

    store = source.masks(Path(args.masks))
    index_of = source.frame_index(args.listing)
    masked = masking_transform(store, index_of, "no-text")

    spec = registry.get("SD-DIFT")
    loaded = loading.load(spec, args.device)
    extractor = loaded.embed
    if not hasattr(extractor, "set_row_ids"):
        raise SystemExit("REFUSING: this SD-DIFT loader exposes no set_row_ids, so per-row keying "
                         "is unavailable and the ensemble would be keyed by batch position -- the "
                         "defect being removed")
    if not hasattr(extractor, "dense"):
        raise SystemExit("REFUSING: this SD-DIFT extractor exposes no dense(), so the dense map "
                         "cannot be read before the spatial mean")

    first, last = args.draw_from, (args.draws if args.draw_to is None else args.draw_to)
    ids = list(range(first, last))
    if not ids:
        raise SystemExit("REFUSING: empty draw range [%d, %d)" % (first, last))
    print("draws %s of N = %d, %d frames, batch %d" % (ids, args.draws, n, args.batch),
          flush=True)

    total = None
    began = time.time()
    for draw in ids:
        draw_began = time.time()
        accumulated = None
        for start in range(0, n, args.batch):
            block = paths[start:start + args.batch]
            images = [masked(Image.open(path).convert("RGB"), path) for path in block]
            # Keyed by (row, draw): a deterministic function of the row, independent across draws.
            extractor.set_row_ids([row + draw * DRAW_STRIDE
                                   for row in range(start, start + len(block))])
            with torch.no_grad():
                maps = extractor.dense(images)
            if isinstance(maps, torch.Tensor):
                maps = maps.float().cpu().numpy()
            maps = np.asarray(maps, dtype=np.float32)
            if accumulated is None:
                accumulated = np.zeros((n,) + maps.shape[1:], dtype=np.float32)
            accumulated[start:start + len(block)] = maps
            if (start // args.batch) % 100 == 0:
                print("  draw %d: %d/%d frames, %.0f s" % (draw, start + len(block), n,
                                                           time.time() - draw_began), flush=True)
            del maps
        extractor.set_row_ids(None)
        total = accumulated if total is None else total + accumulated
        print("  draw %d done in %.0f s, checksum %s"
              % (draw, time.time() - draw_began, checksum(accumulated.astype(np.float16))),
              flush=True)
        del accumulated
        gc.collect()

    out = partials / ("partial_%03d_%03d.npz" % (first, last))
    np.savez(out, sum=total, draws=np.array(ids, dtype=np.int64),
             n_frames=np.array([n]))
    print("wrote %s after %.0f s" % (out, time.time() - began))
    Path(args.out).write_text(json.dumps(
        {"design": __doc__, "draws": ids, "n_draws_total": args.draws, "n_frames": n,
         "partial": str(out), "seconds": time.time() - began,
         "provenance": config.provenance()}, indent=1, default=str))
    print("SDDIFT_SLICE_DONE")


if __name__ == "__main__":
    main()
