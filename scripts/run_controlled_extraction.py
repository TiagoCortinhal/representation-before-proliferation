#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Re-embed the cohort under one control condition. GPU. Argument parsing and I/O only.

One space, one condition, one run, so each arm lands as a cache a downstream analysis reads
rather than a transformation it repeats. The pair to quote is always ``b_square`` minus
``b_reference``, and the reference for every controlled comparison is the ``none`` cache produced
by this same script in the same campaign, never a previously shipped cache: the 4 October DINOv2
caches were built with an unrecorded timm version, and the two patch-14 models differ from
timm 1.0.30 by about 1e-3 relative through positional-embedding interpolation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.experiments.frames.controls import EXTRACTED_CONDITIONS, Controls
from representation_analysis.inputs import FrameSource
from representation_analysis.encoders import registry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--space", required=True,
                    help="an encoder name, or random_<model>_s<seed> for a control network")
    ap.add_argument("--condition", required=True, choices=list(EXTRACTED_CONDITIONS))
    ap.add_argument("--controls", required=True, help="the controls root (grids, donors)")
    ap.add_argument("--masks", required=True, help="the mask shard root")
    ap.add_argument("--listing", required=True,
                    help="the frame listing JSON the mask build wrote, which carries the index "
                         "each shard is keyed by")
    ap.add_argument("--frames", default=None, help="frames.npz; defaults to the cohort cache")
    ap.add_argument("--fill", type=float, default=None,
                    help="the shared in-cone fill; computed over the cohort when omitted. Pass "
                         "the value the campaign's first run printed so every arm fills alike")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--frame-cache", default=None,
                    help="directory of no-text masked frames; read when present")
    ap.add_argument("--crops", default=None,
                    help="npz of placed window crops; written if absent, read if present")
    ap.add_argument("--annotations", default=None,
                    help="Large-Scale_Fetal_Head_Biometry root; the window conditions need it")
    ap.add_argument("--rows", default=None,
                    help="npy of cohort rows to restrict to, e.g. the brain subset")
    ap.add_argument("--commit", default="", help="the commit this run was produced from")
    ap.add_argument("--out", required=True, help="destination .npy; provenance sits beside it")
    args = ap.parse_args()

    config = Config()
    # Before anything is read or written: a result from uncommitted code cannot be reproduced
    # from the hash it records.
    repository = config.require_clean_source()
    print("tree %s on %s at %s, source clean"
          % (repository["worktree"], repository["branch"], str(repository["commit"])[:12]),
          flush=True)
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    frames = Path(args.frames) if args.frames else (
        config.paths.cohort_cache("FETAL_PLANES") / "frames.npz")
    with np.load(frames, allow_pickle=True) as stored:
        paths = [str(p) for p in np.array([str(q) for q in stored["path"]])[cohort.keep]]

    # A row subset keeps the cohort's own row numbers, which the cached cone and text grids, the
    # donor file and the window placement are all indexed by. Renumbering here would make the
    # subset self-consistent and wrong against every one of them.
    rows = np.arange(len(paths)) if args.rows is None else np.load(args.rows)
    paths = [paths[int(row)] for row in rows]

    # The frame list records absolute paths on the machine the cohort was built on. Read the bytes
    # where this machine keeps them, keep the stored path as each frame's identity for the mask
    # store. local_frames proves the basenames are unique on both sides before relying on them.
    local = config.paths.local_frames(paths)
    local_paths = [str(local[path]) for path in paths]

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    controls = Controls(config, args.controls)
    if args.condition in ("head_window", "outside_window"):
        from representation_analysis.experiments.frames.head_masks import HeadMasks
        from representation_analysis.experiments.frames import head_windows
        from representation_analysis.experiments.frames.head_windows import HeadWindows

        if not args.annotations and not (args.crops and Path(args.crops).exists()):
            raise SystemExit("%s needs --annotations to place its crops, or --crops pointing at "
                             "a cache already built" % args.condition)
        side = head_windows.CHOSEN_SIDE
        grid = (661, 959)
        # Placement is deterministic and identical for every encoder, and enumerating admissible
        # outside-window positions over 2,563 frames takes about eleven minutes -- twenty times a
        # fast encoder's GPU time, and otherwise paid once per encoder per condition. Cached.
        if args.crops and Path(args.crops).exists():
            crops = head_windows.load_crops(args.crops, rows, side, grid)
            print("crops read from %s" % args.crops, flush=True)
        else:
            heads = HeadMasks(config, args.annotations)
            row_of_name = {Path(p).stem: int(r) for p, r in zip(paths, rows)}
            found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
            cones, texts = controls.grids()
            windows = HeadWindows(heads.masks_on_grid(found, rows), cones, texts, side=side)
            crops = windows.place_all(rows)
            if args.crops:
                Path(args.crops).parent.mkdir(parents=True, exist_ok=True)
                head_windows.save_crops(args.crops, crops, rows, side, grid)
                print("crops written to %s" % args.crops, flush=True)
        controls.attach_windows(crops, rows)
        unplaced = [int(r) for r in rows if not crops[args.condition][int(r)].placed]
        if unplaced:
            raise SystemExit(
                "%d of %d rows have no %s, so this cache would not be the condition it claims. "
                "Restrict --rows to the placed set first; checks/check_head_windows.py reports "
                "the drop per scanner. First unplaced rows: %s"
                % (len(unplaced), len(rows), args.condition, unplaced[:5]))

    frames_cache = None
    if args.frame_cache:
        from representation_analysis.experiments.frames.frame_cache import CachedFrames

        frames_cache = CachedFrames(args.frame_cache, paths)
        print("frame cache: %d masked frames from %s" % (len(frames_cache), args.frame_cache),
              flush=True)

    # `rows` is handed down so an encoder whose embedding is not a function of the image alone can
    # key itself to the row rather than to its index within the batch. Only SD-DIFT is affected.
    features, record = controls.extract(args.space, args.condition, paths, store, index_of,
                                        fill=args.fill, device=args.device, batch=args.batch,
                                        local_paths=local_paths, frames=frames_cache,
                                        rows=rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, features)
    record["commit"] = args.commit
    record["frames"] = str(frames)
    record["row_order_key"] = ("frames.npz path order, restricted by the cohort keep mask"
                               + ("" if args.rows is None else " and by --rows"))
    record["rows"] = None if args.rows is None else str(args.rows)
    record["n_rows"] = int(len(paths))
    record["listing"] = str(args.listing)
    # Both arguments must be on the SAME row set as `paths`. The scanner array is built over the
    # whole cohort, so with --rows it has to be restricted by the same rows; indexing a 12,058-long
    # array against a 2,677-long path list is how this first went wrong. The frames are opened
    # locally for the same reason the extraction does.
    scanner = np.array([cohort.machine_names[m] for m in cohort.machine])[rows]
    record["native_geometry"] = controls.native_geometry(
        local_paths, scanner, controls._encoder_spec(args.space, registry))
    out.with_suffix(".provenance.json").write_text(json.dumps(record, indent=1, default=str))
    print("wrote %s  %s under %s" % (out, features.shape, args.condition))
    print("  shared fill %.4f" % record["shared_fill_constant"])


if __name__ == "__main__":
    main()
