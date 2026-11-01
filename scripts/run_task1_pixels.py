#!/usr/bin/env python
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The pixel baseline for each Task 1 arm: 32x32 greyscale of the frame the encoder saw.

Side 32 and greyscale, because that is what the release uses -- `scripts/run_pixel_convergence.py`
declares `SIDE = 32` and `run_rsa_pixels.py` defaults to it, and `pixels.pixel_matrices` converts
with `.convert("L")` then `Image.BILINEAR`. A different side is a different baseline, not a
tidier one.

The crop is NOT reimplemented. Each frame goes through `Controls.prepared` -- the same call the
extraction makes, reading the same `CachedFrames` -- and only then is it greyscaled and resized.
So the `head_window` pixel baseline is the 32x32 of the head crop, and `outside_window`'s is the
32x32 of the outside crop, which is the only version of the baseline that floors those arms.
Resizing the whole frame and calling it a crop baseline would make the floor far too strong.

Writes one .npy per arm beside a provenance file, in the same layout the encoder caches use, so
`run_task1_probes.py --encoders pixels` reads it with no special case.

Stamp: each provenance record carries ``checks/stamp.py``'s ``stamp(require_clean=True)``. It is
taken ONCE, before the first ``np.save``, and the same stamp is written beside every arm. Both
halves of that are deliberate -- see ``main``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checks"))
from stamp import stamp  # noqa: E402

ROWFILE = {"none": "block_m_rows_mask_bearing.npy",
           "head_window": "block_m_rows_both_windows.npy",
           "outside_window": "block_m_rows_both_windows.npy"}
SIDE = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--frame-cache", required=True)
    ap.add_argument("--cache-root", default="data")
    ap.add_argument("--rows", default=None,
                    help="override the arm's row file; used to put every arm on the 2,563 "
                         "shared rows when the floor has to match the untrained arms")
    ap.add_argument("--arms", default="none,head_window,outside_window")
    ap.add_argument("--side", type=int, default=SIDE)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--commit", default="",
                    help="caller-asserted commit, recorded as-is for schema continuity. The "
                         "measured one is stamp.repository.commit; prefer it when they disagree")
    a = ap.parse_args()

    # Taken here -- before the heavy imports, before the first ``np.save`` -- and not beside the
    # provenance write it ends up in. ``require_clean=True`` raises, and an array written before
    # the raise is an array with no provenance: precisely the state that put
    # ``caches/superseded/2026-10-27_no_provenance_native_geometry_failed`` into custody, where
    # ``np.save`` had already run when provenance assembly failed. Refusing before anything is
    # written is the only ordering in which a refusal costs nothing.
    #
    # One stamp for every arm rather than one per write, which is the opposite of
    # ``run_task1_probes.py``'s choice and for the same reason: that script re-takes its stamp on
    # every write so a long run leaves a readable partial JSON, and it writes nothing but that
    # JSON. This one writes arrays. A re-taken stamp could refuse midway through the arm loop and
    # orphan an already-saved array, so ``written_at`` here describes the start of the run.
    stamped = stamp(require_clean=True)

    from PIL import Image

    from representation_analysis.config import Config
    from representation_analysis.experiments.frames.controls import Controls
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames import head_windows
    from representation_analysis.experiments.frames.detector_masks import masking_transform
    from representation_analysis.experiments.frames.frame_cache import CachedFrames

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    labels_path = config.paths.data / "fp_emb" / "fp_labels.npz"
    cohort = source.cohort("FETAL_PLANES", labels_path=labels_path)
    frames_npz = config.paths.cohort_cache("FETAL_PLANES") / "frames.npz"
    with np.load(frames_npz, allow_pickle=True) as stored:
        all_paths = [str(p) for p in np.array([str(q) for q in stored["path"]])[cohort.keep]]

    store = source.masks(Path(a.masks), "FETAL_PLANES")
    index_of = source.frame_index(a.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")
    controls = Controls(config, a.controls)

    for arm in [x for x in a.arms.split(",") if x]:
        rows_path = a.rows or os.path.join(a.cache_root, "masks", ROWFILE[arm])
        rows = np.load(rows_path)
        paths = [all_paths[int(r)] for r in rows]
        local = config.paths.local_frames(paths)
        local_paths = [str(local[p]) for p in paths]
        cached = CachedFrames(a.frame_cache, paths)
        if arm in ("head_window", "outside_window"):
            crops = head_windows.load_crops(a.crops, rows, head_windows.CHOSEN_SIDE, (661, 959))
            controls.attach_windows(crops, rows)

        out = np.zeros((len(rows), a.side * a.side), dtype=np.float32)
        for position in range(len(rows)):
            image = controls.prepared(position, local_paths[position], arm, masked,
                                      fill=0.0, key=paths[position], frames=cached)
            grey = image.convert("L").resize((a.side, a.side), Image.BILINEAR)
            out[position] = np.asarray(grey, dtype=np.float32).reshape(-1) / 255.0

        dst = os.path.join(a.out_root, "fetal_planes_brain", arm, "E_pixels.npy")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.save(dst, out)
        record = {
            "space": "pixels",
            "condition": arm,
            "n_frames": int(out.shape[0]),
            "n_rows": int(out.shape[0]),
            "width": int(out.shape[1]),
            "side": int(a.side),
            "colour": "greyscale, PIL convert('L'), BILINEAR resize, /255",
            "source": ("Controls.prepared under this condition, the same call the encoder "
                       "extraction makes, from the frame cache"),
            "rows": rows_path,
            "row_order_key": "frames.npz path order, restricted by the cohort keep mask and by rows",
            "commit": a.commit,
            "frame_cache": a.frame_cache,
            "crops": a.crops if arm != "none" else None,
            "provenance": config.provenance(),
            # Last, so the record's existing key order is untouched and a stamped provenance file
            # diffs against an unstamped one without the ordering itself showing as a difference.
            #
            # ``commit`` above and ``stamp.repository.commit`` here can disagree, and when they do
            # the stamp is the one to believe: ``--commit`` is a string the caller passes in, which
            # is the same kind of claim that made the 28 October probe reports unplaceable. It is
            # kept, unchanged, only so the schema does not move under readers of the earlier files.
            "stamp": stamped,
        }
        with open(dst[:-4] + ".provenance.json", "w") as fh:
            json.dump(record, fh, indent=1, default=str)
        md5 = hashlib.md5(open(dst, "rb").read()).hexdigest()
        print("%-15s rows=%d width=%d  md5=%s  -> %s"
              % (arm, out.shape[0], out.shape[1], md5, dst), flush=True)

    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
