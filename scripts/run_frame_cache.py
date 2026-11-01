#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Build the no-text frame cache once, and prove a cached frame equals the uncached one.

The cache only earns its place if reading it is the same as doing the work. So after building, a
sample of frames is masked again through the live code path and compared with what the cache
holds, byte for byte. Not a tolerance: the cache stores the same ``uint8`` array the masking
produced, so anything other than exact equality means the cache is not what it claims and every
embedding read from it would be quietly wrong.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--directory", required=True)
    ap.add_argument("--verify", type=int, default=40, help="frames re-masked and compared")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default="checks/reports/frame_cache.json")
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames import frame_cache

    config = Config()
    repository = config.require_clean_source()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        every = np.array([str(p) for p in stored["path"]])[cohort.keep]
    rows = np.load(args.rows)
    paths = [str(every[int(row)]) for row in rows.tolist()]
    local = config.paths.local_frames(paths)
    local_paths = [str(local[path]) for path in paths]

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")

    print("building %d masked frames into %s" % (len(paths), args.directory), flush=True)
    manifest = frame_cache.build(args.directory, paths, local_paths, source, store, index_of)

    # Does reading equal doing? Re-mask a sample through the live path and compare exactly.
    reader = frame_cache.CachedFrames(args.directory, paths, verify=True)
    sample = np.random.default_rng(0).choice(len(paths), min(args.verify, len(paths)),
                                             replace=False)
    mismatched = []
    for index in sample.tolist():
        fresh = np.asarray(source.frame(local_paths[index], store, index_of, key=paths[index]),
                           dtype=np.uint8)
        cached = reader.frame(paths[index]).astype(np.uint8)
        if not np.array_equal(fresh, cached):
            mismatched.append(Path(paths[index]).name)
    total_bytes = sum(entry["bytes"] for entry in manifest["entries"].values())
    report = {"design": __doc__, "commit": args.commit, "repository": repository,
              "provenance": config.provenance(), "directory": str(args.directory),
              "n_frames": manifest["n_frames"], "bytes": total_bytes,
              "gigabytes": round(total_bytes / 1e9, 2),
              "verified_frames": int(len(sample)), "mismatched": mismatched,
              "md5_checked": True}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("%d frames, %.2f GB; md5 verified for every frame this run needs"
          % (manifest["n_frames"], total_bytes / 1e9), flush=True)
    print("re-masked %d frames through the live path: %s"
          % (len(sample), "all byte-identical" if not mismatched
             else "%d MISMATCHED %s" % (len(mismatched), mismatched[:3])), flush=True)
    print("wrote %s" % out, flush=True)
    if mismatched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
