#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Task 2 R1: one model's dense map on the brain rows, at its native grid. GPU. I/O only.

Rows are the 2,677 MASK-BEARING brain rows from `head_masks.py`, and the cache is keyed by
cohort path rather than by row index. That is deliberate: the 2,563 shared rows of Task 1 arrive
later from the K80, and restricting by path is safe where restricting by position is not. A row
index means nothing once a different row set is in play, and silently indexing a 2,677-row block
with 2,563 positions would misalign every row after the first difference.

An untrained counterpart is obtained through `EncoderZoo.counterpart_pair`, so the architecture
fingerprint is checked before a single frame is embedded, and the loader it uses is the same one
the check uses.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.encoders import loading, registry
from representation_analysis.encoders import EncoderZoo
from representation_analysis.experiments.frames.detector_masks import masking_transform
from representation_analysis.experiments.maps.spatial import Spatial


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="an encoder name, or --untrained with one")
    ap.add_argument("--untrained", action="store_true",
                    help="build this model's untrained counterpart instead, through "
                         "counterpart_pair, with the fingerprint checked first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", default="final", choices=("final", "third", "second"))
    ap.add_argument("--row-set", default="mask_bearing",
                    help="a LOGICAL row-set name from data/MANIFEST.json, resolved and "
                         "md5-verified. Naming a superseded set fails")
    ap.add_argument("--rows", default=None,
                    help="an explicit path, used only when it is not in the manifest. Still "
                         "md5-pinned via --rows-md5")
    ap.add_argument("--rows-md5", default=None,
                    help="required with --rows: the digest the file must have")
    ap.add_argument("--rows-root", default=None,
                    help="where the row-set files are on THIS machine; the manifest supplies "
                         "the name and the digest, this supplies the directory")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--determinism", default="off", choices=("off", "strict"),
                    help="'strict' pins cudnn.deterministic on, cudnn.benchmark off and TF32 off "
                         "for both convolutions and matmuls BEFORE any model is built, and "
                         "records the four settings in the provenance. The maps extracted before "
                         "28 October ran with 'off', which is why an A100 map and a V100S map of "
                         "the same model are not byte-identical.")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    # Before any model is built: cuDNN caches its algorithm choice per shape on first use, so
    # flipping these after a forward pass would leave the first batch on the old path.
    determinism = {"requested": "off"}
    if args.determinism == "strict":
        determinism = Config.pin_determinism()
        print("determinism: %s" % determinism, flush=True)
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        every = np.array([str(p) for p in stored["path"]])[cohort.keep]
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    from representation_analysis.config import check_pinned, row_set, row_set_record

    if args.rows:
        if not args.rows_md5:
            raise SystemExit("--rows needs --rows-md5: an unpinned row set is the one input "
                             "where a wrong file loads without complaint and misaligns every "
                             "row after the first difference")
        check_pinned(args.rows, args.rows_md5)
        rows_path, rows_record = Path(args.rows), {"file": Path(args.rows).name,
                                                   "md5": args.rows_md5,
                                                   "status": "supplied by path"}
    else:
        rows_path = row_set(args.row_set, root=args.rows_root)
        rows_record = row_set_record(args.row_set)
    rows = np.load(rows_path)
    paths = [str(p) for p in every[rows]]
    scanner = scanner_all[rows]
    print("%d rows, %s" % (len(rows), {s: int((scanner == s).sum())
                                       for s in sorted(set(scanner.tolist()))}), flush=True)

    store = source.masks(Path(args.masks), "FETAL_PLANES")
    index_of = source.frame_index(args.listing, "FETAL_PLANES")
    masked = masking_transform(store, index_of, "no-text")

    zoo = EncoderZoo(config)
    spec = registry.get(args.model)
    fingerprint = None
    if args.untrained:
        pair = zoo.counterpart_pair(args.model, seed=args.seed, device=args.device)
        fingerprint = pair["comparison"]
        if fingerprint.get("comparable") and not fingerprint.get("same_architecture"):
            raise SystemExit(
                "%s: the untrained counterpart is not the same architecture as the encoder "
                "(parameters %s, modules %s, parameter shapes %s, buffers %s). Refusing to "
                "write %s." % (args.model, fingerprint["n_parameters"],
                               fingerprint["module_classes_match"],
                               fingerprint["parameter_shapes_match"],
                               fingerprint["buffer_shapes_match"], args.out))
        loaded = pair["random"]
        spec = zoo.random_spec(args.model, seed=args.seed)
        label = "random_%s_s%d" % (args.model, args.seed)
    else:
        loaded = loading.load(spec, args.device)
        label = args.model

    spatial = Spatial(config)
    began = time.time()
    dense = spatial.dense(label, spec, loaded, paths, masked, device=args.device,
                          batch=args.batch, stage=args.stage, progress=20)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, dense.features)
    np.savez(out.with_suffix(".geometry.npz"), visible=dense.visible, rows=rows,
             paths=np.array(paths))

    record = {"provenance": config.provenance(), "determinism": determinism,
              "commit": args.commit,
              "task": "Task 2 R1 dense maps", "model": args.model, "label": label,
              "untrained": bool(args.untrained), "seed": args.seed if args.untrained else None,
              "architecture_fingerprint": fingerprint,
              "stage": args.stage, "dense": dense.describe(),
              "row_set": {"file": str(rows_path), "manifest_record": rows_record,
                          "n_rows": int(len(rows)),
                          "per_scanner": {s: int((scanner == s).sum())
                                          for s in sorted(set(scanner.tolist()))},
                          "keyed_by": "cohort path, so a later restriction to the 2,563 shared "
                                      "rows is done by path and not by position"},
              "outside_frame_content": Spatial.outside_frame_content(dense, scanner),
              "edge_check": [Spatial.check_edges(dense, row)
                             for row in (0, len(paths) // 2, len(paths) - 1)],
              "limitation": (
                  "Patch tokens have already seen the whole image, through attention in a ViT "
                  "and large receptive fields in a CNN, so a profile over these maps shows "
                  "where a signal is EXPRESSED in the token map, not where it comes from. The "
                  "causal test is the head-only control."),
              "seconds": round(time.time() - began, 1)}
    out.with_suffix(".provenance.json").write_text(json.dumps(record, indent=1, default=str))

    print("wrote %s  %s  grid %s  %s"
          % (out, dense.features.shape, dense.grid, dense.layer))
    share = record["outside_frame_content"]
    print("  outside frame content: overall %.4f; %s"
          % (share["share_outside_frame_content"],
             {k: round(v["share_outside_frame_content"], 4)
              for k, v in share["per_scanner"].items()}))
    for check in record["edge_check"]:
        print("  edge check row %d: %s" % (check["row"], {k: v for k, v in check.items()
                                                          if k not in ("model", "row")}))


if __name__ == "__main__":
    main()
