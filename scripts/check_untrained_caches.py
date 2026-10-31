#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is each built untrained cache actually untrained? CPU, no model is loaded.

``check_untrained.py`` answers this for the LOADER, one fixed image at a time. This answers it
for the CACHE, on the cohort's own rows, which is a different claim: a loader that is correct
today says nothing about a 12,058-row block written an hour ago by a job whose environment
nobody is now looking at. The ten builds are the first caches ever produced through the repaired
untrained path, so the first thing to ask of them is the question that the path got wrong.

Per cache, against its PRETRAINED twin on the same rows:

* **not byte-identical.** The failure being guarded against produced exactly that: SAM and
  BiomedCLIP gave byte-identical output with and without ``random_init``;
* **mean row cosine well below 1.** Byte-inequality is too weak on its own, since a loader that
  loaded weights and then perturbed them would pass it. The existing audited timm caches sit at
  0.255 (ResNet50) and -0.002 (Sup-ViT-B), so a value near 1 means the cache is the encoder;
* **finite, right shape, right row count**, because a block of NaNs is also "not identical".

Nothing here is a judgement call: the threshold is an argument and the measured value is
recorded either way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource

TWIN = {
    "SAM": "SAM", "DINOv2": "DINOv2", "DINOv2-B": "DINOv2-B", "RAD-DINO": "RAD-DINO",
    "ConvNeXt-B": "ConvNeXt-B", "FetalCLIP": "FetalCLIP", "USFM": "USFM", "MOFO": "MOFO",
    "SD-DIFT": "SD-DIFT",
}
"""Each built counterpart's pretrained twin. Identity by construction: the counterpart IS the
encoder's own architecture at random initialisation, so the twin is the encoder itself."""


def md5(path) -> str:
    state = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            state.update(block)
    return state.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--built", required=True, help="directory holding E_random_<encoder>_s<n>.npy")
    ap.add_argument("--max-cosine", type=float, default=0.5,
                    help="fail above this mean row cosine against the pretrained twin")
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")

    rows, failures = {}, []
    for path in sorted(Path(args.built).glob("E_random_*.npy")):
        stem = path.name[len("E_random_"):-len(".npy")]
        encoder, seed = stem.rsplit("_s", 1)
        twin_path = cache / ("E_%s.npy" % TWIN.get(encoder, encoder))
        record = {"cache": path.name, "encoder": encoder, "seed": int(seed),
                  "md5": md5(path), "twin": twin_path.name}

        built = np.load(path).astype(np.float64)
        record["shape"] = [int(x) for x in built.shape]
        record["finite"] = bool(np.isfinite(built).all())
        record["n_rows_matches_cohort"] = bool(built.shape[0] == cohort.n_frames)

        if not twin_path.exists():
            record["verdict"] = "no pretrained twin in the cache; cannot compare"
            failures.append(record["cache"])
            rows[path.name] = record
            continue

        twin = np.load(twin_path).astype(np.float64)
        # the twin cache is stored unfiltered; the built one is keep-filtered
        if twin.shape[0] == cohort.n_stored and built.shape[0] == cohort.n_frames:
            twin = twin[cohort.keep]
        record["twin_shape"] = [int(x) for x in twin.shape]
        if twin.shape != built.shape:
            record["verdict"] = "shape mismatch against the twin; cannot compare"
            failures.append(record["cache"])
            rows[path.name] = record
            continue

        record["byte_identical"] = bool(md5(path) == md5(twin_path))
        record["array_identical"] = bool(np.array_equal(built, twin))
        record["max_abs_difference"] = float(np.abs(built - twin).max())
        denominator = (np.linalg.norm(built, axis=1) * np.linalg.norm(twin, axis=1)) + 1e-12
        cosine = np.sum(built * twin, axis=1) / denominator
        record["mean_row_cosine"] = float(cosine.mean())
        record["max_row_cosine"] = float(cosine.max())
        record["share_rows_above_0.99"] = float((cosine > 0.99).mean())

        reasons = []
        if record["array_identical"]:
            reasons.append("identical to its pretrained twin")
        if not record["finite"]:
            reasons.append("contains non-finite values")
        if not record["n_rows_matches_cohort"]:
            reasons.append("row count %d is not the cohort's %d"
                           % (built.shape[0], cohort.n_frames))
        if record["mean_row_cosine"] > args.max_cosine:
            reasons.append("mean row cosine %.4f exceeds %.2f, so it is close to the encoder"
                           % (record["mean_row_cosine"], args.max_cosine))
        record["verdict"] = "untrained" if not reasons else "SUSPECT: " + "; ".join(reasons)
        if reasons:
            failures.append(record["cache"])
        rows[path.name] = record

    report = {"design": __doc__, "commit": args.commit, "provenance": config.provenance(),
              "max_cosine": args.max_cosine, "n_caches": len(rows),
              "n_suspect": len(failures), "suspect": failures,
              "reference": {"note": "the audited timm caches for scale",
                            "resnet50_seeds": [0.255, 0.247, 0.231],
                            "sup_vit_b_seeds": [-0.002, 0.019, 0.045]},
              "caches": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))

    print("%-28s %-10s %10s %10s  %s" % ("cache", "identical", "mean cos", "max|d|", "verdict"))
    for name, r in sorted(rows.items()):
        print("%-28s %-10s %10s %10s  %s"
              % (name, r.get("array_identical"),
                 "%.4f" % r["mean_row_cosine"] if "mean_row_cosine" in r else "-",
                 "%.4g" % r["max_abs_difference"] if "max_abs_difference" in r else "-",
                 r["verdict"]))
    print("\n%d caches, %d suspect" % (len(rows), len(failures)))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
