#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""How far K80 embeddings can be compared with the HPC's, measured on the same 500 frames.

Section 3 step 3. It gates nothing -- every arm of every comparison in this work is extracted on
the K80, so no result depends on the two machines agreeing -- but it says how far a K80 number can
be read beside an HPC one, which is a question that will be asked.

**Matched by path, never by position.** The HPC blocks are 12,058 rows in the cohort's keep order;
the K80 brain caches are a different row set entirely. Indexing one against the other by position
would misalign every row after the first difference, silently and with no error, and both arrays
would still be the right shape. So each of the 500 frames is located in both blocks by its stored
path, and the script asserts that every path is found exactly once on each side before a single
number is computed.

**The 500 frames come from the K80 brain caches rather than from a fresh extraction.** Those
caches are what the comparison is actually about: re-extracting 500 arbitrary cohort frames would
test a code path nothing downstream uses, and cost GPU time for a weaker statement. The
consequence is that the sample is brain-plane frames rather than the whole cohort, which is
recorded rather than hidden, and the sample is stratified across the three scanners with seed 0.

**What the two machines do not share.** The HPC built these under torch 2.4.1+cu121; the K80 runs
2.4.1+cu118 with cuDNN disabled, because cuDNN 9 has no Kepler kernels. timm is 1.0.30 on both,
which matters: a timm difference moves DINOv2-B by about 1e-3 relative for a reason that is not
hardware, and that is ruled out here. What remains is a CUDA build and a convolution path, so any
difference should be largest for ResNet50, which is all convolution, and smallest for DINOv2-B,
whose only convolution is the patch embedding.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402

SPACES = ("ResNet50", "DINOv2-B", "MedSAM")


def probe_accuracy(features: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                   seed: int = 0) -> dict:
    """Patient-grouped 5-fold balanced accuracy of a linear probe, chance-corrected."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    predicted = np.empty_like(labels)
    for train, test in GroupKFold(n_splits=5).split(features, labels, groups):
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(C=0.1, max_iter=2000, random_state=seed)
        model.fit(scaler.transform(features[train]), labels[train])
        predicted[test] = model.predict(scaler.transform(features[test]))
    balanced = float(balanced_accuracy_score(labels, predicted))
    chance = 1.0 / len(np.unique(labels))
    return {"balanced_accuracy": round(balanced, 4),
            "chance": round(chance, 4),
            "chance_corrected": round((balanced - chance) / (1.0 - chance), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hpc", required=True, help="the crosscheck directory")
    ap.add_argument("--annotations", required=True,
                    help="Large-Scale_Fetal_Head_Biometry root, for the sub-plane labels")
    ap.add_argument("--k80-caches", required=True, help="data/fetal_planes_brain/none")
    ap.add_argument("--k80-rows", required=True, help="the row set those caches were built on")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default="checks/reports/crosscheck.json")
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames.head_masks import HeadMasks

    config = Config()
    config.apply_threads()
    hpc = Path(args.hpc)

    # The HPC row order, exactly as its README defines it. frames.npz alone is not enough: it
    # holds all 12,400 stored rows and the blocks are the 12,058 kept ones.
    hpc_labels = np.load(hpc / "fp_labels.npz", allow_pickle=True)
    with np.load(hpc / "frames.npz", allow_pickle=True) as stored:
        hpc_paths = np.array([str(p) for p in stored["path"]])[hpc_labels["keep"]]

    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        k80_paths_all = np.array([str(p) for p in stored["path"]])[cohort.keep]
    k80_rows = np.load(args.k80_rows)
    k80_paths = k80_paths_all[k80_rows]
    scanner = np.array([cohort.machine_names[m] for m in cohort.machine])[k80_rows]
    patient = np.asarray(cohort.patient)[k80_rows]

    # Sub-plane, not plane. Every one of these frames is a brain frame, so the plane probe would
    # be a one-class problem; the question that has content on this sample is which brain
    # sub-plane it is. The label is the COCO export the frame was annotated in -- Trans-thalamic,
    # Trans-cerebellum, Trans-ventricular -- which is FETAL PLANES' own Brain_plane column and not
    # anything the annotation dataset added.
    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read({Path(p).stem: i for i, p in enumerate(k80_paths_all.tolist())},
                          heads.fetal_planes_csv())
    sub_plane = np.array([found[Path(p).stem].sub_plane if Path(p).stem in found else ""
                          for p in k80_paths.tolist()])

    # Stratified across scanners, seed 0, from the frames both machines hold.
    shared = np.isin(k80_paths, hpc_paths)
    rng = np.random.default_rng(args.seed)
    picked = []
    for machine in sorted(set(scanner.tolist())):
        pool = np.flatnonzero(shared & (scanner == machine))
        take = min(len(pool), max(1, round(args.n * len(pool) / int(shared.sum()))))
        picked.append(rng.choice(pool, size=take, replace=False))
    picked = np.sort(np.concatenate(picked))
    chosen_paths = k80_paths[picked]

    # Located by path on both sides, and asserted unique, before any number is computed.
    hpc_position = {path: index for index, path in enumerate(hpc_paths.tolist())}
    counts = {}
    for path in hpc_paths.tolist():
        counts[path] = counts.get(path, 0) + 1
    duplicated = [p for p in chosen_paths.tolist() if counts.get(p, 0) != 1]
    missing = [p for p in chosen_paths.tolist() if p not in hpc_position]
    if missing or duplicated:
        raise SystemExit("match by path failed: %d missing, %d not unique; first %s"
                         % (len(missing), len(duplicated), (missing or duplicated)[:3]))
    hpc_index = np.array([hpc_position[p] for p in chosen_paths.tolist()])
    print("matched %d frames by path, each found exactly once on both sides"
          % len(chosen_paths), flush=True)
    print("per scanner: %s" % {m: int((scanner[picked] == m).sum())
                               for m in sorted(set(scanner.tolist()))}, flush=True)

    unlabelled = int((sub_plane[picked] == "").sum())
    if unlabelled:
        raise SystemExit("%d of the %d sampled frames have no sub-plane label"
                         % (unlabelled, len(picked)))
    print("sub-plane: %s" % {k: int((sub_plane[picked] == k).sum())
                             for k in sorted(set(sub_plane[picked].tolist()))}, flush=True)

    results, versions = {}, {}
    for space in SPACES:
        k80_file = Path(args.k80_caches) / ("E_%s.npy" % space)
        hpc_file = hpc / ("E_%s.npy" % space)
        if not k80_file.exists():
            results[space] = {"status": "K80 cache not present"}
            print("SKIP %-10s %s" % (space, k80_file), flush=True)
            continue
        mine = np.load(k80_file)[picked].astype(np.float64)
        theirs = np.load(hpc_file)[hpc_index].astype(np.float64)
        if mine.shape != theirs.shape:
            results[space] = {"status": "shape mismatch", "k80": list(mine.shape),
                              "hpc": list(theirs.shape)}
            print("FAIL %-10s shapes %s vs %s" % (space, mine.shape, theirs.shape), flush=True)
            continue

        absolute = np.abs(mine - theirs)
        unit_mine = mine / np.clip(np.linalg.norm(mine, axis=1, keepdims=True), 1e-12, None)
        unit_theirs = theirs / np.clip(np.linalg.norm(theirs, axis=1, keepdims=True), 1e-12, None)
        cosine = np.einsum("ij,ij->i", unit_mine, unit_theirs)

        entry = {
            "status": "compared", "shape": list(mine.shape),
            "max_absolute_difference": float(absolute.max()),
            "mean_absolute_difference": float(absolute.mean()),
            "relative_max": float(absolute.max() / max(np.abs(theirs).max(), 1e-12)),
            "mean_row_cosine": float(cosine.mean()),
            "worst_row_cosine": float(cosine.min()),
            "probes": {},
        }
        for name, block in (("K80", mine), ("HPC", theirs)):
            entry["probes"][name] = {
                "scanner": probe_accuracy(block, scanner[picked], patient[picked]),
                "sub_plane": probe_accuracy(block, sub_plane[picked], patient[picked]),
            }
        results[space] = entry

        provenance = json.loads((hpc / ("E_%s.provenance.json" % space)).read_text())
        packages = provenance.get("provenance", provenance).get("packages", {})
        versions[space] = {key: (value.get("version") if isinstance(value, dict) else value)
                           for key, value in packages.items() if "." not in key}

        print("%-10s max|d|=%.3e mean|d|=%.3e  cos mean=%.8f worst=%.8f"
              % (space, entry["max_absolute_difference"], entry["mean_absolute_difference"],
                 entry["mean_row_cosine"], entry["worst_row_cosine"]), flush=True)
        for name in ("K80", "HPC"):
            probes = entry["probes"][name]
            print("            %s scanner %.4f (cc %.4f)  sub-plane %.4f (cc %.4f)"
                  % (name, probes["scanner"]["balanced_accuracy"],
                     probes["scanner"]["chance_corrected"],
                     probes["sub_plane"]["balanced_accuracy"],
                     probes["sub_plane"]["chance_corrected"]), flush=True)

    report = {
        "design": __doc__, "stamp": stamp(), "commit": args.commit,
        "provenance": config.provenance(),
        "n_frames": int(len(chosen_paths)), "seed": args.seed,
        "per_scanner": {m: int((scanner[picked] == m).sum())
                        for m in sorted(set(scanner.tolist()))},
        "matched_by": "stored path, asserted present exactly once in both blocks",
        "sample_source": ("the K80 brain caches, not a fresh extraction: those caches are what "
                          "the comparison is about, so the sample is brain-plane frames rather "
                          "than the whole cohort"),
        "hpc_versions": versions,
        "k80_differs_by": ("torch 2.4.1+cu118 with cuDNN DISABLED against the HPC's 2.4.1+cu121; "
                           "timm is 1.0.30 on both, so the patch-14 interpolation difference that "
                           "moves DINOv2-B by about 1e-3 relative is not in play here"),
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\nwrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
