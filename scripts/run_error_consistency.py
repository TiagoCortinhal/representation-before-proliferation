#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Do two encoders get the SAME FRAMES wrong, at each distance from the head? (Geirhos et al. 2020)

Run::

    PYTHONPATH=src:scripts python scripts/run_error_consistency.py \\
        --oof out/task2_final/reports/radial_decoding \\
        --commit <hash> --out out/task2_final/reports/error_consistency.json

Accuracy cannot tell two strategies apart: two probes can score the same by failing on different
frames. Error consistency asks the finer question, whether they fail on the SAME frames, and
Cohen's kappa is what makes the answer readable -- two arms that are both accurate agree on most
frames by arithmetic alone, and kappa discounts exactly that:

    c_obs = share of frames where both are right or both are wrong
    c_exp = p_a * p_b + (1 - p_a) * (1 - p_b)
    kappa = (c_obs - c_exp) / (1 - c_exp)

Zero is chance-level agreement, which is the claim "these two make independent errors". Positive
is shared difficulty beyond what their accuracies force.

**No probe is refitted.** Correctness comes from the out-of-fold predictions R4 already wrote.
Every arm saw the same frames through the same patient-grouped split, so the trials are matched by
construction -- which is the precondition Geirhos et al. state and the one that is easy to break.

**Frames are intersected per bin before anything is counted.** An arm can be absent from a frame
in a bin that another arm covers: SAM-family maps drop a third of their sample points to padding,
so a thin outer bin can lose a frame for one arm and keep it for another. Comparing two arms over
different trial sets would make both c_obs and c_exp wrong, in opposite directions. The
intersection is taken first and its cost is reported per bin.

**The untrained floor is the matched pair, not a constant.** Two untrained networks also agree
about which frames are hard, because some frames are genuinely degraded, and that agreement is not
evidence of a shared learned strategy. The floor is the pair of twins belonging to the encoder
pair, so the comparison subtracts like from like.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

SAM_FAMILY = ("SAM_neck", "MedSAM_neck", "UltraSAM_neck",
              "random_SAM_s0_neck", "random_SAM_s1_neck",
              "random_MedSAM_s0_neck")
"""Excluded from the clean set: an untrained SAM reads the scanner at ceiling and the cause is
still under test, so neither its accuracy nor its errors can be read as a statement about what it
encodes."""

TWIN_OF = {
    "DINOv2-B_final": ["random_DINOv2-B_s0_final"],
    "ResNet50_third": ["random_ResNet50_s0_third", "random_ResNet50_s1_third"],
    "ResNet50_final": ["random_ResNet50_s0_final", "random_ResNet50_s1_final"],
    "DINOv2_final": ["random_DINOv2_s0_final"],
    "MAE-B_final": ["random_MAE-B_s0_final"],
    "Sup-ViT-B_final": ["random_MAE-B_s0_final"],
    "RAD-DINO_final": ["random_RAD-DINO_s0_final"],
    "ConvNeXt-B_third": ["random_ConvNeXt-B_s0_third"],
    "ResNet50_third": ["random_ResNet50_s0_third", "random_ResNet50_s1_third"],
}
"""Sup-ViT-B shares the ViT-B/16 twin with MAE-B: same timm architecture at the same input size,
built once under one seed, fingerprint-checked against both encoders."""

TARGETS = ("scanner", "subplane")


def kappa(correct_left: np.ndarray, correct_right: np.ndarray) -> float:
    """Cohen's kappa on per-frame correct/incorrect, discounting agreement forced by accuracy."""
    count = len(correct_left)
    if count < 4:
        return float("nan")
    observed = float((correct_left == correct_right).mean())
    left = float(correct_left.mean())
    right = float(correct_right.mean())
    expected = left * right + (1.0 - left) * (1.0 - right)
    if expected >= 1.0:
        # Both arms perfect, or both perfectly wrong: every frame agrees by arithmetic and kappa
        # is undefined rather than 1. Reported as nan so it is dropped, not read as perfect
        # consistency.
        return float("nan")
    return (observed - expected) / (1.0 - expected)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--global-reference", type=float, default=0.41,
                    help="the existing global error-consistency value, drawn as a reference line")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial
    from representation_analysis.resampling import Resampler

    began = time.time()
    config = Config()
    config.apply_threads()
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    labels = radial.bin_labels()

    store = {}
    for path in sorted(Path(args.oof).glob("*_oof.npz")):
        stem = path.stem[: -len("_oof")]
        with np.load(path, allow_pickle=True) as got:
            # Load the arrays as stored. An earlier version rebuilt the string arrays with
            # [str(v) for v in arr], which iterates the FIRST axis -- so a (12, 2563) array of
            # predictions collapsed into 12 strings, one per bin, each the repr of a whole row.
            # Every comparison then found nothing and every ring reported zero usable pairs,
            # which looked like a support problem rather than a loader bug.
            store[stem] = {key: got[key] for key in got.files}
    if not store:
        raise SystemExit("no *_oof.npz in %s" % args.oof)

    encoders = [s for s in sorted(store)
                if not s.startswith("random_") and s != "pixels" and s not in SAM_FAMILY]
    twins = [s for s in sorted(store) if s.startswith("random_") and s not in SAM_FAMILY]
    patient = store[encoders[0]]["patient"] if encoders else None

    print("clean encoders (%d): %s" % (len(encoders), ", ".join(encoders)), flush=True)
    print("twins (%d): %s" % (len(twins), ", ".join(twins)), flush=True)

    def correctness(stem, target, position):
        block = store[stem]
        predicted = block["%s_predicted" % target][position]
        covered = block["%s_covered" % target][position]
        truth = block[target]
        return (predicted == truth), covered

    per_bin = {}
    for position, label in enumerate(labels):
        entry = {"pairs": {}, "n_frames_per_pair": {}}
        for target in TARGETS:
            encoder_pairs = list(itertools.combinations(encoders, 2))
            rows = {}
            for left, right in encoder_pairs:
                ok_left, cov_left = correctness(left, target, position)
                ok_right, cov_right = correctness(right, target, position)
                shared = cov_left & cov_right
                if shared.sum() < 25:
                    continue
                point = kappa(ok_left[shared], ok_right[shared])
                replicates = []
                if np.isfinite(point):
                    for keep in resampler.leave_one_group_out(patient[shared]):
                        replicates.append(kappa(ok_left[shared][keep], ok_right[shared][keep]))
                rows["%s|%s" % (left, right)] = {
                    "kind": "encoders", "n_frames": int(shared.sum()),
                    "accuracy": [float(ok_left[shared].mean()), float(ok_right[shared].mean())],
                    "kappa": Resampler.jackknife(point, replicates).as_dict()}

                # The matched floor: the twins of exactly this pair.
                for twin_left in TWIN_OF.get(left, []):
                    for twin_right in TWIN_OF.get(right, []):
                        if twin_left not in store or twin_right not in store:
                            continue
                        if twin_left == twin_right:
                            continue
                        tl, cl = correctness(twin_left, target, position)
                        tr, cr = correctness(twin_right, target, position)
                        both = cl & cr
                        if both.sum() < 25:
                            continue
                        floor_point = kappa(tl[both], tr[both])
                        floor_replicates = []
                        if np.isfinite(floor_point):
                            for keep in resampler.leave_one_group_out(patient[both]):
                                floor_replicates.append(kappa(tl[both][keep], tr[both][keep]))
                        rows["%s|%s" % (twin_left, twin_right)] = {
                            "kind": "untrained_floor", "n_frames": int(both.sum()),
                            "for_pair": "%s|%s" % (left, right),
                            "accuracy": [float(tl[both].mean()), float(tr[both].mean())],
                            "kappa": Resampler.jackknife(floor_point,
                                                         floor_replicates).as_dict()}
            entry["pairs"][target] = rows
            encoder_values = [r["kappa"]["point"] for r in rows.values()
                              if r["kind"] == "encoders" and np.isfinite(r["kappa"]["point"])]
            floor_values = [r["kappa"]["point"] for r in rows.values()
                            if r["kind"] == "untrained_floor"
                            and np.isfinite(r["kappa"]["point"])]
            entry.setdefault("median", {})[target] = {
                "encoders": float(np.median(encoder_values)) if encoder_values else None,
                "untrained_floor": float(np.median(floor_values)) if floor_values else None,
                "n_encoder_pairs": len(encoder_values), "n_floor_pairs": len(floor_values)}
        per_bin[label] = entry
        got = entry["median"]["subplane"]
        print("%-14s sub-plane median kappa %s over %d pairs, floor %s  %.1fs"
              % (label,
                 "%.3f" % got["encoders"] if got["encoders"] is not None else "n/a",
                 got["n_encoder_pairs"],
                 "%.3f" % got["untrained_floor"] if got["untrained_floor"] is not None else "n/a",
                 time.time() - began), flush=True)

    report = {"design": __doc__, "commit": args.commit, "provenance": config.provenance(),
              "clean_encoders": encoders, "twins": twins,
              "excluded_sam_family": [s for s in store if s in SAM_FAMILY],
              "global_reference_kappa": args.global_reference,
              "per_bin": per_bin, "seconds": round(time.time() - began, 1)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\nwrote %s in %.1fs" % (out, time.time() - began), flush=True)


if __name__ == "__main__":
    main()
