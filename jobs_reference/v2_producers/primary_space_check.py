#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""The first record of the release run: which space is primary, by a rule fixed before any measure.

The rule, from the instruction and applied to the covariance space on the biometric natural mix:

    covariance PCA is primary IF no encoder's top component exceeds 50% of its variance AND every
    encoder's participation ratio is at least 5;
    otherwise standardised PCA stays primary, and this record names the encoder and the value that
    triggered it.

Both spaces are built and saved here, so every later producer reads one by label and nothing
rebuilds a space. The participation ratio is (sum lambda)^2 / sum lambda^2 over the component
variances: the effective number of components.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import frozen

import space_store

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
TOP_SHARE_LIMIT = 0.50
PARTICIPATION_FLOOR = 5.0


def main() -> None:
    ap = argparse.ArgumentParser(description="the primary-space rule, decided before any measure")
    ap.add_argument("--label", default="FP_BIOMETRIC_natural")
    ap.add_argument("--frames", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"))
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--components", type=int, default=150)
    ap.add_argument("--encoders", default=None, help="comma-separated subset, for the trial run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    import frame_lists

    spec, paths, rows, patient, plane = frame_lists.read(args.frames)
    rows = np.asarray(rows, dtype=int)
    panel = ([name.strip() for name in args.encoders.split(",")] if args.encoders
             else list(PANEL))
    print("frame set %s | %d rows | %d encoders | components %d"
          % (args.label, len(rows), len(panel), args.components), flush=True)

    built = {}
    for variant in ("covariance", "standardise"):
        built[variant] = space_store.build(args.label, variant, rows, Path(args.cache), panel,
                                           components=args.components)
        print("  built %-12s %s | %d bytes | sha256 %s"
              % (variant, Path(built[variant]["path"]).name, built[variant]["bytes"],
                 built[variant]["file_sha256"][:16]), flush=True)

    covariance = space_store.load(args.label, "covariance")
    table, failures = {}, []
    print("\n%-13s %7s %7s %14s %12s %s"
          % ("encoder", "k", "native", "top share", "participation", "verdict"), flush=True)
    for name in panel:
        shares = covariance["variance_share"][name]
        top = float(shares[0])
        ratio = space_store.participation_ratio(shares)
        reasons = []
        if top > TOP_SHARE_LIMIT:
            reasons.append("top component %.4f above %.2f" % (top, TOP_SHARE_LIMIT))
        if ratio < PARTICIPATION_FLOOR:
            reasons.append("participation ratio %.2f below %.1f" % (ratio, PARTICIPATION_FLOOR))
        table[name] = {"k": int(len(shares)),
                       "native_width": built["covariance"]["per_encoder"][name]["native_width"],
                       "top_component_variance_share": top,
                       "participation_ratio": ratio,
                       "passes": not reasons,
                       "failure_reason": "; ".join(reasons) or None}
        if reasons:
            failures.append(name)
        print("%-13s %7d %7d %14.6f %12.2f %s"
              % (name, len(shares), table[name]["native_width"], top, ratio,
                 "ok" if not reasons else "; ".join(reasons)), flush=True)

    primary = "covariance" if not failures else "standardise"
    sensitivity = "standardise" if primary == "covariance" else "covariance"
    record = {
        "item": "primary space rule",
        "frame_set": args.label, "n_rows": int(len(rows)),
        "components": int(args.components),
        "rule": "covariance PCA is primary if no encoder's top component exceeds 50%% of its "
                "variance and every encoder's participation ratio is at least 5; otherwise "
                "standardised PCA stays primary",
        "top_share_limit": TOP_SHARE_LIMIT,
        "participation_floor": PARTICIPATION_FLOOR,
        "participation_ratio_definition": "(sum lambda)^2 / sum lambda^2 over the component "
                                          "variance shares: the effective component count",
        "per_encoder": table,
        "encoders_failing": sorted(failures),
        "primary_space": primary,
        "sensitivity_space": sensitivity,
        "decided_reason": ("no encoder failed either condition, so the covariance space is primary"
                           if not failures else
                           "standardised PCA stays primary because %s"
                           % "; ".join("%s: %s" % (name, table[name]["failure_reason"])
                                       for name in sorted(failures))),
        "spaces": {variant: {key: built[variant][key]
                             for key in ("path", "bytes", "file_sha256", "rows_sha256",
                                         "n_rows", "prescale", "solver_method",
                                         "space_fit_rows")}
                   for variant in built},
        "added": "7 Nov 2026, release run step 1",
    }
    hood = frozen.neighbourhood(int(len(rows)), "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", int(len(rows)), width=int(args.components),
                 k=int(hood["k"]), chance=float(hood["chance"]),
                 width_criterion="analysis_space_components",
                 encoder_order=list(panel),
                 extra={"item": "primary space rule", "primary": primary})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", cache=args.cache,
                                         n_rows=int(len(rows)),
                                         extra={"item": "primary space rule"})
    frozen.write_json(args.out, record)
    print("\nprimary space: %s | sensitivity: %s" % (primary, sensitivity), flush=True)
    print("%s" % record["decided_reason"], flush=True)
    print("wrote %s" % args.out, flush=True)
    print("PRIMARY_SPACE_CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
