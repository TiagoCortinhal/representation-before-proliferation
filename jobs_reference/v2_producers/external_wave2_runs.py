#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Wave 2: external-cohort k=5 agreement (E2) and external E3 through the new --frame-list path.

phase e2k5 : E2 on the UCL, African and HC18 biometric sets with the neighbourhood pinned at k=5,
             so mutual-kNN and CKNNA are estimable and comparable across cohorts whose small n
             otherwise forces k to 1, 2 or 4. Same E2 settings as wave 1 otherwise (African keeps
             its merged patient-and-duplicate groups; HC18 has no grouping).
phase e3   : E3 calibration on UCL and African through --frame-list, using the pinned external
             subsamples (UCL patients; African AFRICAN_PLANES_groups).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
LISTS = S / "frame_lists"
SUB = S / "patient_subsample_20261106.json"

E2K5 = {
    "UCL": {"frames": LISTS / "UCL_BIOMETRIC.npz", "cache": D / "ucl_emb_notext_v2", "group": None},
    "AFRICAN": {"frames": LISTS / "AFRICAN_BIOMETRIC_unique.npz", "cache": D / "afr_emb_notext",
                "group": S / "duplicate_groups" / "groups_AFRICAN_biometric.npz"},
    "HC18": {"frames": LISTS / "HC18_BIOMETRIC.npz", "cache": D / "hc18_emb", "group": None},
}
E3 = {
    "UCL": {"frames": LISTS / "UCL.npz", "cache": D / "ucl_emb_notext_v2", "label": "UCL"},
    "AFRICAN": {"frames": LISTS / "AFRICAN.npz", "cache": D / "afr_emb_notext",
                "label": "AFRICAN_PLANES_groups"},
}


def run(argv, log_path):
    began = time.time()
    with open(log_path, "w") as handle:
        proc = subprocess.run([sys.executable] + argv, stdout=handle, stderr=subprocess.STDOUT,
                              cwd=str(S))
    tail = Path(log_path).read_text().splitlines()[-1:] if Path(log_path).exists() else [""]
    return int(proc.returncode), round(time.time() - began, 1), (tail[-1][:120] if tail else "")


def main() -> None:
    ap = argparse.ArgumentParser(description="external wave-2 runs")
    ap.add_argument("--phase", required=True, choices=("e2k5", "e3"))
    ap.add_argument("--out-dir", default=str(S / "results_biometric_v1" / "external_wave2"))
    ap.add_argument("--encoder-replicates", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    if args.phase == "e2k5":
        for coh, cfg in E2K5.items():
            record = out / ("e2_%s_k5.json" % coh)
            argv = ["e2_agreement.py", "--frame-list", str(cfg["frames"]),
                    "--cache", str(cfg["cache"]), "--encoder-replicates",
                    str(args.encoder_replicates), "--skip-patient", "--k", "5",
                    "--out", str(record)]
            if cfg["group"]:
                argv += ["--group-from", str(cfg["group"])]
            rc, secs, last = run(argv, out / ("log_e2_%s_k5.txt" % coh))
            log.append({"cohort": coh, "exit_code": rc, "seconds": secs, "out": str(record),
                        "last_line": last})
            print("  E2 k=5 %-8s exit %-3d %7.1fs  %s" % (coh, rc, secs, last), flush=True)
    else:
        for coh, cfg in E3.items():
            record = out / ("e3_%s.json" % coh)
            argv = ["e3_calibration.py", "--frame-list", str(cfg["frames"]),
                    "--cache", str(cfg["cache"]), "--rows-from", str(SUB),
                    "--rows-label", cfg["label"], "--out", str(record)]
            rc, secs, last = run(argv, out / ("log_e3_%s.txt" % coh))
            log.append({"cohort": coh, "exit_code": rc, "seconds": secs, "out": str(record),
                        "last_line": last})
            print("  E3 %-8s exit %-3d %7.1fs  %s" % (coh, rc, secs, last), flush=True)

    manifest = {"item": "external wave-2 %s" % args.phase, "runs": log,
                "n_nonzero": sum(1 for e in log if e["exit_code"] != 0),
                "nonzero": [e["cohort"] for e in log if e["exit_code"] != 0],
                "added": "8 Nov 2026"}
    Path(args.out).write_text(json.dumps(manifest, indent=1))
    print("wrote %s | %d non-zero: %s" % (args.out, manifest["n_nonzero"],
                                          manifest["nonzero"] or "none"), flush=True)
    print("EXTERNAL_WAVE2_%s_DONE" % args.phase.upper(), flush=True)


if __name__ == "__main__":
    main()
