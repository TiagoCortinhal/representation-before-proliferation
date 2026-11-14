#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Wave 2: the matched-partner E2 runs for one external cohort, at the native neighbourhood.

For an external cohort (UCL, AFRICAN, HC18) there are 20 FETAL PLANES partner sets in
frame_lists/FP_MATCHED/, each matched to that cohort on n and plane mix (matched_partners_20261107
.json). Running E2 on each partner gives the FETAL PLANES agreement DISTRIBUTION at the same n and
therefore the same n-derived neighbourhood as the external cohort's own wave-1 E2 record, which is
the apples-to-apples baseline the external value is read against.

Partners are FETAL PLANES subsets, so they read the FETAL PLANES cache (fp_emb_notext) with the same
E2 settings as the wave-1 external runs: encoder-replicates 2000, --skip-patient (the patient arm is
FETAL PLANES-whole-cohort only). Nothing about the measure, space, or settings changes.

The k = 5 pinned-neighbourhood sensitivity (for cross-cohort comparability where the small external
n forces k down to 1, 2 or 4) is NOT run here: E2 derives k from n via frozen.neighbourhood and
exposes no k override, so forcing k = 5 would require a new producer flag -- a feature, not a
mechanical fix -- which is held for Tiago rather than added unattended. That is recorded in the
manifest, not silently skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
LISTS = S / "frame_lists" / "FP_MATCHED"


def main() -> None:
    ap = argparse.ArgumentParser(description="matched-partner E2 for one external cohort")
    ap.add_argument("--cohort", required=True, choices=("UCL", "AFRICAN", "HC18"))
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--out-dir", default=str(S / "results_biometric_v1" / "partners"))
    ap.add_argument("--encoder-replicates", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--k", type=int, default=0,
                    help="pin the neighbourhood k (the k=5 arm). 0 = frozen n-derived k.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ktag = ("_k%d" % args.k) if args.k else ""

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    print("PARTNER E2 CHAIN for %s" % args.cohort, flush=True)
    for number in range(1, args.draws + 1):
        path = LISTS / ("%s_partner_%02d.npz" % (args.cohort, number))
        if not path.exists():
            print("  missing %s" % path.name, flush=True)
            continue
        record = out / ("e2_%s_partner_%02d%s.json" % (args.cohort, number, ktag))
        log_path = out / ("log_%s_partner_%02d%s.txt" % (args.cohort, number, ktag))
        began = time.time()
        argv = [sys.executable, "e2_agreement.py", "--frame-list", str(path),
                "--cache", args.cache, "--encoder-replicates", str(args.encoder_replicates),
                "--skip-patient", "--out", str(record)]
        if args.k:
            argv += ["--k", str(args.k)]
        with log_path.open("w") as handle:
            proc = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT, cwd=str(S))
        seconds = time.time() - began
        tail = log_path.read_text().splitlines()[-1:] if log_path.exists() else [""]
        entry = {"partner": number, "exit_code": int(proc.returncode),
                 "seconds": round(seconds, 1), "out": str(record),
                 "last_line": (tail[-1][:150] if tail else "")}
        log.append(entry)
        print("  partner %02d exit %-3d %7.1fs  %s"
              % (number, proc.returncode, seconds, entry["last_line"][:60]), flush=True)

    manifest = {"item": "matched-partner E2", "cohort": args.cohort,
                "n_partners_run": len(log),
                "n_nonzero_exit": sum(1 for e in log if e["exit_code"] != 0),
                "nonzero": [e["partner"] for e in log if e["exit_code"] != 0],
                "encoder_replicates": args.encoder_replicates,
                "k_pinned": (int(args.k) if args.k else None),
                "neighbourhood": ("pinned k=%d (the k=5 cross-cohort arm)" % args.k if args.k
                                  else "frozen n-derived k"),
                "partners": log, "added": "8 Nov 2026"}
    for p in sorted(out.glob("e2_%s_partner_*%s.json" % (args.cohort, ktag))):
        manifest.setdefault("files", []).append(
            {"path": str(p), "bytes": p.stat().st_size,
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    Path(args.out).write_text(json.dumps(manifest, indent=1))
    print("wrote %s | %d partners, %d non-zero: %s"
          % (args.out, manifest["n_partners_run"], manifest["n_nonzero_exit"],
             manifest["nonzero"] or "none"), flush=True)
    print("PARTNER_CHAIN_%s_DONE" % args.cohort, flush=True)


if __name__ == "__main__":
    main()
