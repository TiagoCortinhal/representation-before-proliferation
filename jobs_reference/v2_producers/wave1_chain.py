#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Stage B wave 1 into results_biometric_v1/, full settings, with a manifest and the Gate B checks.

Order: the primary-space check first, which builds and saves both spaces for every frame set used
here; then E1, E2, E3, E21, E5, E6 and P3 on the biometric set; then the external replication with
its k = 5 arm. Each producer runs as its own subprocess, so one failure cannot take the others
down, and every exit code, wall time, output path and sha256 is recorded.

E11, E17 and E18 are in Tiago's wave 1 but have no producer yet: E11 needs rewiring to read P3,
E17 and E18 are fresh. They are listed in the manifest as not run, with that reason, and are
written next with their own small trials.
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
LISTS = S / "frame_lists"


def main() -> None:
    ap = argparse.ArgumentParser(description="wave 1")
    ap.add_argument("--out-dir", default=str(S / "results_biometric_v1"))
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--draws-cap", type=int, default=20,
                    help="how many of the 20 balanced draws and 20 partners to run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log: list = []

    def run(label, argv, item):
        began = time.time()
        log_path = out / ("log_%s.txt" % label)
        with log_path.open("w") as handle:
            process = subprocess.run([sys.executable] + argv, stdout=handle,
                                     stderr=subprocess.STDOUT, cwd=str(S))
        seconds = time.time() - began
        tail = log_path.read_text().splitlines()[-2:]
        entry = {"label": label, "item": item, "producer": argv[0],
                 "exit_code": int(process.returncode), "seconds": round(seconds, 1),
                 "log_path": str(log_path),
                 "last_line": (tail[-1][:150] if tail else "")}
        print("  %-30s %-10s exit %-3d %8.1f s  %s"
              % (label, item, process.returncode, seconds, entry["last_line"][:70]), flush=True)
        log.append(entry)
        return entry

    print("WAVE 1 into %s" % out, flush=True)

    # ---- the primary-space check, first record, one per frame set ----
    frame_sets = {
        "FP_BIOMETRIC_natural": LISTS / "FP_BIOMETRIC_natural.npz",
        "UCL_BIOMETRIC": LISTS / "UCL_BIOMETRIC.npz",
        "AFRICAN_BIOMETRIC_unique": LISTS / "AFRICAN_BIOMETRIC_unique.npz",
        "HC18_BIOMETRIC": LISTS / "HC18_BIOMETRIC.npz",
    }
    primary = {}
    for label, path in frame_sets.items():
        record = out / ("primary_space_%s.json" % label)
        run("primary_space_%s" % label,
            ["primary_space_check.py", "--label", label, "--frames", str(path),
             "--cache", args.cache if label.startswith("FP") else
             str(D / {"UCL_BIOMETRIC": "ucl_emb_notext_v2",
                      "AFRICAN_BIOMETRIC_unique": "afr_emb_notext",
                      "HC18_BIOMETRIC": "hc18_emb"}[label]),
             "--out", str(record)], "space")
        if record.exists():
            try:
                primary[label] = json.loads(record.read_text())["primary_space"]
            except Exception:
                primary[label] = "standardise"
        else:
            primary[label] = "standardise"
    print("  primary space per frame set: %s" % primary, flush=True)

    fp_variant = primary.get("FP_BIOMETRIC_natural", "standardise")
    fp_list = str(frame_sets["FP_BIOMETRIC_natural"])

    # ---- core on the biometric natural mix ----
    run("E1_natural", ["gcca_spectrum.py", "--frame-list", fp_list, "--cache", args.cache,
                       "--space-label", "FP_BIOMETRIC_natural", "--space-variant", fp_variant,
                       "--out", str(out / "e1_FP_BIOMETRIC_natural.json")], "E1")
    run("E2_natural", ["e2_agreement.py", "--frame-list", fp_list, "--cache", args.cache,
                       "--encoder-replicates", "2000", "--patient-replicates", "200",
                       "--out", str(out / "e2_FP_BIOMETRIC_natural.json")], "E2")
    run("E21_natural", ["e21_pixel_reference.py", "--cohort", "FETAL_PLANES",
                        "--frame-list", fp_list, "--cache", args.cache,
                        "--masks", str(D / "rev8_masks"),
                        "--listing", str(D / "cone_frames_all.json"),
                        "--frame-cache", str(S / "pixels64_FP_BIOMETRIC.npy"),
                        "--out", str(out / "e21_FP_BIOMETRIC_natural.json")], "E21")
    for pairs in ("117", "120"):
        run("E5_%s" % pairs,
            ["arch_contrast.py", "--e2", str(out / "e2_FP_BIOMETRIC_natural.json"),
             "--pairs", pairs, "--out", str(out / ("e5_FP_BIOMETRIC_%s.json" % pairs))], "E5")
    run("E3_pin1062", ["e3_calibration.py", "--cache", args.cache,
                       "--labels", str(D / "fp_emb" / "fp_labels.npz"),
                       "--rows-from", str(S / "patient_subsample_20261106.json"),
                       "--rows-label", "FETAL_PLANES_biometric",
                       "--out", str(out / "e3_pin1062.json")], "E3")
    run("E1_pin1062", ["gcca_spectrum.py", "--frame-list", str(LISTS / "FETAL_PLANES.npz"),
                       "--cache", args.cache,
                       "--rows-from", str(S / "patient_subsample_20261106.json"),
                       "--rows-label", "FETAL_PLANES_biometric",
                       "--out", str(out / "e1_pin1062.json")], "E1")
    run("E6_natural", ["granularity.py", "--dense",
                       str(D.parent / "data_repr_before_prolif" / "dense_full_v2"),
                       "--labels", str(D / "fp_emb" / "fp_labels.npz"),
                       "--pooling", "native", "--partition", "all6",
                       "--boot", "2000", "--shuffles", "200",
                       "--levels", "patient,scanner x plane,plane",
                       "--out", str(out / "e6_levels3.json")], "E6")
    run("P3_biometric", ["probe_pass.py", "--cohort", "FETAL_PLANES", "--cache", args.cache,
                         "--frame-list", fp_list,
                         "--arrays-dir", str(out / "p3_arrays_FP_BIOMETRIC"),
                         "--out", str(out / "p3_FP_BIOMETRIC_natural.json")], "P3")

    # ---- the 20 balanced draws: E1 only, as the instruction lists ----
    for number in range(1, args.draws_cap + 1):
        path = LISTS / "FP_BIOMETRIC_balanced" / ("draw_%02d.npz" % number)
        if not path.exists():
            continue
        label = "FP_BIOMETRIC_draw_%02d" % number
        run("primary_space_%s" % label,
            ["primary_space_check.py", "--label", label, "--frames", str(path),
             "--cache", args.cache, "--out", str(out / ("primary_space_%s.json" % label))],
            "space")
        run("E1_%s" % label,
            ["gcca_spectrum.py", "--frame-list", str(path), "--cache", args.cache,
             "--space-label", label, "--space-variant", fp_variant,
             "--out", str(out / ("e1_%s.json" % label))], "E1")

    # ---- external replication ----
    externals = {
        "UCL_BIOMETRIC": ("ucl_emb_notext_v2", "UCL", None),
        "AFRICAN_BIOMETRIC_unique": ("afr_emb_notext", "AFRICAN_PLANES",
                                     str(S / "duplicate_groups" / "groups_AFRICAN.npz")),
        "HC18_BIOMETRIC": ("hc18_emb", "HC18", None),
    }
    for label, (cache_name, cohort, groups) in externals.items():
        path = str(frame_sets[label])
        cache = str(D / cache_name)
        run("E1_%s" % label,
            ["gcca_spectrum.py", "--frame-list", path, "--cache", cache,
             "--space-label", label, "--space-variant", primary.get(label, "standardise"),
             "--out", str(out / ("e1_%s.json" % label))], "E1")
        argv = ["e2_agreement.py", "--frame-list", path, "--cache", cache,
                "--encoder-replicates", "2000", "--skip-patient",
                "--out", str(out / ("e2_%s.json" % label))]
        if groups:
            argv += ["--group-from", groups]
        run("E2_%s" % label, argv, "E2")
        run("E21_%s" % label,
            ["e21_pixel_reference.py", "--cohort", cohort, "--frame-list", path,
             "--cache", cache, "--masks", str(D / "rev8_masks"),
             "--listing", str(D / "cone_frames_all.json"),
             "--frame-cache", str(S / ("pixels64_%s.npy" % cohort.split("_")[0])),
             "--out", str(out / ("e21_%s.json" % label))], "E21")

    # ---- the manifest ----
    manifest = {"stage": "B wave 1", "out_dir": str(out),
                "producers": log,
                "n_producers": len(log),
                "n_nonzero_exit": sum(1 for entry in log if entry["exit_code"] != 0),
                "nonzero": [entry["label"] for entry in log if entry["exit_code"] != 0],
                "total_seconds": round(sum(entry["seconds"] for entry in log), 1),
                "primary_space_per_frame_set": primary,
                "not_run": {
                    "E11": "capability_trend.py must be rewired to read P3; not written tonight",
                    "E17": "e17_functional.py is a fresh producer; not written tonight",
                    "E18": "e18_model_map.py is a fresh producer; not written tonight"},
                "files": [], "added": "8 Nov 2026"}
    for path in sorted(out.glob("*.json")):
        manifest["files"].append({
            "path": str(path), "bytes": int(path.stat().st_size),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    Path(args.out).write_text(json.dumps(manifest, indent=1))
    print("\ntotal %.1f s | %d producers | %d non-zero: %s"
          % (manifest["total_seconds"], manifest["n_producers"],
             manifest["n_nonzero_exit"], manifest["nonzero"] or "none"), flush=True)
    print("wrote %s" % args.out, flush=True)
    print("WAVE1_DONE", flush=True)


if __name__ == "__main__":
    main()
