#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""Inventory of everything held on the HPC that is NOT in central ``caches/MANIFEST.json``.

Read only. Computes nothing but digests and header metadata, copies nothing, deletes nothing.
Runs on a compute node because md5 over about 45 GB is the whole cost.

Per file: path, size, md5, shape, dtype, producing commit, machine, date, status and the
experiment it feeds. The field set and the ``status`` vocabulary match central's manifest schema so
the two can be read side by side.

A file counts as already in central when its **md5** is in central's index, not when its name
matches. Name matching would call the 12,058-row float32 ``E_vitb16_s0.npy`` the same object as a
12,400-row float16 global cache, and the whole point of this file is to tell the integrator what it
does not already hold.

Shapes come from the ``.npy`` header alone -- ``read_magic`` then ``read_array_header`` -- so a
20 GB dense map is not loaded to learn it is a dense map.

Producing commit comes from the sibling ``<stem>.provenance.json`` where one exists, under
``provenance.repository.commit``. Where none exists the field says so rather than guessing; an
absent provenance file is itself inventory information and is counted per group.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

H = Path(os.path.expanduser("~"))
DRP = H / "PyCharmProjects/data_repr_before_prolif"
ISBI = H / "PyCharmProjects/data_paper_ISBI"
JOBS = H / "jobs_refactor"
MIDL = H / "PyCharmProjects/tmp/midl_mds"

# group -> (directory, glob, experiment it feeds, ship-by-default)
GROUPS = {
    "global_embeddings": [
        (DRP / "fp_emb_notext", "E_*.npy", "FETAL PLANES global embeddings: CKA grid, stitching"),
        (DRP / "afr_emb_notext", "E_*.npy", "African transfer"),
        (DRP / "ucl_emb_notext_v2", "E_*.npy", "UCL external site"),
    ],
    "untrained_twins": [
        (DRP / "baselines_r105_part2/rand", "E_*.npy",
         "untrained floors: stitch transfer floor, matched floors"),
    ],
    "pixels": [
        (DRP / "baselines_r105_part2", "pixels32.npy", "pixel control"),
    ],
    "r1_dense_maps": [
        (DRP / "task2_dense_v100s", "*.npy", "R1 dense maps: R3/R3b, matched difficulty, ring RSA"),
    ],
    "pass1_ring_caches": [
        (JOBS / "out/task2_r3/results/within_frame", "*.npy",
         "R3 pass 1 sampled points: DERIVED, rebuildable from the dense maps"),
    ],
    "ring_vectors": [
        (JOBS / "out/task2_v100s/results/radial_means", "*.npz",
         "ring-averaged vectors: R3b, ring RSA, ring decodability"),
    ],
}

RESULTS = [
    (MIDL / "out_step1/cka_grid.json", "CKA 2x4 grid"),
    (MIDL / "out_step1/cka_grid.json.provenance.json", "CKA 2x4 grid provenance"),
    (MIDL / "out_step1/cka_estimator.json", "CKA estimator record, gates the grid"),
    (MIDL / "out_step1/resampling_jackknife.json", "debiased CKA jackknife, gates the grid"),
    (MIDL / "out_step1/cka_resolution.json", "the 0.26/0.49/0.39 reconciliation ladder"),
    (JOBS / "out/task2_v100s/reports/cross_frame_by_scanner.json", "R3b, old ten-encoder set"),
    (JOBS / "out/task2_v100s/reports/cross_frame_by_scanner_r3set.json", "R3b, 82-pair set"),
    (JOBS / "scratch/stitch_transfer.json", "probe transfer through the stitching map"),
    (JOBS / "scratch/ring_rsa/ring_rsa.json", "probe-free model RSA per ring"),
    (JOBS / "scratch/ring_gran/ring_granularity.json", "per-ring usable points and distinct tokens"),
]
RESULT_TREES = [
    (JOBS / "out/task2_r3/reports/within_frame", "*.json", "R3 pass-2 per-pair reports (82)"),
    (JOBS / "out/task2_r3/reports/within_frame_pass1", "*.json", "R3 pass-1 per-arm reports (23)"),
    (JOBS / "out/task2_matched_v100s/reports/matched_difficulty", "*.json", "matched difficulty"),
    (JOBS / "out/task2_v100s/reports/radial_decoding", "*.json", "ring decodability"),
    (JOBS / "out/task2_v100s/reports/pack", "*.json", "R5/R5b pack reports"),
]


def digest(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def header(path: Path):
    """Shape and dtype from the container header only."""
    try:
        if path.suffix == ".npy":
            with open(path, "rb") as handle:
                np.lib.format.read_magic(handle)
                shape, _, dtype = np.lib.format._read_array_header(handle, (1, 0))
            return list(shape), str(dtype)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=True) as z:
                return ({k: list(z[k].shape) for k in z.files},
                        {k: str(z[k].dtype) for k in z.files})
    except Exception as exc:  # a bad header is inventory information, not a crash
        return None, "unreadable: %s" % exc
    return None, None


def provenance_for(path: Path) -> dict:
    for candidate in (path.with_suffix(".provenance.json"),
                      path.parent / (path.stem + ".provenance.json")):
        if candidate.exists():
            try:
                d = json.loads(candidate.read_text())
            except Exception as exc:
                return {"provenance_file": str(candidate), "error": str(exc)}
            repo = (d.get("provenance") or {}).get("repository") or {}
            machine = (d.get("provenance") or {}).get("machine") or {}
            # Two provenance shapes are in use and only one nests the repository block: the r105
            # baselines record the commit at TOP level and leave provenance.repository null, so
            # reading only the nested field reports them as having no producing commit at all.
            commit = repo.get("commit") or d.get("commit")
            return {"provenance_file": candidate.name,
                    "produced_by_commit": commit,
                    "commit_field": "provenance.repository.commit" if repo.get("commit")
                                    else ("top-level commit" if d.get("commit") else None),
                    "clean_source": repo.get("clean_source"),
                    "host_recorded": machine.get("host")}
    return {"provenance_file": None,
            "produced_by_commit": "no .provenance.json beside this file"}


def one(job):
    path_s, experiment = job
    path = Path(path_s)
    stat = path.stat()
    shape, dtype = header(path)
    entry = {"path": str(path), "size": int(stat.st_size), "md5": digest(path),
             "shape": shape, "dtype": dtype, "machine": "hpc",
             "date": time.strftime("%Y-%m-%d", time.localtime(stat.st_mtime)),
             "feeds": experiment}
    entry.update(provenance_for(path))
    return entry


def main() -> None:
    central = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    by_md5 = central["by_md5"]
    started = time.time()

    jobs, group_of = [], {}
    for group, specs in GROUPS.items():
        for directory, pattern, experiment in specs:
            if not directory.exists():
                continue
            for path in sorted(directory.glob(pattern)):
                if path.is_file():
                    jobs.append((str(path), experiment))
                    group_of[str(path)] = group
    for path, experiment in RESULTS:
        if path.exists():
            jobs.append((str(path), experiment))
            group_of[str(path)] = "results"
    for directory, pattern, experiment in RESULT_TREES:
        if directory.exists():
            for path in sorted(directory.glob(pattern)):
                if path.is_file():
                    jobs.append((str(path), experiment))
                    group_of[str(path)] = "results"

    print("host %s | %d files to digest" % (socket.gethostname(), len(jobs)), flush=True)
    with ProcessPoolExecutor(max_workers=16) as pool:
        entries = list(pool.map(one, jobs, chunksize=1))
    print("digested in %.0fs" % (time.time() - started), flush=True)

    groups = {}
    for entry in entries:
        group = group_of[entry["path"]]
        in_central = by_md5.get(entry["md5"])
        entry["in_central_manifest"] = bool(in_central)
        entry["central_path"] = in_central
        name = Path(entry["path"]).name
        entry["status"] = ("superseded" if "superseded" in entry["path"].lower()
                           or "_SUPERSEDED" in name else "current")
        groups.setdefault(group, []).append(entry)

    summary = {}
    for group, items in groups.items():
        new = [e for e in items if not e["in_central_manifest"]]
        summary[group] = {
            "n_files": len(items),
            "n_not_in_central": len(new),
            "bytes_total": sum(e["size"] for e in items),
            "bytes_not_in_central": sum(e["size"] for e in new),
            "n_without_provenance": sum(1 for e in new
                                        if e.get("provenance_file") is None),
            "n_superseded": sum(1 for e in new if e["status"] == "superseded"),
        }

    report = {
        "design": __doc__,
        "host": socket.gethostname(),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "central_manifest_commit": central["manifest_written_by_commit"],
        "central_manifest_n_files": central["n_files"],
        "central_manifest_bytes": central["totals"],
        "rule": ("a file counts as already in central when its MD5 is in central's index, not when "
                 "its name matches"),
        "group_totals": summary,
        "grand_total_bytes_not_in_central": sum(v["bytes_not_in_central"]
                                                for v in summary.values()),
        "files": groups,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, default=str))

    def human(n):
        for unit in ("B", "KB", "MB", "GB"):
            if abs(n) < 1024 or unit == "GB":
                return "%.1f %s" % (n, unit)
            n /= 1024.0

    print("\n%-20s %7s %9s %14s %14s %6s %6s" % ("group", "files", "not-cent",
                                                 "total", "not in central", "no-prov", "sup."))
    for group in ("global_embeddings", "untrained_twins", "pixels", "r1_dense_maps",
                  "pass1_ring_caches", "ring_vectors", "results"):
        if group not in summary:
            continue
        s = summary[group]
        print("%-20s %7d %9d %14s %14s %6d %6d"
              % (group, s["n_files"], s["n_not_in_central"], human(s["bytes_total"]),
                 human(s["bytes_not_in_central"]), s["n_without_provenance"], s["n_superseded"]))
    print("\nGRAND TOTAL not already in central: %s"
          % human(report["grand_total_bytes_not_in_central"]))
    print("wrote %s  (%.0fs)" % (out_path, time.time() - started))


if __name__ == "__main__":
    main()
