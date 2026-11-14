#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E27 step 1: FETAL PLANES partners matched to each external cohort on n and plane mix.

One partner set per external cohort, 20 patient-disjoint draws each:

  UCL     424 frames, abdomen 130 / brain 159 / femur 135
  AFRICAN 340 frames, brain 115 / abdomen 112 / femur 113
  HC18    999 frames, brain only

Each draw takes, per plane, whole patients in random order until that plane's quota is reached,
skipping a patient whose block would overshoot -- E14's rule, the same as the balanced biometric
draws. So a draw matches the partner cohort's n and its plane mix exactly, and a patient's frames
of a plane are never split.

Counts, patient counts and digests only; nothing is analysed here. Every draw records its own
`indices_sha256` and the realised count per plane, so a draw that falls short of a quota says so
rather than being silently accepted.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
from pathlib import Path

import numpy as np

import frozen

import frame_lists

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")

TARGETS = {
    "UCL": {"abdomen": 130, "brain": 159, "femur": 135},
    "AFRICAN": {"brain": 115, "abdomen": 112, "femur": 113},
    "HC18": {"brain": 999},
}
WANTED = ("brain", "abdomen", "femur")


def main() -> None:
    ap = argparse.ArgumentParser(description="matched FETAL PLANES partners")
    ap.add_argument("--frames", default=str(S / "frame_lists" / "FETAL_PLANES.npz"))
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--out-dir", default=str(S / "frame_lists" / "FP_MATCHED"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    spec, paths, rows, patient, plane = frame_lists.read(args.frames)
    paths, rows = np.asarray(paths), np.asarray(rows, dtype=int)
    patient = np.asarray(patient).astype(str)
    plane = np.asarray(plane, dtype=int)
    vocabulary = [str(name) for name in spec["plane_vocabulary"]]
    code_of = {}
    for index, name in enumerate(vocabulary):
        for want in WANTED:
            if want in name.lower():
                code_of[want] = index
    available = {want: int(np.sum(plane == code_of[want])) for want in code_of}
    print("FETAL PLANES available per plane: %s" % available, flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"cohort_of_record": "FETAL_PLANES", "draws": int(args.draws),
              "seed": int(args.seed),
              "available_per_plane": available,
              "draw_method": "per plane, whole patients in a random permutation until the quota, "
                             "skipping a patient whose block would overshoot; the same rule as the "
                             "balanced biometric draws",
              "partners": {}}

    for cohort, quota in TARGETS.items():
        short = {name: count for name, count in quota.items()
                 if count > available.get(name, 0)}
        if short:
            raise SystemExit("REFUSING: FETAL PLANES cannot supply %s for %s" % (short, cohort))
        offset = sorted(TARGETS).index(cohort)
        rng = np.random.default_rng([args.seed, offset])
        blocks = {}
        for name, code in code_of.items():
            grouped = collections.defaultdict(list)
            for index in np.flatnonzero(plane == code):
                grouped[patient[index]].append(int(index))
            blocks[name] = {who: np.asarray(sorted(items)) for who, items in grouped.items()}

        details = []
        for number in range(args.draws):
            picked, realised = [], {}
            for name, want in quota.items():
                pool = blocks[name]
                order = rng.permutation(np.array(sorted(pool)))
                taken, chosen = 0, []
                for who in order:
                    block = pool[str(who)]
                    if taken + len(block) > want:
                        continue
                    chosen.append(block)
                    taken += len(block)
                    if taken >= want:
                        break
                got = np.sort(np.concatenate(chosen)) if chosen else np.empty(0, dtype=int)
                picked.append(got)
                realised[name] = int(len(got))
            drawn = np.sort(np.concatenate(picked))
            label = "%s_partner_%02d" % (cohort, number + 1)
            out_path = out_dir / ("%s.npz" % label)
            partner_spec = dict(spec)
            partner_spec.update({
                "cohort": "FP_MATCHED_%s" % label, "n": int(len(drawn)),
                "n_patients": int(len(set(patient[drawn].tolist()))),
                "derivation": "%s | MATCHED PARTNER for %s, draw %d of %d, quota %s, seed %d"
                              % (spec.get("derivation", ""), cohort, number + 1, args.draws,
                                 quota, args.seed)})
            frame_lists.write(str(out_path), partner_spec, paths[drawn], rows[drawn],
                              patient[drawn], plane[drawn])
            details.append({
                "label": label, "path": str(out_path), "n": int(len(drawn)),
                "per_plane_realised": realised,
                "quota_met": bool(all(realised[name] == quota[name] for name in quota)),
                "n_patients": int(len(set(patient[drawn].tolist()))),
                "indices_sha256": hashlib.sha256(
                    ",".join(str(int(i)) for i in drawn).encode()).hexdigest(),
                "file_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()})

        hood = frozen.neighbourhood(details[0]["n"], "mutual_knn")
        hood_five = {"k": 5, "chance": 5.0 / (details[0]["n"] - 1)}
        record["partners"][cohort] = {
            "quota": quota, "n_per_draw": details[0]["n"],
            "all_quotas_met": bool(all(entry["quota_met"] for entry in details)),
            "k": int(hood["k"]), "chance": float(hood["chance"]),
            "k5_sensitivity_chance": float(hood_five["chance"]),
            "patients_min": min(entry["n_patients"] for entry in details),
            "patients_max": max(entry["n_patients"] for entry in details),
            "draws_detail": details}
        print("%-8s n=%-5d quotas met %s | patients %d-%d | k=%d chance=%.5f | k=5 chance=%.5f"
              % (cohort, details[0]["n"],
                 record["partners"][cohort]["all_quotas_met"],
                 record["partners"][cohort]["patients_min"],
                 record["partners"][cohort]["patients_max"],
                 hood["k"], hood["chance"], hood_five["chance"]), flush=True)

    frozen.stamp(record, "FETAL_PLANES", int(len(paths)),
                 width=int(frozen.axis("analysis_space", "components")),
                 k=int(frozen.neighbourhood(int(len(paths)), "mutual_knn")["k"]),
                 chance=float(frozen.neighbourhood(int(len(paths)), "mutual_knn")["chance"]),
                 width_criterion="analysis_space_components",
                 extra={"item": "matched partners", "cohorts": list(TARGETS)})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", n_rows=int(len(paths)),
                                         extra={"item": "matched partners"})
    frozen.write_json(args.out, record)
    print("\nwrote %s" % args.out, flush=True)
    print("MATCHED_PARTNERS_DONE", flush=True)


if __name__ == "__main__":
    main()
