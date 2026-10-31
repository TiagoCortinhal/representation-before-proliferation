#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""N1: what each masking condition costs, and what it removes.

Run::

    PYTHONPATH=src:scripts python scripts/run_robustness_row.py \
        --status rev8_cone_status_FETAL_PLANES.json --mask-frames cone_frames_all.json \
        --out results/robustness_row.json

Four inputs of the same frames differing only in what is shown:

====================  =========  ==========
condition             caption    margin
====================  =========  ==========
``full`` (raw)        present    present
``no-text``           REMOVED    present
``sector-keep-text``  present    BLANKED
``cone-only``         REMOVED    BLANKED
====================  =========  ==========

Two frame sets, because the margin conditions are not defined everywhere. The cone extractor
returns the whole frame on a ``degraded`` or ``failed`` status, so blanking the margin is a no-op
there, and the share of such frames differs four-fold across scanners -- which would make the
margin arms a comparison of scanners as much as of conditions. So ``full`` and ``no-text`` are
reported on every frame, and all four are reported again on the ``ok`` subset where a sector was
genuinely found. The dropped share is reported per scanner rather than pooled.

Every cell is the paper's convention: n = 12,058 with the catch-all machine dropped,
patient-grouped folds, logistic probe at C = 0.1 on the full embedding, balanced accuracy, and
purity chance-corrected against what a random other-patient neighbour would share.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.legacy import environment, paths
from representation_analysis.legacy.encoders import registry
from representation_analysis.legacy.experiments import stitching
from representation_analysis.legacy.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.legacy.probing import GroupedProbe, NestedProbe, balanced_accuracy
from representation_analysis.legacy.spaces import restricted

CONDITIONS = {
    "full": "fp_emb",
    "no-text": "fp_emb_notext",
    "sector-keep-text": "fp_emb_sector",
    "cone-only": "fp_emb_masked",
}
ALL_FRAME_CONDITIONS = ("full", "no-text")
OK_ONLY = ("full", "no-text", "sector-keep-text", "cone-only")
NEIGHBOURS = 10
NEIGHBOUR_WIDTH = 150
"""Neighbourhoods are computed on 150 whitened components; probes on the full embedding."""


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=paths.cache_root())
    parser.add_argument(
        "--status",
        type=Path,
        required=True,
        help="the cone-status file for the cohort, one per cohort: "
        "rev8_cone_status_FETAL_PLANES.json for FETAL PLANES, and the AFRICAN_PLANES and "
        "UCL files for the others. REPRODUCE.md named rev9_mask_status.json, which does not exist",
    )
    parser.add_argument(
        "--mask-frames",
        type=Path,
        required=True,
        help="cone_frames_all.json, for the mask-index to path join",
    )
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--k", type=int, default=NEIGHBOURS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--penalty",
        type=float,
        default=0.1,
        help="C for every probe; 0.1 is the convention fixed on 5 October",
    )
    parser.add_argument(
        "--nested-c",
        action="store_true",
        help="select C per fold on an inner split instead of fixing it",
    )
    environment.add_thread_argument(parser)
    add_labels_argument(parser)
    return parser.parse_args()


def frame_status(status_file: Path, mask_frames: Path, cache: Path) -> np.ndarray:
    """Per-frame cone status, in the embedding cache's row order.

    The status list is written in mask-index order and carries no path, so it is joined through
    ``cone_frames_all.json`` rather than assumed to be aligned. The machine column is then checked
    against the cache's own, because a silent misalignment here would put one scanner's statuses on
    another's frames and the ``ok`` subset would be quietly wrong.
    """
    rows = [r for r in json.loads(mask_frames.read_text()) if r["cohort"] == "FETAL_PLANES"]
    by_index = {int(r["index"]): r for r in rows}
    statuses = json.loads(status_file.read_text())["frames"]
    if len(statuses) != len(rows):
        raise SystemExit("status has %d frames but the listing has %d" % (len(statuses), len(rows)))

    with np.load(cache / "frames.npz", allow_pickle=False) as stored:
        order = [str(p) for p in stored["path"]]
        machine = np.asarray(stored["machine"]).astype(str)
    position = {str(by_index[i]["path"]): i for i in by_index}

    out, declared = [], []
    for path in order:
        index = position[path]
        out.append(statuses[index]["status"])
        declared.append(statuses[index]["machine"])
    agree = float((np.asarray(declared) == machine).mean())
    if agree < 1.0:
        raise SystemExit(
            "status and cache disagree on the machine of %.2f%% of frames; the join "
            "is wrong" % (100.0 * (1.0 - agree))
        )
    return np.asarray(out)


def purity(rows: np.ndarray, values: np.ndarray, patient: np.ndarray, k: int) -> float:
    """Chance-corrected neighbourhood purity, on the paper's NEIGHBOURHOOD space.

    The convention splits by measure, which is easy to get wrong and was: held-out probes run on
    the full embedding, neighbourhoods on 150 whitened components. Computing purity on the full
    embedding instead inflates it -- 0.838 against 0.743 for the scanner -- and moves the count of
    models whose scanner purity exceeds their plane purity from 14 to 13.
    """
    found = stitching.neighbours_outside_group(
        stitching.whitened(rows, NEIGHBOUR_WIDTH), patient, k
    )
    chance = stitching.chance_factor_rates({"f": values}, patient)["f"]
    return stitching.purity(found, values, chance)["corrected"]


def leave_one_machine_out(
    rows: np.ndarray,
    plane: np.ndarray,
    machine: np.ndarray,
    patient: np.ndarray,
    probe: GroupedProbe,
) -> tuple[float, dict]:
    """Pooled out-of-fold accuracy on the machine each probe never saw, and the per-machine cells.

    The pooled value scores every row once, by the probe that never saw its machine, then takes one
    balanced accuracy over all rows. The per-machine cells are returned beside it because the two
    conventions differ -- a per-machine mean weights a small machine like a large one -- and mixing
    them has caused a retraction in this project before.
    """
    prediction = np.empty_like(plane)
    per_machine = {}
    for held in np.unique(machine):
        train = machine != held
        fitted = probe.fit(rows[train], plane[train])
        prediction[~train] = fitted.predict(rows[~train])
        per_machine[str(held)] = float(balanced_accuracy(plane[~train], prediction[~train]))
    return balanced_accuracy(plane, prediction), per_machine


def random_split_like_a_machine(
    rows: np.ndarray,
    plane: np.ndarray,
    machine: np.ndarray,
    patient: np.ndarray,
    probe: GroupedProbe,
    draws: int = 10,
    seed: int = 0,
) -> dict:
    """What a held-out set of the same size costs when its patients are chosen at random.

    The operator row has had this reference from the start; the unseen-scanner row has not. Some
    of the 0.152 is simply the cost of training on fewer patients and testing on unseen ones, and
    without this control the whole of it is attributed to the scanner. For each machine the draw
    matches its PATIENT count, not its row count, because the probe is patient-grouped.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for held in np.unique(machine):
        size = int(len(np.unique(patient[machine == held])))
        scores = []
        for _ in range(draws):
            chosen = set(rng.choice(np.unique(patient), size, replace=False).tolist())
            mask = np.array([p in chosen for p in patient])
            if mask.all() or not mask.any():
                continue
            fitted = probe.fit(rows[~mask], plane[~mask])
            scores.append(float(balanced_accuracy(plane[mask], fitted.predict(rows[mask]))))
        out[str(held)] = {
            "mean": float(np.mean(scores)),
            "sd": float(np.std(scores)),
            "patients_held": size,
            "draws": len(scores),
        }
    out["mean_over_machines"] = float(
        np.mean([v["mean"] for k, v in out.items() if isinstance(v, dict)])
    )
    return out


def pooled_by_fold(
    rows: np.ndarray, plane: np.ndarray, patient: np.ndarray, probe: GroupedProbe, folds: int = 5
) -> list[float]:
    """Balanced accuracy on each held-out fold separately, for the spread across splits."""
    unique = np.unique(patient)
    out = []
    for fold in range(folds):
        held = np.isin(patient, unique[fold::folds])
        if held.all() or not held.any():
            continue
        fitted = probe.fit(rows[~held], plane[~held])
        out.append(float(balanced_accuracy(plane[held], fitted.predict(rows[held]))))
    return out


def cell(
    rows: np.ndarray,
    plane: np.ndarray,
    machine: np.ndarray,
    patient: np.ndarray,
    probe: GroupedProbe,
    k: int,
) -> dict:
    pooled = balanced_accuracy(plane, probe.out_of_fold(rows, plane, patient))
    unseen, per_machine = leave_one_machine_out(rows, plane, machine, patient, probe)
    by_fold = pooled_by_fold(rows, plane, patient, probe)
    control = random_split_like_a_machine(rows, plane, machine, patient, probe)
    return {
        "scanner_decodability": balanced_accuracy(
            machine, probe.out_of_fold(rows, machine, patient)
        ),
        "plane_pooled": pooled,
        "plane_pooled_by_fold": by_fold,
        "plane_pooled_sd_over_folds": float(np.std(by_fold)),
        "plane_unseen_scanner": unseen,
        "plane_unseen_by_machine": per_machine,
        "plane_unseen_per_machine_mean": float(np.mean(list(per_machine.values()))),
        "unseen_scanner_decrease": pooled - unseen,
        "random_patient_split_same_size": control,
        "random_split_mean": control["mean_over_machines"],
        "decrease_from_a_random_split": pooled - control["mean_over_machines"],
        "decrease_beyond_a_random_split": control["mean_over_machines"] - unseen,
        "scanner_purity": purity(rows, machine, patient, k),
        "plane_purity": purity(rows, plane, patient, k),
        "purity_space": "%d whitened components" % NEIGHBOUR_WIDTH,
        "probe_space": "full embedding",
        "n_rows": int(len(rows)),
    }


def dropped_shares(status: np.ndarray, machine: np.ndarray) -> dict:
    out = {"all": float((status != "ok").mean())}
    for name in sorted(set(machine.tolist())):
        here = machine == name
        out[name] = float((status[here] != "ok").mean())
    return out


def main() -> None:
    args = parse()
    environment.require_single_thread(args.allow_threads)
    labels, provenance = load_fp_labels(args.root / CONDITIONS["no-text"], args.labels)
    keep = restricted(labels, include_catch_all=False)
    names = [str(v) for v in labels["mach_names"]]
    plane = labels["plane"][keep].astype(int)
    machine = np.asarray([names[c] for c in labels["machine"][keep]])
    patient = np.asarray(labels["patient"])[keep].astype(str)

    status = frame_status(args.status, args.mask_frames, args.root / CONDITIONS["no-text"])[keep]
    ok = status == "ok"
    probe = (
        NestedProbe(width=None) if args.nested_c else GroupedProbe(width=None, penalty=args.penalty)
    )

    report = {
        "design": __doc__,
        "provenance": {"environment": environment.describe()},
        "labels": provenance.as_json(),
        "probe": probe.label,
        "n_all_frames": int(keep.sum()),
        "n_ok_frames": int(ok.sum()),
        "k": args.k,
        "status_counts": {s: int((status == s).sum()) for s in sorted(set(status.tolist()))},
        "dropped_share_not_ok": dropped_shares(status, machine),
        "all_frames": {},
        "ok_frames": {},
    }
    print(
        "n %d | ok %d (%.1f%%) | dropped per scanner %s"
        % (
            keep.sum(),
            ok.sum(),
            100.0 * ok.mean(),
            {k: round(v, 4) for k, v in report["dropped_share_not_ok"].items()},
        ),
        flush=True,
    )

    for name in args.encoders:
        for arm, subset, bucket in (
            ("all", np.ones(len(plane), bool), "all_frames"),
            ("ok", ok, "ok_frames"),
        ):
            wanted = ALL_FRAME_CONDITIONS if arm == "all" else OK_ONLY
            for condition in wanted:
                path = args.root / CONDITIONS[condition] / ("E_%s.npy" % name)
                if not path.exists():
                    continue
                rows = np.load(path).astype(np.float32)[keep][subset]
                block = cell(rows, plane[subset], machine[subset], patient[subset], probe, args.k)
                report[bucket].setdefault(condition, {})[name] = block
            print("  %-14s %-5s done" % (name, arm), flush=True)

    for bucket in ("all_frames", "ok_frames"):
        summary = {}
        for condition, per_model in report[bucket].items():
            first = next(iter(per_model.values()))
            # average only the scalar cells; the per-fold list and per-machine dict are
            # aggregated explicitly below, because averaging them is not defined
            summary[condition] = {
                f: float(np.mean([b[f] for b in per_model.values()]))
                for f, v in first.items()
                if isinstance(v, (int, float)) and f != "n_rows"
            }
            summary[condition]["plane_pooled_sd_over_folds_mean"] = float(
                np.mean([b["plane_pooled_sd_over_folds"] for b in per_model.values()])
            )
            summary[condition]["plane_unseen_by_machine"] = {
                machine: float(
                    np.mean([b["plane_unseen_by_machine"][machine] for b in per_model.values()])
                )
                for machine in first["plane_unseen_by_machine"]
            }
            decrease = np.array([b["unseen_scanner_decrease"] for b in per_model.values()])
            # Two different things, and the first name was wrong for what it held: the SPREAD of
            # the per-model values, and a bootstrap CONFIDENCE INTERVAL of their mean. The paper
            # quotes the second; shipping the first under a "ci95" name invited the confusion.
            summary[condition]["unseen_scanner_decrease_percentile_range_over_models"] = [
                float(np.percentile(decrease, 2.5)),
                float(np.percentile(decrease, 97.5)),
            ]
            rng = np.random.default_rng(0)
            boot = [
                decrease[rng.integers(0, len(decrease), len(decrease))].mean() for _ in range(2000)
            ]
            summary[condition]["unseen_scanner_decrease_bootstrap_ci95_of_the_mean"] = [
                float(np.percentile(boot, 2.5)),
                float(np.percentile(boot, 97.5)),
            ]
            summary[condition]["unseen_scanner_decrease_sd_over_models"] = float(np.std(decrease))
            summary[condition]["models_with_a_decrease"] = int((decrease > 0).sum())
            beyond = np.array([b["decrease_beyond_a_random_split"] for b in per_model.values()])
            summary[condition]["decrease_beyond_a_random_split_mean"] = float(beyond.mean())
            summary[condition]["models_with_a_decrease_beyond_random"] = int((beyond > 0).sum())
            wins = [m for m, b in per_model.items() if b["scanner_purity"] > b["plane_purity"]]
            summary[condition]["scanner_purity_exceeds_plane"] = len(wins)
            summary[condition]["exceptions"] = sorted(set(per_model) - set(wins))
            summary[condition]["n_models"] = len(per_model)
            summary[condition]["n_rows"] = next(iter(per_model.values()))["n_rows"]
        report[bucket + "_summary"] = summary

    args.out.write_text(json.dumps(report, indent=1))
    for bucket in ("all_frames", "ok_frames"):
        print("\n=== %s ===" % bucket)
        print(
            "%-18s %8s %8s %8s %8s %8s %8s"
            % ("condition", "scan-dec", "plane", "unseen", "drop", "scan-pur", "plane-pur")
        )
        for condition, b in report[bucket + "_summary"].items():
            print(
                "%-18s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f"
                % (
                    condition,
                    b["scanner_decodability"],
                    b["plane_pooled"],
                    b["plane_unseen_scanner"],
                    b["unseen_scanner_decrease"],
                    b["scanner_purity"],
                    b["plane_purity"],
                )
            )
    print("\nwrote %s" % args.out)


if __name__ == "__main__":
    main()
