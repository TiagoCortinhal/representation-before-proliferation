# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Plane accuracy on the external cohorts, against held-out FETAL PLANES patients.

Run::

    PYTHONPATH=src:scripts python scripts/run_external.py --target UCL \\
        --out results/external_ucl.json
    PYTHONPATH=src:scripts python scripts/run_external.py --target AFRICAN_PLANES \\
        --out results/external_african.json

The targets are UCL (another site) and the five-country cohort (another population). The plane
probe is trained on FETAL PLANES restricted to the planes the target shares (three for UCL, four
for the five-country cohort) and scored as balanced accuracy on held-out FETAL PLANES patients
and on the whole target, with one probe per patient-grouped fold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.cohorts.african import African
from representation_analysis.encoders import registry
from representation_analysis.experiments.transfer.external import INNER_FOLDS, SEED, inner_folds, reduce
from representation_analysis.cohorts.fp_labels import add_labels_argument, load_fp_labels
from representation_analysis.measures import ProbeSuite

FP_PLANE_TO_SHARED = {0: "brain", 1: "abdomen", 2: "femur", 3: "thorax"}
"""FETAL PLANES codes of the planes an external cohort also carries."""

SHARED_PLANES = {
    "UCL": ("brain", "abdomen", "femur"),
    "AFRICAN_PLANES": ("brain", "abdomen", "femur", "thorax"),
}
"""Shared planes per target.

The five-country cohort has 125 images each of brain, abdomen and femur and 75 of thorax (chance
0.2778). Each target uses its own shared set to match its measured drop."""

TARGETS = tuple(SHARED_PLANES)


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=TARGETS)
    parser.add_argument("--fp-cache", type=Path, default=paths.cohort_cache("FETAL_PLANES"))
    parser.add_argument("--target-cache", type=Path, default=None)
    parser.add_argument("--encoders", nargs="*", default=list(registry.PAPER_AUDIT))
    parser.add_argument("--width", default="full")
    parser.add_argument("--out", type=Path, required=True)
    add_labels_argument(parser)
    return parser.parse_args()


def source_labels(fp_cache: Path, target: str, labels: Path | None = None) -> tuple:
    """Return the FETAL PLANES mask, plane names and patients on the target's shared planes."""
    wanted = SHARED_PLANES[target]
    codes = [code for code, name in FP_PLANE_TO_SHARED.items() if name in wanted]
    stored, _ = load_fp_labels(fp_cache, labels)
    keep = np.isin(stored["plane"], codes)
    plane = np.array([FP_PLANE_TO_SHARED[int(code)] for code in stored["plane"][keep]])
    return keep, plane, np.asarray(stored["patient"])[keep]


def target_labels(target: str, cache: Path) -> tuple:
    """Return the target mask and plane names, mapped to the shared names where needed."""
    if target == "UCL":
        stored = np.load(cache / "ucl_frames.npz", allow_pickle=True)
        plane = np.asarray(stored["plane"]).astype(str)
    elif (cache / "afr_labels.npz").exists():
        stored = np.load(cache / "afr_labels.npz", allow_pickle=True)
        # Codes index this cohort's own names (0 is the abdomen here, the brain in FETAL PLANES).
        names = [str(v) for v in stored["plane_names"]]
        raw = [names[int(code)] for code in stored["plane"]]
        plane = np.array([African.plane_map.get(name.lower(), name.lower()) for name in raw])
    else:
        # Masked caches store plane strings in frames.npz, already in the shared vocabulary.
        with np.load(cache / "frames.npz", allow_pickle=False) as stored:
            raw = np.asarray(stored["plane"]).astype(str)
        plane = np.array([African.plane_map.get(name.lower(), name.lower()) for name in raw])
        unknown = sorted(set(plane) - set(African.plane_map.values()) - set(African.plane_map))
        if unknown:
            raise SystemExit(
                "%s/frames.npz has plane names this cohort does not define (%s)"
                % (cache, ", ".join(unknown))
            )
    keep = np.isin(plane, list(SHARED_PLANES[target]))
    if not keep.any():
        raise SystemExit("no target frame has a shared plane")
    return keep, plane[keep]


def features_for(
    encoder: str,
    fp_cache: Path,
    target_cache: Path,
    target: str,
    source_keep: np.ndarray,
    target_keep: np.ndarray,
) -> tuple | None:
    """Return both cohorts' features, None if a cache is missing, or a mismatch reason."""
    source_path = fp_cache / ("E_%s.npy" % encoder)
    target_path = target_cache / ("E_%s.npy" % encoder)
    if not source_path.exists() or not target_path.exists():
        return None
    source = np.load(source_path)[source_keep].astype(np.float32)
    held = np.load(target_path)
    if len(target_keep) != len(held):
        return "rows: cache holds %d, cohort lists %d" % (len(held), len(target_keep))
    held = held[target_keep].astype(np.float32)
    if source.shape[1] != held.shape[1]:
        return "width: %s has %d here and %d there" % (encoder, source.shape[1], held.shape[1])
    return source, held


def predictions_for(features: dict, plane: np.ndarray, patient: np.ndarray, width: str) -> dict:
    """Predict held-out source patients and the whole target with one probe per inner fold."""
    probe = ProbeSuite()
    everything = np.ones(len(plane), bool)
    folds = inner_folds(patient, everything)

    out = {}
    for name, (source, held) in features.items():
        identification = np.empty(len(plane), dtype=object)
        target_votes = []
        for fold in folds:
            train = everything & ~fold
            stacked = np.vstack([source, held])
            space = reduce(stacked, width, np.concatenate([train, np.zeros(len(held), bool)]))
            source_space, target_space = space[: len(source)], space[len(source) :]

            fitted = probe.fit(source_space[train], plane[train])
            identification[fold] = fitted.predict(source_space[fold])
            target_votes.append(fitted.predict(target_space))

        out[name] = {"id_pred": identification, "ood_pred": np.stack(target_votes)}
        print("    %-14s done" % name, flush=True)
    return out


def cohort_arm(
    features: dict, plane: np.ndarray, patient: np.ndarray, target_plane: np.ndarray, width: str
) -> dict:
    """Balanced plane accuracy per model on held-out source patients and on the target."""
    guesses = predictions_for(features, plane, patient, width)
    per_model = {}
    for encoder, entry in guesses.items():
        identification = float(ProbeSuite.balanced_accuracy(plane, entry["id_pred"]))
        ood = float(
            np.mean([ProbeSuite.balanced_accuracy(target_plane, votes) for votes in entry["ood_pred"]])
        )
        per_model[encoder] = {
            "id_balanced": identification,
            "ood_balanced": ood,
            "balanced_change": ood - identification,
        }
    return {
        "n_source": int(len(plane)),
        "n_target": int(len(target_plane)),
        "n_encoders": len(per_model),
        "per_model": per_model,
    }


def main() -> None:
    args = parse()
    target_cache = args.target_cache or paths.cohort_cache(args.target)
    source_keep, plane, patient = source_labels(args.fp_cache, args.target, args.labels)
    target_keep, target_plane = target_labels(args.target, target_cache)

    features, skipped = {}, {}
    for name in args.encoders:
        got = features_for(name, args.fp_cache, target_cache, args.target, source_keep, target_keep)
        if got is None:
            skipped[name] = "not cached in both cohorts"
        elif isinstance(got, str):
            skipped[name] = got
        else:
            features[name] = got

    print(
        "target %s | source %d frames on %d planes | target %d frames | %d encoders"
        % (args.target, len(plane), len(set(plane)), len(target_plane), len(features)),
        flush=True,
    )
    for name, why in skipped.items():
        print("  SKIPPED %-14s %s" % (name, why), flush=True)
    if not features:
        raise SystemExit("no encoder is cached in both cohorts")

    arm = cohort_arm(features, plane, patient, target_plane, args.width)
    report = {
        "design": __doc__,
        "target": args.target,
        "width": args.width,
        "inner_folds": INNER_FOLDS,
        "seed": SEED,
        "shared_planes": list(SHARED_PLANES[args.target]),
        "skipped": skipped,
        "arm": arm,
    }
    args.out.write_text(json.dumps(report, indent=1, default=str))

    print("\n%-14s %8s %8s %8s" % ("model", "source", "target", "change"))
    for name, row in arm["per_model"].items():
        print(
            "%-14s %8.4f %8.4f %+8.4f"
            % (name, row["id_balanced"], row["ood_balanced"], row["balanced_change"])
        )
    means = {
        key: float(np.mean([row[key] for row in arm["per_model"].values()]))
        for key in ("id_balanced", "ood_balanced", "balanced_change")
    }
    print(
        "%-14s %8.4f %8.4f %+8.4f"
        % ("mean", means["id_balanced"], means["ood_balanced"], means["balanced_change"])
    )
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
