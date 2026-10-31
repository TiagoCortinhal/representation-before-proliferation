# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""End-to-end fine-tuning on FETAL PLANES and its effect on the unseen-scanner gap.

Run::

    PYTHONPATH=src:scripts python scripts/run_adaptation.py \\
        --masks masks --mask-frames cone_frames_all.json \\
        --encoders FetalCLIP --held-out "Voluson E6" \\
        --out finetune_FetalCLIP_Voluson-E6.json

One cell per model and held-out scanner. Frames are text-filled (``no-text``) as in the frozen
cache. The fine-tuned features are scored with the package's grouped probe, and the frozen
features under the same probe are the control. Needs a GPU.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from representation_analysis.config import paths
from representation_analysis.cohorts import CATCH_ALL
from representation_analysis.encoders import loading
from representation_analysis.experiments.transfer import adaptation
from representation_analysis.measures import ProbeSuite

CACHE = paths.cohort_cache("FETAL_PLANES")
DATASET = paths.cohort_root("FETAL_PLANES")

TRAINING_ARMS = ("finetune", "finetune-aug")
CONDITION = "no-text"


class RealMachines:
    """The three-machine sample (n = 12,058) without the 342-frame "Other" bucket.

    Machine codes are not renumbered, so ``held_out`` indexes the original name list.
    """

    def __init__(self, labels, restrict: bool = True) -> None:
        names = list(labels["mach_names"])
        machine = labels["machine"]
        self.restrict = restrict
        self.catch_all = names.index(CATCH_ALL) if CATCH_ALL in names else None
        self.keep = (
            machine != self.catch_all
            if restrict and self.catch_all is not None
            else np.ones(len(machine), bool)
        )
        self.rows = np.flatnonzero(self.keep)

    def __len__(self) -> int:
        return int(self.keep.sum())

    @property
    def dropped(self) -> int:
        return int((~self.keep).sum())

    def labels(self, labels) -> dict:
        """Restrict per-frame columns and pass name lists through."""
        n = len(labels["machine"])
        return {
            key: (
                np.asarray(labels[key])[self.rows]
                if np.asarray(labels[key]).shape[:1] == (n,)
                else labels[key]
            )
            for key in labels.files
        }

    def features(self, features: np.ndarray) -> np.ndarray:
        return features[self.rows]

    def paths(self, paths: list) -> list:
        return [paths[row] for row in self.rows] if paths else paths


def choose_held_out(names: list[str], counts: dict[str, int], requested: str | None) -> int:
    """Return the requested machine, else the smallest real one."""
    if requested:
        return names.index(requested)
    real = [index for index, name in enumerate(names) if name != CATCH_ALL]
    if not real:
        raise SystemExit("no machine outside the %r bucket" % CATCH_ALL)
    return min(real, key=lambda index: counts[names[index]])


def inner_fold_scorer(
    encoder_name: str,
    paths: list[str],
    plane: np.ndarray,
    machine: np.ndarray,
    patient: np.ndarray,
    held_out,
    probe: ProbeSuite,
    device: str,
    holdout=None,
    prepare=None,
):
    """Score one recipe on held-out patients inside the training machines.

    ``holdout`` excludes the pooled-evaluation patients from recipe selection.
    """
    from representation_analysis.experiments.transfer import training
    from representation_analysis.encoders import registry

    spec = registry.get(encoder_name)
    train = machine != held_out
    if holdout is not None:
        train = holdout.fitting(train)

    def fit_and_score(recipe, inner_patients):
        inner = np.isin(patient, inner_patients) & train
        adapted = training.fine_tune(
            spec,
            paths,
            plane,
            train & ~inner,
            recipe,
            device=device,
            augment=recipe.augment,
            prepare=prepare,
        ).features
        fitted = probe.fit(adapted[train & ~inner], plane[train & ~inner])
        return ProbeSuite.balanced_accuracy(plane[inner], fitted.predict(adapted[inner]))

    return fit_and_score


def shared_recipe(
    encoder_name: str,
    paths: list[str],
    plane: np.ndarray,
    machine: np.ndarray,
    patient: np.ndarray,
    held_out,
    probe: ProbeSuite,
    device: str,
    holdout=None,
    prepare=None,
) -> adaptation.Recipe:
    """Select one learning rate and epoch count per encoder for both training arms.

    Selection runs without augmentation, so the two arms differ only by augmentation.
    """
    scorer = inner_fold_scorer(
        encoder_name, paths, plane, machine, patient, held_out, probe, device, holdout, prepare
    )
    eligible = machine != held_out
    if holdout is not None:
        eligible = holdout.fitting(eligible)
    recipe = adaptation.select_recipe(scorer, patient[eligible], augment=False)
    print("  %s selected %s" % (encoder_name, recipe.label), flush=True)
    return recipe


def build_prepare(args):
    """Frame masking for the fine-tuner."""
    from representation_analysis.experiments.frames.detector_masks import MaskStore, masking_transform

    rows = [
        r for r in json.loads(Path(args.mask_frames).read_text()) if r["cohort"] == "FETAL_PLANES"
    ]
    index_of = {str(r["path"]): int(r["index"]) for r in rows}
    print(
        "masked fine-tuning: %d frames indexed, condition %r" % (len(index_of), CONDITION),
        flush=True,
    )
    return masking_transform(MaskStore(args.masks, "FETAL_PLANES"), index_of, CONDITION)


def training_arm(
    name: str,
    encoder_name: str,
    paths: list[str],
    plane: np.ndarray,
    machine: np.ndarray,
    recipe: adaptation.Recipe,
    held_out,
    device: str,
    holdout=None,
    prepare=None,
) -> tuple[np.ndarray, str]:
    """Fine-tune on the training machines, excluding ``holdout`` patients."""
    from representation_analysis.experiments.transfer import training
    from representation_analysis.encoders import registry

    spec = registry.get(encoder_name)
    recipe = replace(recipe, augment=name.endswith("aug"))
    train = machine != held_out
    fitting = holdout.fitting(train) if holdout is not None else train
    adapted = training.fine_tune(
        spec, paths, plane, fitting, recipe, device=device, augment=recipe.augment, prepare=prepare
    )
    return adapted.features, recipe.label


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="label file; default <cache>/fp_labels.npz (use the raw cache's for a masked one)",
    )
    parser.add_argument(
        "--masks",
        type=Path,
        required=True,
        help="mask store applied to frames during fine-tuning",
    )
    parser.add_argument(
        "--mask-frames",
        type=Path,
        required=True,
        help="frame list mapping a path to its mask index",
    )
    parser.add_argument(
        "--pooled-holdout",
        type=float,
        default=0.2,
        help="share of training patients held out of fine-tuning for the pooled score",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoders", nargs="*", default=None)
    parser.add_argument(
        "--arms", nargs="*", default=list(TRAINING_ARMS), choices=list(TRAINING_ARMS)
    )
    parser.add_argument(
        "--held-out",
        default=None,
        help="machine name to hold out; default is the smallest with enough data",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def frame_paths(dataset: Path, expected: int) -> list[str]:
    """Frame paths in cache order, checked against the cached row count."""
    from representation_analysis.cohorts.fetal_planes import FetalPlanes

    frames = FetalPlanes(dataset).cache_order()
    if len(frames) != expected:
        raise SystemExit(
            "frame list has %d rows but cached labels have %d" % (len(frames), expected)
        )
    return [str(path) for path in frames.paths]


def score_one_encoder(args, encoder, labels, paths, held_out, probe, sample, prepare=None):
    """Score the frozen control and every requested arm for one encoder."""
    plane, machine, patient = labels["plane"], labels["machine"], labels["patient"]
    frozen = sample.features(np.load(args.cache / f"E_{encoder}.npy").astype(np.float32))
    # One patient holdout per cell, shared by every arm including the frozen control.
    holdout = (
        adaptation.PooledHoldout.over_patients(
            machine != held_out, patient, share=args.pooled_holdout, seed=0
        )
        if args.pooled_holdout > 0
        else None
    )
    here = [
        adaptation.score_arm(
            encoder, "frozen", "n/a", frozen, plane, machine, patient, held_out, probe, holdout
        )
    ]
    selected = None
    for arm in args.arms:
        if selected is None:
            selected = shared_recipe(
                encoder,
                paths,
                plane,
                machine,
                patient,
                held_out,
                probe,
                args.device,
                holdout,
                prepare,
            )
        features, recipe = training_arm(
            arm,
            encoder,
            paths,
            plane,
            machine,
            selected,
            held_out,
            args.device,
            holdout,
            prepare,
        )
        here.append(
            adaptation.score_arm(
                encoder, arm, recipe, features, plane, machine, patient, held_out, probe, holdout
            )
        )
    for score in here:
        print(
            "%-14s %-13s pooled %.4f unseen %.4f gap %+.4f machine %.4f"
            % (
                score.encoder,
                score.arm,
                score.pooled,
                score.unseen,
                score.gap,
                score.machine_decodability,
            ),
            flush=True,
        )
    return here


def main() -> None:
    args = parse()
    label_file = args.labels or (args.cache / "fp_labels.npz")
    if not label_file.exists():
        raise SystemExit(
            "no label file at %s; pass --labels with the raw cache's fp_labels.npz" % label_file
        )
    print("labels from %s" % label_file, flush=True)
    labels = np.load(label_file, allow_pickle=True)
    names = list(labels["mach_names"])

    sample = RealMachines(labels)
    full = len(labels["machine"])
    labels = sample.labels(labels)
    print(
        "sample: %d of %d frames, %d dropped from %r (restrict=%s)"
        % (len(sample), full, sample.dropped, CATCH_ALL, sample.restrict),
        flush=True,
    )

    counts = {name: int((labels["machine"] == index).sum()) for index, name in enumerate(names)}
    held_out = choose_held_out(names, counts, args.held_out)
    print("machines", counts, "| holding out", names[held_out], flush=True)

    probe = ProbeSuite()
    encoders = args.encoders or sorted(path.stem[2:] for path in args.cache.glob("E_*.npy"))
    loading.require_loadable(encoders)
    paths = sample.paths(frame_paths(args.dataset, full))

    holdout_record = None
    if args.pooled_holdout > 0:
        probe_carve = adaptation.PooledHoldout.over_patients(
            labels["machine"] != held_out, labels["patient"], share=args.pooled_holdout, seed=0
        )
        holdout_record = probe_carve.describe(labels["patient"])

    scores: list[adaptation.ArmScore] = []
    for encoder in encoders:
        scores.extend(
            score_one_encoder(
                args, encoder, labels, paths, held_out, probe, sample, build_prepare(args)
            )
        )

    report = {
        "design": adaptation.__doc__,
        "probe": probe.label,
        "held_out_machine": names[held_out],
        "machine_counts": counts,
        "n": len(sample),
        "n_dropped_catch_all": sample.dropped,
        "restricted_to_real_machines": sample.restrict,
        "masks": str(args.masks),
        "condition": CONDITION,
        "pooled_holdout": (
            holdout_record
            if holdout_record
            else {"share": 0.0, "note": "pooled measured on rows the encoder trained on"}
        ),
        "arms": args.arms,
        "rows": [score.as_dict() for score in scores],
        "summary": adaptation.summarise(scores),
    }
    args.out.write_text(json.dumps(report, indent=1))
    print("\n" + json.dumps(report["summary"], indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
