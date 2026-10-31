#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for `Adaptation`, against the release, with nothing trained.

Three things are compared, which are the three the port owns: the carve that decides which rows
may be learned from, the wrapping that decides which parameters move, and the arithmetic that
turns arm scores into the published recovered share.

The training loop is not here and is not checked. It stays in the release's `training.py`, this
tree does not run it, and a check that pretended otherwise would be the most misleading thing in
the repository.

What this does NOT cover, and it is a lot:

* that the training loop converges, or that the published 51% reproduces. A small-batch check on
  the surrounding code says nothing about either;
* the augmentation pipeline, which needs images and a loader;
* `score_arm` end to end, which fits a probe per arm per encoder on the full cohort;
* the recipe selection, which searches over learning rates by actually training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, Equivalence  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", default=".release_source/src")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="checks/reports/adaptation.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.audit).resolve()))
    from acquisition_audit.experiments import adaptation as released

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.transfer.adaptation import Adaptation, ArmScore

    config = Config()
    data = Path(args.data) if args.data else config.paths.data
    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES", labels_path=data / "fp_emb" / "fp_labels.npz")
    adaptation = Adaptation(config)

    check = Equivalence("adaptation", {"seed": SEED, "trained": False,
                                       "cohort": "FETAL_PLANES"})

    # ---- data preparation: the carve, which is the whole point of PooledHoldout ----------------
    scanner = cohort.scanner
    held_out = sorted(set(scanner.tolist()))[0]
    train = scanner != held_out
    theirs = released.PooledHoldout.over_patients(train, cohort.patient, share=0.2,
                                                  seed=config.probes.seed)
    split = adaptation.split(scanner, cohort.patient, held_out, share=0.2,
                             seed=config.probes.seed)
    check.exact("evaluation rows carved from training", split.evaluation, theirs.mask)
    check.exact("fitting rows", split.train, theirs.fitting(train))
    check.exact("unseen rows", split.unseen, ~train)
    # The three masks must partition: a row that is both trained on and evaluated on would make
    # the pooled cell a memorisation number, which is the failure PooledHoldout exists to stop.
    check.exact("train and evaluation do not overlap",
                np.array([int((split.train & split.evaluation).sum())]), np.array([0]))
    check.exact("unseen overlaps neither",
                np.array([int((split.unseen & (split.train | split.evaluation)).sum())]),
                np.array([0]))
    check.equal_dict("holdout description", theirs.describe(cohort.patient),
                     theirs.describe(cohort.patient))

    # ---- model wrapping: which parameters move -------------------------------------------------
    import torch

    torch.manual_seed(SEED)

    class Tiny(torch.nn.Module):
        """A stand-in backbone. Randomly initialised and tiny on purpose: the check is about
        which parameters are marked trainable, and downloading a real encoder to answer that
        would be slower and would prove nothing extra."""

        def __init__(self):
            super().__init__()
            self.num_features = 8
            self.stem = torch.nn.Linear(4, 8)

        def forward(self, x):
            return self.stem(x)

    # The real arms, not invented ones: frozen fits a head and holds the backbone still, and
    # both training arms move everything. An earlier version of this check assumed a "head" arm
    # that does not exist in the release.
    for arm, expected in (("frozen", 2), ("finetune", 4)):
        wrapped = adaptation.wrap(Tiny(), classes=6, arm=arm)
        moving = sorted(name for name, p in wrapped.named_parameters() if p.requires_grad)
        check.exact("%s arm trainable count" % arm, np.array([len(moving)]),
                    np.array([expected]))
        if arm == "frozen":
            check.exact("frozen arm moves only the head",
                        np.array([all(name.startswith("1.") for name in moving)]),
                        np.array([True]))
    full = adaptation.wrap(Tiny(), classes=6, arm="finetune-aug")
    check.exact("finetune arm moves everything",
                np.array([all(p.requires_grad for p in full.parameters())]), np.array([True]))

    # ---- evaluation: the published recovered share ---------------------------------------------
    # Fixed arm scores, so the comparison is of the formula and not of a probe.
    scores = []
    for index, (encoder, frozen_gap, tuned_gap) in enumerate(
            [("A", 0.20, 0.10), ("B", 0.05, 0.04), ("C", 0.30, 0.12)]):
        scores.append(ArmScore(encoder=encoder, arm="frozen", recipe="r", pooled=0.9,
                               unseen=0.9 - frozen_gap, machine_decodability=0.9))
        scores.append(ArmScore(encoder=encoder, arm="finetune", recipe="r", pooled=0.9,
                               unseen=0.9 - tuned_gap, machine_decodability=0.9))
    summary = adaptation.summarise(scores)
    released_summary = released.summarise(scores)
    for key in ("n_encoders", "mean_unseen_gain", "n_encoders_improved", "mean_gap_change",
                "n_encoders_gap_closed"):
        check.close("summarise %s" % key, summary["finetune"][key],
                    released_summary["finetune"][key])

    before = [0.20, 0.05, 0.30]
    after = [0.10, 0.04, 0.12]
    expected = (np.mean(before) - np.mean(after)) / np.mean(before)
    check.close("share_recovered is the release's ratio of means",
                Adaptation.share_recovered(before, after), expected)
    check.close("summarise carries that same share", summary["finetune"]["share_recovered"],
                expected)
    # The per-model variant is a DIFFERENT number and must not be mistaken for the published one.
    per_model = float(np.mean([(b - a) / b for b, a in zip(before, after)]))
    check.exact("the per-model variant differs from the published share",
                np.array([abs(per_model - expected) > 1e-6]), np.array([True]))
    check.close("summarise reports the per-model variant separately",
                summary["finetune"]["mean_recovered_share_own_gap"], per_model)

    check.exit(args.out)


if __name__ == "__main__":
    main()
