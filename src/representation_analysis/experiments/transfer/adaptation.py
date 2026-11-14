# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Fine-tuning against the unseen-scanner gap, and the share of that gap it recovers.

The published claim this module carries is that end-to-end fine-tuning recovers 51 per cent of
the pooled-minus-unseen gap, with a 95 per cent interval of 0.37 to 0.63 over the fifteen models
the arm covers. Three decisions decide what that number means, and all three are easy to get
wrong in a way no output makes visible, so they are stated here rather than left in the code.

**The reference arm is the frozen row of the same cell, not the paper's frozen number.** A cell
is one model and one held-out scanner, and it carries its frozen control scored on the same rows,
by the same probe, under the same patient carve. Measurement is what settled this: scoring the
adapted model against the published frozen number gave +0.130 where the matched control gave
+0.067, and the difference was the training recipe rather than the adaptation. The share recovered
divides one quantity in a cell by another quantity in the same cell for exactly that reason.

**Every arm is read through its features, never through its own classification head.** The
paper's claim is about representations, the frozen arm has no head to match against, and a
fine-tuned model read through its head would be scored on the head as well. One consequence is
worth naming because it looks like a missing arm: with the backbone frozen, a trained linear head
cannot move the features, so a head-only arm scored this way IS the frozen arm. The released code
has no such arm and none is added here, since an arm that is identical to the control by
construction would appear in a table as a measurement.

**Pooled accuracy is read off patients the encoder never trained on.** :class:`PooledHoldout`
carves a fifth of the training-scanner patients out before anything is fitted. Without the carve
the encoder is fine-tuned on every training-scanner row and the probe then reads images the
encoder has already seen: pooled was at or above 0.99 in 31 of 33 fine-tuned cells and in none of
33 frozen ones. That inflates pooled, so it inflates the pooled-minus-unseen gap, which is the
quantity the whole experiment is about. Every arm, the frozen control included, shares one carve,
because a control scored on a different sample is not a control.

The gradient itself lives in :mod:`representation_analysis.training`, which the refactor plan
moves into ``encoders.py``; this module composes it and declares none of its constants. Nothing
below trains anything on import, and the one method that does need a GPU says so.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ...config import CATCH_ALL, Config
from .training import BATCH, WORKERS, Augmentation, FrameDataset


REFERENCE_ARM = "frozen"
"""The arm every other arm is measured against. See the module docstring."""

TRAINING_ARMS = ("finetune", "finetune-aug")
"""The two arms that move weights. They differ by the augmentation and by nothing else."""

ARMS = (REFERENCE_ARM,) + TRAINING_ARMS

HEAD_PREFIXES = ("head", "fc", "classifier", "1.")
"""Name prefixes that belong to the head rather than the backbone.

``1.`` is here because :meth:`Adaptation.wrap` builds a ``Sequential`` of backbone then head, so
the head's parameters are named ``1.weight`` and ``1.bias``. A prefix list rather than an index
test because a caller may wrap a model that already carries its own named head."""

LEARNING_RATES = (1e-5, 1e-4, 1e-3)
EPOCHS = (8, 20)
INNER_FOLDS = 3
"""The recipe grid, and the fraction of training patients the inner fold holds out.

Searched per model rather than once for all of them. A single shared recipe made two encoders look
like counterexamples when they were only under-tuned.
"""

HEAD_LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
"""The head's rate and the decay, which the recipe does not reach.

Only the encoder's rate is selected on the inner fold. The head is a fresh linear layer in every
arm and at every rate, so searching over its rate as well would spend the grid on the one part of
the model no reported number is read through.
"""

POOLED_HOLDOUT_SHARE = 0.2
"""Share of training-scanner PATIENTS carved out of the fine-tuning, not merely out of the probe."""

CELL_SCANNERS = ("Aloka", "Voluson-E6", "Voluson-S10")
"""The three held-out scanners, spelled as the cell FILENAMES spell them.

Hyphens, where the cohort's own ``machine_names`` carry spaces: ``Voluson E6``. The summary reads
cells by name and the experiment holds out by code, so the two spellings never meet, and
substituting one for the other silently finds no cells rather than failing.
"""

MODEL_BOOTSTRAP = 10000
MODEL_BOOTSTRAP_SEED = 61
RECOVERY_BOOTSTRAP = 20000
RECOVERY_SEED = 0
"""Resamples and seeds for the intervals over MODELS.

These are not patient intervals and :class:`~representation_analysis.resampling.Resampler` is not
used for them: its estimators delete a group of patients, and the unit here is the model, of which
there are fifteen. The recovery interval keeps the second pair because it was published under them
and reproducing a printed interval means reproducing its resampling. At the two decimals the paper
prints, the two pairs agree.
"""


@dataclass(frozen=True)
class Recipe:
    """One fine-tuning configuration, selected per model on an inner fold."""

    learning_rate: float
    epochs: int
    augment: bool = False

    @property
    def label(self) -> str:
        return "lr=%g, epochs=%d%s" % (self.learning_rate, self.epochs,
                                       ", aug" if self.augment else "")


@dataclass(frozen=True)
class ArmScore:
    """One arm on one encoder: the three numbers a cell reports."""

    encoder: str
    arm: str
    recipe: str
    pooled: float
    unseen: float
    machine_decodability: float

    @property
    def gap(self) -> float:
        """What the unseen scanner costs. The quantity the experiment is about."""
        return self.pooled - self.unseen

    def as_dict(self) -> dict:
        record = asdict(self)
        record["gap"] = self.gap
        return record

    @classmethod
    def from_dict(cls, record: dict) -> ArmScore:
        """Rebuild from a stored row, so a run split across jobs summarises as one.

        ``gap`` is recomputed from the other two fields rather than read back. A stored value that
        disagreed with them would otherwise be preferred silently, and the gap is the number the
        recovered share is a ratio of.
        """
        return cls(**{name: record[name] for name in
                      ("encoder", "arm", "recipe", "pooled", "unseen", "machine_decodability")})


@dataclass(frozen=True)
class PooledHoldout:
    """Whole patients carved out of the fine-tuning, shared by every arm of a cell."""

    mask: np.ndarray
    share: float
    seed: int

    @classmethod
    def over_patients(cls, train: np.ndarray, groups: np.ndarray,
                      share: float = POOLED_HOLDOUT_SHARE, seed: int = 0) -> PooledHoldout:
        """Draw whole patients from the training-scanner rows.

        Membership is tested against a Python set of the drawn names rather than with
        :func:`numpy.isin`. The two agree here and the set is what the released code used; the
        patient labels are object-dtype strings loaded from the label file, and a change of
        membership test is a change of which patients the pooled cell is read off.
        """
        patients = np.unique(groups[train])
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(patients, max(1, int(round(share * len(patients)))),
                                replace=False).tolist())
        return cls(mask=train & np.array([g in chosen for g in groups]), share=share, seed=seed)

    def fitting(self, train: np.ndarray) -> np.ndarray:
        """The rows the encoder and the probe are both allowed to learn from."""
        return train & ~self.mask

    def describe(self, groups: np.ndarray) -> dict:
        return {"share": self.share, "seed": self.seed,
                "evaluation_rows": int(self.mask.sum()),
                "evaluation_patients": int(len(np.unique(groups[self.mask])))}


@dataclass(frozen=True)
class Split:
    """Which rows train, which are held out of training, and which are the unseen machine.

    Three masks rather than two, because the pooled cell needs rows the ENCODER never saw and not
    merely rows the probe never fitted on. Holding patients out of the probe alone leaves the
    probe reading images the fine-tuned encoder has already memorised: measured over 33 cells,
    pooled was at least 0.99 in 31 of them after fine-tuning and in none of 33 frozen. That
    inflates pooled, and so inflates the pooled-minus-unseen gap, which is the quantity the
    recovered share is computed from.
    """

    train: np.ndarray
    evaluation: np.ndarray
    unseen: np.ndarray

    @property
    def counts(self) -> dict:
        return {"train": int(self.train.sum()), "evaluation": int(self.evaluation.sum()),
                "unseen": int(self.unseen.sum())}


class Adaptation:
    """Data preparation, model wrapping and evaluation for the fine-tuning experiment.

    The training loop itself is not reimplemented here. It lives in the release's ``training.py``
    and nothing in this repository runs it: the fine-tuning results were produced on GPUs that
    are not part of this tree's reach, and a loop nobody runs is a loop nobody can keep correct.
    What is ported is everything around it, which is what decides whether the numbers mean what
    they claim: which rows may be learned from, which parameters move, and how an arm is scored
    against its own control.
    """

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.probes = self.config.probes

    # ---- data preparation ---------------------------------------------------------------------

    def split(self, machine: np.ndarray, groups: np.ndarray, held_out, share: float = 0.2,
              seed: int | None = None) -> Split:
        """The three masks, with whole patients carved out of training before anything is fitted.

        Every arm, the frozen control included, must be given the SAME carve. Two arms scored on
        different evaluation rows are not comparable, and the difference between them would be
        read as an effect of adaptation.
        """
        seed = self.probes.seed if seed is None else seed
        unseen = machine == held_out
        train = ~unseen
        holdout = PooledHoldout.over_patients(train, groups, share=share, seed=seed)
        return Split(train=holdout.fitting(train), evaluation=holdout.mask, unseen=unseen)

    # ---- model wrapping -----------------------------------------------------------------------

    @staticmethod
    def trainable(module, arm: str) -> list:
        """The parameter names an arm is allowed to move, in a fixed order.

        Returned as names rather than tensors so that two wrappings can be compared without
        running anything, which is the only comparison available while no training may happen.
        """
        if arm not in ARMS:
            raise KeyError("%s is not one of %s" % (arm, sorted(ARMS)))
        names = [name for name, parameter in module.named_parameters()]
        if arm == REFERENCE_ARM:
            # The frozen control still fits a HEAD; what it does not do is move the backbone.
            # Returning nothing here would describe an arm that learns nothing at all, which is
            # not the control the paper compares against.
            return [name for name in names if name.startswith(HEAD_PREFIXES)]
        # Both training arms move everything. The release builds one optimiser with two parameter
        # groups, the backbone at the recipe's learning rate and the head at 1e-3, so the head is
        # not frozen in a fine-tuning arm either; the arms differ by augmentation, not by which
        # parameters are allowed to move.
        return names

    def wrap(self, backbone, classes: int, arm: str = "head"):
        """A backbone with a linear head, with only the arm's parameters left requiring grad."""
        import torch

        width = getattr(backbone, "num_features", None)
        if width is None:
            raise AttributeError("the backbone does not state num_features; it cannot be wrapped")
        head = torch.nn.Linear(int(width), int(classes))
        wrapped = torch.nn.Sequential(backbone, head)
        allowed = set(self.trainable(wrapped, arm))
        for name, parameter in wrapped.named_parameters():
            parameter.requires_grad_(name in allowed)
        return wrapped

    # ---- evaluation ------------------------------------------------------------------------------

    @staticmethod
    def share_recovered(gap_before, gap_after) -> float:
        """The published definition: a ratio of MEANS over models, which is the printed 51%.

        ``(mean(gap_before) - mean(gap_after)) / mean(gap_before)``, exactly as
        ``summarise_phase2.py`` computes ``item3b_gap_frozen/share_recovered``. The two gaps are
        pooled-minus-unseen before and after fine-tuning, one entry per model.

        This is NOT the mean of each model's own recovered share. The two differ whenever the
        models' frozen gaps differ in size, because a ratio of means weights every model by its
        gap while a mean of ratios weights them equally, and the published number is the former.
        An earlier version of this port computed the latter and would have changed the headline.
        """
        before = np.asarray([v for v in np.atleast_1d(gap_before) if np.isfinite(v)],
                            dtype=float)
        after = np.asarray([v for v in np.atleast_1d(gap_after) if np.isfinite(v)], dtype=float)
        if not before.size or not after.size or abs(float(before.mean())) < 1e-12:
            return float("nan")
        return float((before.mean() - after.mean()) / before.mean())

    @staticmethod
    def recovered_share_own_gap(frozen: ArmScore, adapted: ArmScore) -> float:
        """One model's own recovered share, which is a different quantity from the published one.

        ``(frozen.gap - adapted.gap) / frozen.gap`` for a single encoder. Useful for asking which
        models recover and which do not, and wrong for the headline: averaging these over models
        gives every model equal weight, where :meth:`share_recovered` weights each by the size of
        the gap it had to close. Kept separate and named differently so the two cannot be
        confused at a call site.
        """
        if not np.isfinite(frozen.gap) or abs(frozen.gap) < 1e-12:
            return float("nan")
        return float((frozen.gap - adapted.gap) / frozen.gap)

    @staticmethod
    def exact_sign_test(successes: int, total: int) -> float:
        """Exact two-sided sign test. Ties are excluded by the caller."""
        if total == 0:
            return float("nan")
        from math import comb
        tail = sum(comb(total, i) for i in range(min(successes, total - successes) + 1))
        return float(min(1.0, 2.0 * tail / (2 ** total)))

    @staticmethod
    def bootstrap_interval(values: list[float], n_bootstrap: int = MODEL_BOOTSTRAP,
                           seed: int = MODEL_BOOTSTRAP_SEED) -> dict:
        """Percentile bootstrap confidence interval over models."""
        if not values:
            return {"mean": None, "lo": None, "hi": None, "n": 0}
        rng = np.random.default_rng(seed)
        arr = np.asarray(values, dtype=float)
        draws = rng.choice(arr, size=(n_bootstrap, arr.size), replace=True).mean(axis=1)
        return {
            "mean": float(arr.mean()),
            "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)),
            "n": int(arr.size),
        }

    @staticmethod
    def recovery_interval(before: list[float], after: list[float],
                          names: list[str] | None = None,
                          n_bootstrap: int = RECOVERY_BOOTSTRAP,
                          seed: int = RECOVERY_SEED) -> dict:
        """Paired percentile bootstrap over models for 1 - mean(after) / mean(before)."""
        if not before or len(before) != len(after):
            return {"point": None, "lo": None, "hi": None, "n_models": 0}
        if names is not None:
            from ...encoders.declarations import PAPER_AUDIT
            rank = {name: pos for pos, name in enumerate(PAPER_AUDIT)}
            order = sorted(range(len(names)), key=lambda i: (rank.get(names[i], len(rank)), names[i]))
            lhs = np.asarray([before[i] for i in order], dtype=float)
            rhs = np.asarray([after[i] for i in order], dtype=float)
        else:
            lhs = np.asarray(before, dtype=float)
            rhs = np.asarray(after, dtype=float)
        rng = np.random.default_rng(seed)
        index = rng.integers(0, lhs.size, size=(n_bootstrap, lhs.size))
        draws = 1.0 - rhs[index].mean(axis=1) / lhs[index].mean(axis=1)
        return {
            "point": float(1.0 - rhs.mean() / lhs.mean()),
            "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)),
            "n_models": int(lhs.size),
            "n_resamples": n_bootstrap,
            "seed": seed,
        }

    @classmethod
    def load_cells(cls, cells_dir: Path,
                   models: tuple[str, ...] | list[str] | None = None) -> list[dict]:
        """Load all cell JSONs from cells_dir matching cell_*.json or finetune_*.json."""
        import json
        files = sorted(cells_dir.glob("cell_*.json"))
        if not files:
            files = sorted(cells_dir.glob("*.json"))
        records = []
        for path in files:
            try:
                record = json.loads(path.read_text())
                if "rows" in record:
                    if models is None or record.get("encoder") in models:
                        records.append(record)
            except Exception:
                continue
        return records

    def summarise_sweep(self, cells_dir: Path,
                        models: list[str] | None = None,
                        arms: tuple[str, ...] = TRAINING_ARMS,
                        allow_missing: bool = True) -> dict:
        """Summarise the full fine-tuning sweep across models and held-out scanners."""
        from ...encoders import registry
        if models is None:
            target_models = [name for name in registry.PAPER_AUDIT if registry.get(name).fine_tuned]
        else:
            target_models = list(models)

        records = self.load_cells(cells_dir, target_models)
        by_arm_cell: dict[str, dict[tuple[str, str], dict]] = {}
        for r in records:
            arm = r.get("arm")
            enc = r.get("encoder")
            machine = r.get("held_out_filename_spelling", r.get("held_out_machine", "").replace(" ", "-"))
            if not arm or not enc or not machine:
                continue
            by_arm_cell.setdefault(arm, {})[(enc, machine)] = r

        summary: dict = {
            "cells_dir": str(cells_dir),
            "n_cells_loaded": len(records),
            "target_models": target_models,
            "arms": {},
        }

        for arm in arms:
            cells_map = by_arm_cell.get(arm, {})
            model_gains, model_gap_after, model_gap_frozen, evaluated_models = [], [], [], []
            cell_details = []

            for m in target_models:
                m_cells = [cells_map[(m, scan)] for scan in CELL_SCANNERS if (m, scan) in cells_map]
                if not m_cells:
                    continue
                gains_m, after_m, frozen_m = [], [], []
                for cell in m_cells:
                    frozen_row = next((r for r in cell["rows"] if r["arm"] == REFERENCE_ARM), None)
                    adapted_row = next((r for r in cell["rows"] if r["arm"] == arm), None)
                    if frozen_row is None or adapted_row is None:
                        continue
                    gain = adapted_row["unseen"] - frozen_row["unseen"]
                    gap_a = adapted_row.get("gap", adapted_row["pooled"] - adapted_row["unseen"])
                    gap_f = frozen_row.get("gap", frozen_row["pooled"] - frozen_row["unseen"])
                    gains_m.append(gain)
                    after_m.append(gap_a)
                    frozen_m.append(gap_f)
                    cell_details.append({
                        "encoder": m,
                        "scanner": cell.get("held_out_machine"),
                        "arm": arm,
                        "frozen_unseen": frozen_row["unseen"],
                        "adapted_unseen": adapted_row["unseen"],
                        "unseen_gain": gain,
                        "frozen_gap": gap_f,
                        "adapted_gap": gap_a,
                        "gap_change": gap_a - gap_f,
                    })

                if gains_m:
                    model_gains.append(float(np.mean(gains_m)))
                    model_gap_after.append(float(np.mean(after_m)))
                    model_gap_frozen.append(float(np.mean(frozen_m)))
                    evaluated_models.append(m)

            n_models = len(evaluated_models)
            n_improved = sum(g > 0 for g in model_gains)
            n_gap_closed = sum((a - f) < 0 for a, f in zip(model_gap_after, model_gap_frozen))

            rec_ci = self.recovery_interval(model_gap_frozen, model_gap_after, evaluated_models)
            gain_ci = self.bootstrap_interval(model_gains)
            gap_after_ci = self.bootstrap_interval(model_gap_after)
            gap_frozen_ci = self.bootstrap_interval(model_gap_frozen)
            sign_p = self.exact_sign_test(n_improved, n_models)

            summary["arms"][arm] = {
                "n_models": n_models,
                "n_cells": len(cells_map),
                "recovered_share": rec_ci,
                "unseen_gain": {
                    **gain_ci,
                    "n_improved": n_improved,
                    "sign_test_p": sign_p,
                },
                "gap_after": gap_after_ci,
                "gap_frozen": gap_frozen_ci,
                "n_gap_closed": n_gap_closed,
                "per_model": {
                    evaluated_models[i]: {
                        "unseen_gain": model_gains[i],
                        "gap_frozen": model_gap_frozen[i],
                        "gap_after": model_gap_after[i],
                        "recovered_share_own_gap": (
                            (model_gap_frozen[i] - model_gap_after[i]) / model_gap_frozen[i]
                            if abs(model_gap_frozen[i]) > 1e-12 else float("nan")
                        ),
                    }
                    for i in range(n_models)
                },
                "cell_details": cell_details,
            }

        return summary

    def summarise(self, scores: list, reference: str = "frozen") -> dict:
        """Each arm against the recipe-matched reference, per encoder and then over encoders."""
        by_encoder: dict = {}
        for score in scores:
            by_encoder.setdefault(score.encoder, {})[score.arm] = score

        arms = sorted({score.arm for score in scores} - {reference})
        summary: dict = {}
        for arm in arms:
            deltas, gaps, shares = [], [], []
            for block in by_encoder.values():
                if arm not in block or reference not in block:
                    continue
                deltas.append(block[arm].unseen - block[reference].unseen)
                gaps.append(block[arm].gap - block[reference].gap)
                shares.append(self.recovered_share_own_gap(block[reference], block[arm]))
            finite = [s for s in shares if np.isfinite(s)]
            published = self.share_recovered(
                [block[reference].gap for block in by_encoder.values()
                 if reference in block and arm in block],
                [block[arm].gap for block in by_encoder.values()
                 if reference in block and arm in block])
            summary[arm] = {
                "n_encoders": len(deltas),
                "mean_unseen_gain": float(np.mean(deltas)) if deltas else float("nan"),
                "n_encoders_improved": int(sum(d > 0 for d in deltas)),
                "mean_gap_change": float(np.mean(gaps)) if gaps else float("nan"),
                "n_encoders_gap_closed": int(sum(g < 0 for g in gaps)),
                "share_recovered": published,
                "mean_recovered_share_own_gap": float(np.mean(finite)) if finite
                else float("nan"),
            }
        summary["reference"] = reference
        summary["note"] = (
            "Every arm is measured against a recipe-matched frozen control, never against the "
            "paper's frozen number: the difference between those two is the training recipe, "
            "not the adaptation.")
        return summary


# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class AdaptationAnalysis(Analysis):
    """Fine-tuning against the unseen-scanner gap, and the share of that gap it recovers."""
    name = "adaptation"
    design = "Fine-tuning against the unseen-scanner gap, and the share of that gap it recovers."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=2,
        description="adaptation needs plane/patient/machine for unseen-scanner gap analysis"
    )

    def __init__(
        self,
        config: Config | None = None,
        cells_dir: Path | None = None,
        cohort: str = "FETAL_PLANES",
    ) -> None:
        super().__init__(config)
        self.cells_dir = cells_dir
        self.cohort = cohort

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cells-dir", type=Path, default=None,
                            help="Directory containing cell_*.json records (default: data/sweeps/finetune_cells)")
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--models", nargs="*", default=None,
                            help="Restrict to specified encoders")
        parser.add_argument("--arm", choices=("all", "finetune", "finetune-aug"), default="all",
                            help="Training arm to evaluate (default: all)")
        parser.add_argument("--allow-missing", action="store_true", default=True,
                            help="Summarise present cells even if incomplete")
        parser.add_argument("--out", type=Path, default=None,
                            help="Output JSON path")

    def run(self, labels=None, features: dict | None = None, encoders: list | None = None,
            cells_dir: Path | None = None, arm: str = "all", models: list[str] | None = None,
            out: Path | None = None, allow_missing: bool = True, **kwargs) -> dict:
        import json
        target_cells_dir = cells_dir or self.cells_dir
        if target_cells_dir is None:
            # Check standard data locations
            candidates = [
                self.config.data_dir / "sweeps" / "finetune_cells",
                self.config.data_dir / "finetune_cells",
                Path("data/sweeps/finetune_cells"),
            ]
            for c in candidates:
                if c.exists() and any(c.glob("*.json")):
                    target_cells_dir = c
                    break
            if target_cells_dir is None:
                target_cells_dir = candidates[0]

        arms = TRAINING_ARMS if arm == "all" else (arm,)
        adapter = Adaptation(self.config)
        results = adapter.summarise_sweep(
            cells_dir=target_cells_dir,
            models=models or encoders,
            arms=arms,
            allow_missing=allow_missing,
        )
        results["cohort"] = self.cohort

        if out is not None:
            out = Path(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2))
            tmp.replace(out)

        return results
