# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Summary of the fine-tuning arm over models and held-out scanners.

Run::

    PYTHONPATH=src:scripts python scripts/summarise_finetune.py \\
        --results . --out results/finetune_summary.json

Reads one ``finetune_<model>_<scanner>.json`` per model and held-out scanner. Each
model is averaged over its three held-out scanners, then over models:

1. fine-tuned minus frozen accuracy on the unseen scanner;
2. the pooled-minus-unseen gap after fine-tuning;
3. the share of the frozen gap that fine-tuning recovers, with a paired bootstrap interval.

1 and 2 carry a bootstrap interval over models and an exact two-sided sign test. The frozen
baseline is the frozen row of the same cell.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from representation_analysis.encoders import registry

MODELS = tuple(name for name in registry.PAPER_AUDIT if registry.get(name).fine_tuned)
"""The fifteen fine-tuned models; ``SD-DIFT`` is excluded."""

MACHINES = ("Aloka", "Voluson-E6", "Voluson-S10")

BOOTSTRAP = 10000
SEED = 61

RECOVERY_BOOTSTRAP = 20000
RECOVERY_SEED = 0


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cells",
        default="finetune_%s_%s.json",
        help="filename template per model and scanner",
    )
    parser.add_argument("--models", nargs="*", default=None, help="restrict to these models")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="summarise the cells present when some are missing",
    )
    return parser.parse_args()


def sign_test(successes: int, total: int) -> float:
    """Exact two-sided sign test."""
    if total == 0:
        return float("nan")
    tail = sum(math.comb(total, k) for k in range(successes, total + 1)) / 2**total
    return float(min(1.0, 2 * min(tail, 1 - tail + math.comb(total, successes) / 2**total)))


def interval(values: list[float]) -> dict:
    """Percentile bootstrap over models."""
    if not values:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(SEED)
    array = np.asarray(values, dtype=float)
    draws = rng.choice(array, size=(BOOTSTRAP, array.size), replace=True).mean(axis=1)
    return {
        "mean": float(array.mean()),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "n": int(array.size),
    }


def recovery_interval(before: list[float], after: list[float], names: list[str]) -> dict:
    """Paired percentile bootstrap over models for 1 - mean(after) / mean(before).

    Models are put in ``registry.PAPER_AUDIT`` order first, so the interval does not depend on
    the order the cells were read in.
    """
    if not before or len(before) != len(after):
        return {"point": None, "lo": None, "hi": None, "n_models": 0}
    rank = {name: position for position, name in enumerate(registry.PAPER_AUDIT)}
    order = sorted(range(len(names)), key=lambda i: (rank.get(names[i], len(rank)), names[i]))
    lhs = np.asarray([before[i] for i in order], dtype=float)
    rhs = np.asarray([after[i] for i in order], dtype=float)
    rng = np.random.default_rng(RECOVERY_SEED)
    index = rng.integers(0, lhs.size, size=(RECOVERY_BOOTSTRAP, lhs.size))
    draws = 1 - rhs[index].mean(axis=1) / lhs[index].mean(axis=1)
    return {
        "point": float(1 - rhs.mean() / lhs.mean()),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "n_models": int(lhs.size),
        "n_resamples": RECOVERY_BOOTSTRAP,
        "seed": RECOVERY_SEED,
    }


def cells(results: Path, cell_name: str, models: tuple) -> tuple[dict, list]:
    """Each (model, scanner) cell as {arm: row}, and the missing cells."""
    found, missing = {}, []
    for model in models:
        for machine in MACHINES:
            path = results / (cell_name % (model, machine))
            if not path.exists():
                missing.append("%s/%s" % (model, machine))
                continue
            rows = json.loads(path.read_text())["rows"]
            found[(model, machine)] = {row["arm"]: row for row in rows if row["encoder"] == model}
    return found, missing


def main() -> None:
    args = parse()
    models = tuple(args.models) if args.models else MODELS
    print("%d models | cells %s" % (len(models), args.cells), flush=True)
    found, missing = cells(args.results, args.cells, models)
    if missing and not args.allow_missing:
        raise SystemExit(
            "%d cell(s) missing: %s\nPass --allow-missing to summarise the rest."
            % (len(missing), ", ".join(missing))
        )

    per_model, incomplete = {}, []
    for model in models:
        mine = [found[(model, m)] for m in MACHINES if (model, m) in found]
        if len(mine) < len(MACHINES):
            incomplete.append(model)
        if not mine:
            continue
        gain = [c["finetune"]["unseen"] - c["frozen"]["unseen"] for c in mine]
        gap = [c["finetune"]["pooled"] - c["finetune"]["unseen"] for c in mine]
        gap_frozen = [c["frozen"]["pooled"] - c["frozen"]["unseen"] for c in mine]
        per_model[model] = {
            "n_machines": len(mine),
            "finetuned_minus_frozen_unseen": float(np.mean(gain)),
            "pooled_minus_unseen_after_finetune": float(np.mean(gap)),
            "pooled_minus_unseen_frozen": float(np.mean(gap_frozen)),
            "per_machine": {m: {"gain": g, "gap": p} for m, g, p in zip(MACHINES, gain, gap)},
        }

    def column(key):
        return [block[key] for block in per_model.values()]

    report = {
        "models": list(per_model),
        "n_models": len(per_model),
        "missing_cells": missing,
        "models_with_incomplete_machines": incomplete,
        "per_model": per_model,
    }

    for key, label in (
        ("finetuned_minus_frozen_unseen", "item1_finetuned_minus_frozen"),
        ("pooled_minus_unseen_after_finetune", "item3_gap_after_finetune"),
    ):
        values = column(key)
        wins = sum(1 for v in values if v > 0)
        report[label] = {
            **interval(values),
            "n_above_zero": wins,
            "sign_test_p": sign_test(wins, len(values)),
        }

    gap_before = column("pooled_minus_unseen_frozen")
    gap_after = column("pooled_minus_unseen_after_finetune")
    report["item3b_gap_frozen"] = {
        "mean": float(np.mean(gap_before)) if gap_before else None,
        "mean_after_finetune": float(np.mean(gap_after)) if gap_after else None,
        "share_recovered": (
            float((np.mean(gap_before) - np.mean(gap_after)) / np.mean(gap_before))
            if gap_before
            else None
        ),
    }
    report["item3_recovery_ci95_over_models"] = recovery_interval(
        gap_before, gap_after, list(per_model)
    )

    args.out.write_text(json.dumps(report, indent=1))

    print(
        "fine-tuning over %d model(s)%s\n"
        % (
            len(per_model),
            "" if not missing else "  [INCOMPLETE: %d cell(s) missing]" % len(missing),
        )
    )
    for label, title in (
        ("item1_finetuned_minus_frozen", "fine-tuned - frozen (unseen)"),
        ("item3_gap_after_finetune", "pooled - unseen after fine-tune"),
    ):
        b = report[label]
        print(
            "%-32s %+.4f  [%+.4f, %+.4f]  %d/%d  p=%.4g"
            % (title, b["mean"], b["lo"], b["hi"], b["n_above_zero"], b["n"], b["sign_test_p"])
        )
    share = report["item3_recovery_ci95_over_models"]
    print(
        "%-32s  %.3f  [%.3f, %.3f]"
        % ("share of the gap recovered", share["point"], share["lo"], share["hi"])
    )
    if missing:
        print("\nMISSING: %s" % ", ".join(missing))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
