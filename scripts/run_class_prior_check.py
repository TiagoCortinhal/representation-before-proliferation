#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is the untrained ring structure the class prior rather than the representation?

Run::

    PYTHONPATH=src:scripts python scripts/run_class_prior_check.py \\
        --oof out/task2_final/reports/radial_decoding \\
        --commit <hash> --out <folder>/class_prior_check.json

The on-frame figures show untrained twins with clear radial structure, and the obvious reading --
that an untrained filter bank already carries a scanner fingerprint -- is not the only one. The
probes are multinomial logistic regressions fitted with ``class_weight=None``
(``radial_decoding.py`` line 358 calls ``ProbeSuite.fit`` without one, and ``fit_linear`` defaults
to ``None``), and the targets are far from uniform. A probe with little usable signal minimises
its loss by predicting the majority class, so a weak arm can look structured while reading nothing
but the prior.

That has a signature, and this measures it WITHOUT refitting anything, from the stored out-of-fold
predictions:

* **predicted share minus true prevalence**, per class per ring. A probe reading the
  representation tracks the prevalence; a probe reading the prior over-predicts the majority class
  and under-predicts the rest. The majority excess is the single number to look at.
* **per-class recall**, per class per ring. Prior-leaning shows as recall near 1 on the majority
  class and near 0 on the minority ones, which balanced accuracy averages away into something that
  looks merely mediocre.
* **probability on the true class, split by whether the frame IS the majority class.** This is the
  quantity the figures paint. If the untrained panels are prior-driven, their brightness should be
  almost entirely carried by majority-class frames.

Reported for the trained pool and the untrained pool separately, both targets, every ring. This is
the BEFORE side of the class-weight check; the AFTER side needs a refit with
``class_weight="balanced"`` and is a separate job.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TRAINED = ("DINOv2-B_final", "DINOv2_final", "MAE-B_final", "Sup-ViT-B_final",
           "RAD-DINO_final", "ConvNeXt-B_third",
           "ResNet50_third")
UNTRAINED = ("random_DINOv2-B_s0_final", "random_DINOv2_s0_final", "random_MAE-B_s0_final",
             "random_RAD-DINO_s0_final", "random_ConvNeXt-B_s0_third",
             "random_ResNet50_s0_third")
TARGETS = ("scanner", "subplane")


def pool_table(store: dict, stems, target: str, labels: list) -> dict:
    """Per ring: prevalence, predicted share, recall and mean true-class probability per class.

    Pooled over the arms of one pool by concatenating their out-of-fold predictions. Pooling
    rather than averaging per-arm rates because the arms share the same frames and the same folds,
    so a concatenation is a larger sample of the same quantity and keeps the per-class counts
    large enough in the thin outer rings to be worth reporting.
    """
    present = [s for s in stems if s in store]
    if not present:
        return {}
    truth = store[present[0]][target]
    classes = sorted({str(v) for v in np.asarray(truth).tolist()})
    n_bins = store[present[0]]["%s_predicted" % target].shape[0]
    out = {"arms": present, "classes": classes, "per_bin": {}}

    truth = np.array([str(v) for v in np.asarray(truth).tolist()])
    for index in range(n_bins):
        got_true, got_predicted, got_probability = [], [], []
        for stem in present:
            block = store[stem]
            covered = np.asarray(block["%s_covered" % target][index], dtype=bool)
            if not covered.any():
                continue
            predicted = np.array(
                [str(v) for v in np.asarray(block["%s_predicted" % target][index]).tolist()])
            got_true.append(truth[covered])
            got_predicted.append(predicted[covered])
            got_probability.append(
                np.asarray(block["%s_probability" % target][index], dtype=np.float64)[covered])
        if not got_true:
            continue
        true_all = np.concatenate(got_true)
        predicted_all = np.concatenate(got_predicted)
        probability_all = np.concatenate(got_probability)

        entry = {"n": int(true_all.size), "per_class": {}}
        for name in classes:
            is_true = true_all == name
            is_predicted = predicted_all == name
            prevalence = float(is_true.mean())
            share = float(is_predicted.mean())
            entry["per_class"][name] = {
                "prevalence": round(prevalence, 4),
                "predicted_share": round(share, 4),
                "predicted_minus_prevalence": round(share - prevalence, 4),
                "recall": round(float((is_predicted & is_true).sum() / max(is_true.sum(), 1)), 4),
                "mean_probability_true_class": (
                    round(float(probability_all[is_true].mean()), 4) if is_true.any() else None)}
        majority = max(classes, key=lambda c: entry["per_class"][c]["prevalence"])
        entry["majority_class"] = majority
        entry["majority_excess"] = entry["per_class"][majority]["predicted_minus_prevalence"]
        recalls = [entry["per_class"][c]["recall"] for c in classes]
        entry["recall_spread"] = round(float(max(recalls) - min(recalls)), 4)
        # The quantity the figures paint, split by whether the frame is the majority class. If the
        # panels are prior-driven their brightness sits almost entirely on majority frames.
        on_majority = true_all == majority
        entry["mean_probability_majority_frames"] = (
            round(float(probability_all[on_majority].mean()), 4) if on_majority.any() else None)
        entry["mean_probability_other_frames"] = (
            round(float(probability_all[~on_majority].mean()), 4) if (~on_majority).any() else None)
        out["per_bin"][labels[index]] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial

    Config().apply_threads()
    labels = radial.bin_labels()

    store = {}
    for path in sorted(Path(args.oof).glob("*_oof.npz")):
        with np.load(path, allow_pickle=True) as got:
            store[path.stem[: -len("_oof")]] = {key: got[key] for key in got.files}
    if not store:
        raise SystemExit("no *_oof.npz in %s" % args.oof)

    record = {"commit": args.commit,
              "class_weight_in_these_runs": None,
              "where": ("radial_decoding.py calls ProbeSuite.fit(..., 'linear') with no "
                        "class_weight, and ProbeSuite.fit_linear defaults to None"),
              "reads": __doc__, "pools": {}}
    for pool, stems in (("trained", TRAINED), ("untrained", UNTRAINED)):
        record["pools"][pool] = {t: pool_table(store, stems, t, labels) for t in TARGETS}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))

    for target in TARGETS:
        print("\n=== %s ===" % target, flush=True)
        print("%-16s %-22s %-22s" % ("", "trained", "untrained"), flush=True)
        print("%-16s %-22s %-22s"
              % ("ring", "excess  spread  p_maj/p_oth", "excess  spread  p_maj/p_oth"), flush=True)
        for label in labels:
            line = "%-16s" % label
            for pool in ("trained", "untrained"):
                table = record["pools"][pool].get(target, {}).get("per_bin", {}).get(label)
                if not table:
                    line += " %-22s" % "-"
                    continue
                line += (" %+6.3f  %6.3f  %5.2f/%-5.2f"
                         % (table["majority_excess"], table["recall_spread"],
                            table["mean_probability_majority_frames"] or float("nan"),
                            table["mean_probability_other_frames"] or float("nan")))
            print(line, flush=True)
    print("\nwrote %s" % out, flush=True)


if __name__ == "__main__":
    main()
