#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is the content ranking stable across shared-basis width, or was 50 load-bearing?

**Where 50 came from: nowhere recorded.** `shared_subspace.py` declares `SHARED_WIDTH = 50` with
the docstring "Shared directions kept. The ladder's shared-50 arm uses the same width" -- which
points at an arm NAMED after the width, so the justification is circular. `PER_VIEW = 50` says only
"Columns each view contributes to the concatenation". There is no variance-explained figure, no
eigenvalue cutoff, no scree or elbow criterion, and no threshold anywhere in the module. It is an
inherited constant. No rationale is reconstructed here, because none exists to recover.

So the ranking is swept: shared widths **10, 20, 50, 100, 150**, views held at 150 components
throughout, five targets at each width. What matters is whether the ORDER survives --
brightness above scanner and operator, above plane, above sub-plane. If it holds, one width is
quoted and the sweep goes in the supplement. If the order changes with width, 50 was load-bearing
and the headline needs restating. This is the fixed-k problem one level up.

**THE RANDOM CONTROL IS DRAWN FROM THE 150-DIMENSIONAL VIEW AT EVERY WIDTH, AND THAT FIXES A
DEGENERACY IN THE EARLIER single_50 ARM.** A `k`-dimensional random subspace drawn from a
`k`-dimensional view is the whole view under a rotation, so probing it probes everything: at
view 50 / shared 50 the control is not a control at all. That is why the old single_50 row showed a
HIGHER random accuracy (plane 0.8344) than the single_150 row (0.7863) and a correspondingly
smaller margin. Here the view is always 150 and the control is always an orthonormal map from 150
down to the shared width, so control and shared basis have matched rank and the comparison means
the same thing at every rung. The old single_50 row is **not comparable** and is recorded as such.

Everything else matches the landed content ranking: single reduction, unwhitened, patient-grouped
folds, probes fitted on training rows only, chance-corrected as `(score - chance) / (1 - chance)`,
brightness by ridge with R^2 (whose no-information value is already 0).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
SHARED_WIDTHS = (10, 20, 50, 100, 150)
FOLDS = 5
PROBE = {"C": 0.1, "max_iter": 2000, "random_state": 0}
EXPECTED_ORDER = ("brightness", "scanner", "operator", "plane", "sub_plane")
"""The landed ordering, written down so the sweep can be scored against it rather than eyeballed."""


def orthonormal(matrix: np.ndarray) -> np.ndarray:
    basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if not len(singular):
        return np.zeros((matrix.shape[0], 0))
    return basis[:, :int((singular > 1e-10 * singular.max()).sum())]


def corrected(score: float, chance: float) -> float:
    return float((score - chance) / (1.0 - chance)) if chance < 1.0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--brightness", required=True)
    ap.add_argument("--widths", type=int, nargs="*", default=list(SHARED_WIDTHS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    cache = Path(args.cache)
    n = int(keep.sum())

    plane = stored["plane"][keep].astype(int)
    machine = stored["machine"][keep].astype(int)
    operator = stored["operator"][keep].astype(int)
    brain = stored["brain"][keep].astype(int)
    patient = stored["patient"][keep]
    operator_names = [str(x) for x in stored["op_names"]]
    named = operator != operator_names.index("Other")
    brightness = np.load(args.brightness)
    if len(brightness) != n:
        raise SystemExit("REFUSING: brightness has %d rows, cohort has %d" % (len(brightness), n))

    everything = np.ones(n, bool)
    targets = {
        "plane": {"kind": "class", "y": plane, "rows": everything},
        "scanner": {"kind": "class", "y": machine, "rows": everything},
        "operator": {"kind": "class", "y": operator, "rows": named},
        "sub_plane": {"kind": "class", "y": np.where(brain < 0, 0, brain), "rows": brain >= 0},
        "brightness": {"kind": "continuous", "y": brightness, "rows": everything},
    }
    for name, spec in targets.items():
        spec["chance"] = (0.0 if spec["kind"] == "continuous"
                          else 1.0 / len(np.unique(spec["y"][spec["rows"]])))

    missing = [e for e in ENCODERS if not (cache / ("E_%s.npy" % e)).exists()]
    if missing:
        raise SystemExit("REFUSING: no cache for %s" % missing)
    features = {e: np.load(cache / ("E_%s.npy" % e))[keep].astype(np.float32) for e in ENCODERS}
    folds = list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))
    print("n=%d, %d encoders, views at %d components, shared widths %s"
          % (n, len(ENCODERS), VIEW_WIDTH, args.widths), flush=True)

    record = {"design": __doc__, "n_rows": n, "view_width": VIEW_WIDTH,
              "shared_widths": list(args.widths), "folds": FOLDS,
              "shared_width_50_provenance": "NOT RECORDED. shared_subspace.py declares "
                                            "SHARED_WIDTH = 50 with a circular docstring (it "
                                            "points at an arm named after the width) and PER_VIEW "
                                            "= 50 with none. No variance-explained, eigenvalue "
                                            "cutoff, scree or threshold criterion exists in the "
                                            "module. It is an inherited constant.",
              "single_50_arm_status": "NOT COMPARABLE: a 50-dim random subspace drawn from a "
                                      "50-dim view is the whole view under a rotation, so its "
                                      "control probes everything. That is why its random accuracy "
                                      "(plane 0.8344) exceeded the 150-view arm's (0.7863).",
              "control": "orthonormal map from the 150-dim view down to the shared width, at "
                         "EVERY rung, so control and shared basis have matched rank throughout",
              "expected_order": list(EXPECTED_ORDER), "widths": {}}

    for width in args.widths:
        print("\n================ shared width %d" % width, flush=True)
        scores: dict = {t: {"shared": [], "random": []} for t in targets}
        for index, (train_idx, _) in enumerate(folds):
            train = np.zeros(n, bool)
            train[train_idx] = True
            rng = np.random.default_rng(args.seed * 1000 + index)

            views = {}
            for name in ENCODERS:
                rows = features[name][train].astype(np.float64)
                scaler = StandardScaler().fit(rows)
                reducer = PCA(min(VIEW_WIDTH, rows.shape[0], rows.shape[1]),
                              whiten=False, random_state=0).fit(scaler.transform(rows))
                views[name] = reducer.transform(
                    scaler.transform(features[name].astype(np.float64)))

            block = np.concatenate([views[name][train] for name in ENCODERS], axis=1)
            left, _, _ = np.linalg.svd(block, full_matrices=False)
            basis = left[:, :min(width, left.shape[1])]
            take = basis.shape[1]
            loadings = {name: np.linalg.lstsq(views[name][train], basis, rcond=None)[0]
                        for name in ENCODERS}
            # Control drawn from the 150-dim VIEW, never from the shared width: see the docstring.
            control = {name: orthonormal(rng.normal(size=(views[name].shape[1], take)))
                       for name in ENCODERS}

            shared = np.mean([views[name] @ loadings[name] for name in ENCODERS], axis=0)
            random_shared = np.mean([views[name] @ control[name] for name in ENCODERS], axis=0)

            for label, matrix in (("shared", shared), ("random", random_shared)):
                fitted = StandardScaler().fit(matrix[train])
                scaled = fitted.transform(matrix)
                for target, spec in targets.items():
                    mask_train = train & spec["rows"]
                    mask_test = (~train) & spec["rows"]
                    if mask_train.sum() < 10 or mask_test.sum() < 10:
                        continue
                    if spec["kind"] == "continuous":
                        model = Ridge(alpha=1.0, random_state=0).fit(
                            scaled[mask_train], spec["y"][mask_train])
                        scores[target][label].append(float(r2_score(
                            spec["y"][mask_test], model.predict(scaled[mask_test]))))
                    else:
                        model = LogisticRegression(**PROBE).fit(
                            scaled[mask_train], spec["y"][mask_train])
                        scores[target][label].append(float(balanced_accuracy_score(
                            spec["y"][mask_test], model.predict(scaled[mask_test]))))
            del views, block, left, basis, loadings, control, shared, random_shared
            gc.collect()
            print("  fold %d done" % (index + 1), flush=True)

        entry = {"shared_rank_used": take, "targets": {}}
        for target, spec in targets.items():
            if not scores[target]["shared"]:
                continue
            shared_mean = float(np.mean(scores[target]["shared"]))
            random_mean = float(np.mean(scores[target]["random"]))
            entry["targets"][target] = {
                "chance": spec["chance"],
                "shared_raw": shared_mean, "random_raw": random_mean,
                "shared_corrected": corrected(shared_mean, spec["chance"]),
                "random_corrected": corrected(random_mean, spec["chance"]),
                "margin": corrected(shared_mean, spec["chance"])
                          - corrected(random_mean, spec["chance"]),
                "per_fold_shared": scores[target]["shared"],
                "per_fold_random": scores[target]["random"]}
        order = sorted(entry["targets"], key=lambda t: -entry["targets"][t]["margin"])
        entry["observed_order"] = order
        entry["matches_expected_order"] = bool(order == list(EXPECTED_ORDER))
        record["widths"][str(width)] = entry
        print("  %-12s %8s %12s %12s %12s %12s"
              % ("target", "chance", "shared corr", "random corr", "MARGIN", "rank"))
        for position, target in enumerate(order, start=1):
            values = entry["targets"][target]
            print("  %-12s %8.4f %12.4f %12.4f %+12.4f %12d"
                  % (target, values["chance"], values["shared_corrected"],
                     values["random_corrected"], values["margin"], position))
        print("  order: %s  (matches expected: %s)" % (" > ".join(order),
                                                       entry["matches_expected_order"]))

    print("\n================ is the ordering stable across shared width?")
    print("  %-8s %6s %s" % ("width", "rank", "order by margin, highest first"))
    for width in args.widths:
        entry = record["widths"][str(width)]
        print("  %-8d %6d %s" % (width, entry["shared_rank_used"],
                                 " > ".join(entry["observed_order"])))
    stable = all(record["widths"][str(w)]["observed_order"]
                 == record["widths"][str(args.widths[0])]["observed_order"]
                 for w in args.widths)
    all_expected = all(record["widths"][str(w)]["matches_expected_order"] for w in args.widths)
    record["order_identical_across_widths"] = bool(stable)
    record["order_matches_expected_at_every_width"] = bool(all_expected)
    record["verdict"] = (
        "the ordering is IDENTICAL at every shared width: 50 was not load-bearing, quote one "
        "width and put the sweep in the supplement" if stable else
        "the ordering CHANGES with shared width: 50 was load-bearing and the headline must be "
        "restated with the width named and justified")
    print("\n  identical across widths: %s" % stable)
    print("  matches the expected order at every width: %s" % all_expected)
    print("  verdict: %s" % record["verdict"])

    print("\n  margin by target and width (the stability is in these numbers, not only the order)")
    print("  %-12s %s" % ("target", "".join("%12d" % w for w in args.widths)))
    for target in EXPECTED_ORDER:
        cells = []
        for width in args.widths:
            values = record["widths"][str(width)]["targets"].get(target)
            cells.append("%12.4f" % values["margin"] if values else "%12s" % "-")
        print("  %-12s %s" % (target, "".join(cells)))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("SHARED_WIDTH_SWEEP_DONE")


if __name__ == "__main__":
    main()
