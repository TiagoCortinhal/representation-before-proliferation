#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What the shared subspace ENCODES, and whether the residual carries anything. Unwhitened.

Three things in one pass, all on the single-reduced unwhitened basis.

**1. The residual claim, recomputed.** "The residual falls below a rank-matched random subspace for
0 of 16 models across 8 targets" came from the doubly-whitened archived run, whose random control
has now been measured collapsing under whitening: on plane the control fell to 0.4619 whitened
against 0.7863 unwhitened, which inflated every shared-minus-random margin in that run from ~+0.14
to ~+0.42. The residual claim shares that control and is therefore unsupported, not merely
imprecise. Reported here per MODEL and per TARGET rather than as a headline count.

**2. Everything chance-corrected as well as raw.** Scanner chance is 0.3333 and plane 0.1667, so
raw balanced accuracies are not comparable across targets. Corrected as
`(accuracy - chance) / (1 - chance)`, the width-50 shared basis gives 0.996 scanner against 0.914
plane with the random control at 0.745 and 0.744 -- an asymmetry of 0.082, far smaller than the raw
gap of 0.069 against 0.142 suggests when read without correction.

**3. Brightness, defined here because nothing caches it.** `fp_labels.npz` carries only
brain / machine / operator / patient / plane / train, and the only brightness artefacts on the host
belong to a different project (`fetal_mc2vae`). So it is computed in one CPU pass and the
definition is recorded, because it is the first thing a reviewer will question:

    brightness(frame) = mean 8-bit grey level over the pixels the no-text mask RETAINS

read from the native frame, converted to single-channel grey by PIL, before any resize. Text pixels
are excluded because FETAL PLANES burns the scanner name into the image and it is legible by OCR in
97.2% of Voluson S10 frames -- including them would make brightness a partial scanner label by
construction, which is exactly the confound the measurement is meant to test for. The mask store is
opened with an EXPLICIT cohort name, never the default.

Brightness is continuous, so it is probed by ridge regression and scored by R^2 out of fold, with
Spearman rho beside it. R^2 already has 0 as its no-information value, so its raw and
chance-corrected columns are identical and the table says so rather than leaving a blank.

**Residual, exactly.** For each encoder the residual is the part of its own reduced view orthogonal
to the span of its loadings into the shared basis -- `view - (view @ B) @ B.T` with `B` an
orthonormal basis for the loadings at their MEASURED rank, not their column count, because a
rank-deficient map otherwise strips more directions than it spans. Its rank-matched control is a
random orthonormal map to the same number of dimensions. Everything is fitted on training rows only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.detector_masks import masking_transform

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH = 150
SHARED_WIDTH = 50
FOLDS = 5
PROBE = {"C": 0.1, "max_iter": 2000, "random_state": 0}


def orthonormal(matrix: np.ndarray) -> np.ndarray:
    basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if not len(singular):
        return np.zeros((matrix.shape[0], 0))
    rank = int((singular > 1e-10 * singular.max()).sum())
    return basis[:, :rank]


def brightness_pass(paths: list, store, index_of: dict, out_path: Path) -> np.ndarray:
    """Mean retained-pixel grey level per frame. Cached, because it is a 12k-image read."""
    if out_path.exists():
        values = np.load(out_path)
        print("brightness read from %s (%d rows)" % (out_path, len(values)), flush=True)
        return values
    masked = masking_transform(store, index_of, "no-text")
    values = np.empty(len(paths), dtype=np.float64)
    for position, path in enumerate(paths):
        # `masking_transform` takes and returns a PIL Image, not an array: it calls fill_flat on
        # the image. Converting to grey BEFORE masking keeps the fill value on the same scale.
        frame = Image.open(path).convert("L")
        kept = np.asarray(masked(frame, path), dtype=np.float64)
        # `masking_transform` zeroes the text region. Averaging over the whole array would then
        # make brightness depend on how MUCH was masked, which is scanner-specific, so the mean is
        # taken over retained pixels only.
        retained = kept > 0
        values[position] = float(kept[retained].mean()) if retained.any() else float("nan")
        if position % 2000 == 0:
            print("  brightness %d/%d" % (position, len(paths)), flush=True)
    if not np.isfinite(values).all():
        raise SystemExit("REFUSING: %d frames produced no retained pixels"
                         % int((~np.isfinite(values)).sum()))
    np.save(out_path, values)
    print("brightness computed: mean %.2f sd %.2f range %.1f-%.1f, wrote %s"
          % (values.mean(), values.std(), values.min(), values.max(), out_path), flush=True)
    return values


def corrected(score: float, chance: float) -> float:
    return float((score - chance) / (1.0 - chance)) if chance < 1.0 else float("nan")


def score_target(kind: str, train_x, train_y, test_x, test_y) -> tuple:
    if kind == "continuous":
        model = Ridge(alpha=1.0, random_state=0).fit(train_x, train_y)
        predicted = model.predict(test_x)
        rho = float(spearmanr(predicted, test_y).statistic)
        return float(r2_score(test_y, predicted)), rho
    model = LogisticRegression(**PROBE).fit(train_x, train_y)
    return float(balanced_accuracy_score(test_y, model.predict(test_x))), float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--brightness-cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    cache = Path(args.cache)
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort(args.cohort, labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)

    missing = [n for n in ENCODERS if not (cache / ("E_%s.npy" % n)).exists()]
    if missing:
        raise SystemExit(
            "REFUSING: no cache for %s. The archived GCCA FILTERED missing encoders out silently "
            "and published 15 of 16; MOFO was the one it dropped." % missing)
    print("all %d encoder caches present" % len(ENCODERS), flush=True)

    with np.load(cache / "frames.npz", allow_pickle=True) as stored_frames:
        all_paths = np.array([str(p) for p in stored_frames["path"]])
    paths = list(all_paths[keep])

    # EXPLICIT cohort on both, never the FETAL_PLANES default: that default is the defect that
    # failed 32 HC18 dense cells and three external twin jobs.
    store = source.masks(Path(args.masks), args.cohort)
    index_of = source.frame_index(args.listing, args.cohort)
    brightness = brightness_pass(paths, store, index_of, Path(args.brightness_cache))

    stored = np.load(Path(args.labels), allow_pickle=True)
    plane = stored["plane"][keep].astype(int)
    machine = stored["machine"][keep].astype(int)
    operator = stored["operator"][keep].astype(int)
    brain = stored["brain"][keep].astype(int)
    operator_names = [str(x) for x in stored["op_names"]]
    named_operator = operator != operator_names.index("Other")
    patient = stored["patient"][keep]

    targets = {
        "plane": {"kind": "class", "y": plane, "rows": np.ones(len(plane), bool)},
        "scanner": {"kind": "class", "y": machine, "rows": np.ones(len(plane), bool)},
        "operator": {"kind": "class", "y": operator, "rows": named_operator},
        "sub_plane": {"kind": "class", "y": np.where(brain < 0, 0, brain), "rows": brain >= 0},
        "brightness": {"kind": "continuous", "y": brightness, "rows": np.ones(len(plane), bool)},
    }
    for name, spec in targets.items():
        spec["chance"] = (0.0 if spec["kind"] == "continuous"
                          else 1.0 / len(np.unique(spec["y"][spec["rows"]])))
        print("target %-11s %-10s n=%-6d chance %.4f"
              % (name, spec["kind"], int(spec["rows"].sum()), spec["chance"]), flush=True)

    features = {n: np.load(cache / ("E_%s.npy" % n))[keep].astype(np.float32) for n in ENCODERS}
    folds = list(GroupKFold(FOLDS).split(np.zeros(len(patient)), groups=patient))

    # accumulator[source][target] -> list of per-fold (score, rho)
    sources = ["shared", "shared_random"] + ["residual_%s" % n for n in ENCODERS] \
        + ["residual_random_%s" % n for n in ENCODERS]
    acc = {s: {t: [] for t in targets} for s in sources}
    residual_ranks = {}

    for index, (train_idx, _) in enumerate(folds):
        train = np.zeros(len(patient), dtype=bool)
        train[train_idx] = True
        rng = np.random.default_rng(2000 + index)

        views_train, views_test = {}, {}
        for name in ENCODERS:
            rows = features[name][train].astype(np.float64)
            scaler = StandardScaler().fit(rows)
            reducer = PCA(min(VIEW_WIDTH, rows.shape[0], rows.shape[1]),
                          whiten=False, random_state=0).fit(scaler.transform(rows))
            views_train[name] = reducer.transform(scaler.transform(rows))
            views_test[name] = reducer.transform(
                scaler.transform(features[name][~train].astype(np.float64)))

        block = np.concatenate([views_train[n] for n in ENCODERS], axis=1)
        left, _, _ = np.linalg.svd(block, full_matrices=False)
        basis = left[:, :min(SHARED_WIDTH, left.shape[1])]
        loadings = {n: np.linalg.lstsq(views_train[n], basis, rcond=None)[0] for n in ENCODERS}

        blocks = {"shared": (
            np.mean([views_train[n] @ loadings[n] for n in ENCODERS], axis=0),
            np.mean([views_test[n] @ loadings[n] for n in ENCODERS], axis=0))}
        random_shared = {n: orthonormal(rng.normal(size=loadings[n].shape)) for n in ENCODERS}
        blocks["shared_random"] = (
            np.mean([views_train[n] @ random_shared[n] for n in ENCODERS], axis=0),
            np.mean([views_test[n] @ random_shared[n] for n in ENCODERS], axis=0))

        for name in ENCODERS:
            span = orthonormal(loadings[name])
            residual_ranks[name] = int(views_train[name].shape[1] - span.shape[1])
            blocks["residual_%s" % name] = (
                views_train[name] - (views_train[name] @ span) @ span.T,
                views_test[name] - (views_test[name] @ span) @ span.T)
            control = orthonormal(rng.normal(size=(views_train[name].shape[1],
                                                   residual_ranks[name])))
            blocks["residual_random_%s" % name] = (views_train[name] @ control,
                                                   views_test[name] @ control)

        for source_name, (block_train, block_test) in blocks.items():
            scaler = StandardScaler().fit(block_train)
            scaled_train, scaled_test = scaler.transform(block_train), scaler.transform(block_test)
            for target, spec in targets.items():
                mask_train = spec["rows"][train]
                mask_test = spec["rows"][~train]
                if mask_train.sum() < 10 or mask_test.sum() < 10:
                    continue
                acc[source_name][target].append(score_target(
                    spec["kind"],
                    scaled_train[mask_train], spec["y"][train][mask_train],
                    scaled_test[mask_test], spec["y"][~train][mask_test]))
        print("  fold %d done" % (index + 1), flush=True)

    def bootstrap_interval(scores: np.ndarray, chance: float, draws: int = 20000,
                           seed: int = 0) -> tuple:
        """Percentile bootstrap over the FOLDS, on the chance-corrected scale.

        Five folds is a small sample and the interval is wide; that is the honest width, not a
        reason to report the point estimate alone. Resampling folds rather than rows is what the
        design supports -- the rows inside a fold are not exchangeable across patients.
        """
        rng = np.random.default_rng(seed)
        draws_matrix = rng.choice(scores, size=(draws, len(scores)), replace=True)
        corrected_draws = (draws_matrix.mean(axis=1) - chance) / (1.0 - chance)
        return (float(np.quantile(corrected_draws, 0.025)),
                float(np.quantile(corrected_draws, 0.975)))

    def summarise(source_name: str, target: str) -> dict:
        values = acc[source_name][target]
        if not values:
            return {}
        scores = np.array([v[0] for v in values])
        chance = targets[target]["chance"]
        low, high = bootstrap_interval(scores, chance)
        return {"raw_mean": float(scores.mean()), "raw_sd": float(scores.std(ddof=1)),
                "corrected_mean": corrected(float(scores.mean()), chance),
                "chance": chance, "n_folds": len(values),
                # THE SAMPLE IS KEPT. Standing rule from 31 Oct: any statistic we might later want
                # an interval on keeps its per-fold values, because an interval cannot be
                # reconstructed from a mean and an sd after the fact.
                "per_fold": [float(v) for v in scores],
                "corrected_ci95": [low, high],
                "spearman_per_fold": [float(v[1]) for v in values],
                "spearman_mean": float(np.nanmean([v[1] for v in values]))}

    record = {"design": __doc__, "encoders": list(ENCODERS),
              "brightness_definition": "mean 8-bit grey level over pixels RETAINED by the no-text "
                                       "mask, native frame, PIL grey conversion, before resize",
              "brightness_stats": {"mean": float(brightness.mean()),
                                   "sd": float(brightness.std()),
                                   "min": float(brightness.min()),
                                   "max": float(brightness.max())},
              "view_width": VIEW_WIDTH, "shared_width": SHARED_WIDTH,
              "residual_rank": residual_ranks, "folds": FOLDS,
              "targets": {t: {"kind": s["kind"], "chance": s["chance"],
                              "n": int(s["rows"].sum())} for t, s in targets.items()},
              "shared": {t: summarise("shared", t) for t in targets},
              "shared_random": {t: summarise("shared_random", t) for t in targets},
              "residual": {}, "residual_random": {}}
    for name in ENCODERS:
        record["residual"][name] = {t: summarise("residual_%s" % name, t) for t in targets}
        record["residual_random"][name] = {
            t: summarise("residual_random_%s" % name, t) for t in targets}

    print("\n================ shared subspace, width %d, raw and chance-corrected" % SHARED_WIDTH)
    print("  %-12s %8s %10s %10s %10s %10s %10s"
          % ("target", "chance", "shared", "corr", "random", "corr", "corr gap"))
    for target in targets:
        s, r = record["shared"][target], record["shared_random"][target]
        if not s:
            continue
        print("  %-12s %8.4f %10.4f %10.4f %10.4f %10.4f %+10.4f"
              % (target, s["chance"], s["raw_mean"], s["corrected_mean"],
                 r["raw_mean"], r["corrected_mean"],
                 s["corrected_mean"] - r["corrected_mean"]))

    from representation_analysis.encoders import registry
    objective = {}
    for name in ENCODERS:
        try:
            objective[name] = str(getattr(registry.get(name), "objective", "UNRECORDED"))
        except Exception:
            objective[name] = "UNRECORDED"
    record["pretraining_objective"] = objective

    print("\n================ RESIDUAL minus rank-matched control, ORDERED, with 95% bootstrap CI")
    print("  negative = residual BELOW random. Interval is a percentile bootstrap over 5 folds.")
    for target in ("plane", "sub_plane"):
        print("\n  --- %s (chance %.4f) ---" % (target, targets[target]["chance"]))
        print("  %-14s %-26s %10s %10s %10s %22s %22s"
              % ("encoder", "objective", "residual", "control", "delta", "residual CI95",
                 "control CI95"))
        table = []
        for name in ENCODERS:
            res = record["residual"][name].get(target)
            ctl = record["residual_random"][name].get(target)
            if not res or not ctl:
                continue
            table.append((name, res, ctl, res["corrected_mean"] - ctl["corrected_mean"]))
        for name, res, ctl, delta in sorted(table, key=lambda row: row[3]):
            print("  %-14s %-26s %10.4f %10.4f %+10.4f  [%+8.4f, %+8.4f]  [%+8.4f, %+8.4f]"
                  % (name, objective.get(name, "?"), res["corrected_mean"],
                     ctl["corrected_mean"], delta,
                     res["corrected_ci95"][0], res["corrected_ci95"][1],
                     ctl["corrected_ci95"][0], ctl["corrected_ci95"][1]))
        overlapping = [name for name, res, ctl, _ in table
                       if res["corrected_ci95"][0] <= ctl["corrected_ci95"][1]
                       and ctl["corrected_ci95"][0] <= res["corrected_ci95"][1]]
        print("  intervals OVERLAP (delta not resolved) for %d of %d: %s"
              % (len(overlapping), len(table), overlapping))
        record.setdefault("interval_overlap", {})[target] = overlapping

    print("\n================ residual vs its rank-matched control, per model per target")
    print("  (corrected residual minus corrected control; negative = residual BELOW random)")
    header = "  %-14s %6s " % ("encoder", "rank") + " ".join("%11s" % t for t in targets)
    print(header)
    below = {t: 0 for t in targets}
    total = {t: 0 for t in targets}
    for name in ENCODERS:
        cells = []
        for target in targets:
            res = record["residual"][name][target]
            ctl = record["residual_random"][name][target]
            if not res or not ctl:
                cells.append("%11s" % "-")
                continue
            delta = res["corrected_mean"] - ctl["corrected_mean"]
            total[target] += 1
            if delta < 0:
                below[target] += 1
            cells.append("%+11.4f" % delta)
        print("  %-14s %6d " % (name, residual_ranks[name]) + " ".join(cells))
    print("\n  %-21s " % "BELOW random (count)" + " ".join(
        "%11s" % ("%d/%d" % (below[t], total[t])) for t in targets))
    record["residual_below_random"] = {t: {"below": below[t], "of": total[t]} for t in targets}
    record["archived_claim_under_test"] = (
        "'the residual falls below a rank-matched random subspace for 0 of 16 models across 8 "
        "targets' -- recomputed here single-reduced and unwhitened over %d targets; see "
        "residual_below_random for the per-target counts" % len(targets))

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("GCCA_ENCODES_DONE")


if __name__ == "__main__":
    main()
