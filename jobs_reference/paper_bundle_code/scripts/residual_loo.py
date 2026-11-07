#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Is the segmentation ordering a finding about objective, or an artefact of the fit?

**The circularity.** The residual of encoder `i` is defined against a shared basis that encoder `i`
HELPED BUILD. GCCA does not weight views equally, so an encoder contributing more span has more of
itself inside the basis by construction, and therefore a SMALLER residual -- for reasons that have
nothing to do with its pretraining objective. The segmentation ordering (p = 0.00063 on plane) is
the project's strongest result and it rests on exactly that quantity.

Two things settle it, in order.

**1. Measure the in-sample advantage and correlate it with the result.** Each encoder's contribution
to the shared basis is reported as the share of its own variance that the basis captures,
`||B^T X_i||_F^2 / ||X_i||_F^2` for the orthonormal basis `B` -- which is the same inside-share
quantity used elsewhere, so the two are comparable. That contribution is then correlated against the
residual delta on plane and sub-plane. **If the segmentation encoders are also the ones contributing
least, the ordering may be the fit rather than the objective**, and the correlation is what shows it.

**2. Recompute the residual LEAVE-ONE-OUT.** For each encoder the basis is built from the other
fifteen views only, so no encoder is ever measured against a basis it contributed to. The objective
permutation test is then rerun on those residuals. **If the segmentation ordering survives at
leave-one-out it is established; if it does not, it was the fit.** That is the whole question and it
has a clean answer either way.

The leave-one-out basis has the same rank as the full one by construction (the rank is requested,
not discovered), so the residual dimension is matched across arms and the rank-matched random
control is drawn at that same rank -- otherwise the LOO arm would differ from the full arm in two
ways at once.

Per-fold values are retained throughout, per the standing rule: any statistic we might want an
interval on keeps its sample.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, rankdata, spearmanr

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH, FOLDS = 150, 5
PROBE = {"C": 0.1, "max_iter": 2000, "random_state": 0}


def orthonormal(matrix: np.ndarray) -> np.ndarray:
    basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if not len(singular):
        return np.zeros((matrix.shape[0], 0))
    return basis[:, :int((singular > 1e-10 * singular.max()).sum())]


def inside_share(matrix: np.ndarray, basis: np.ndarray) -> float:
    centred = matrix - matrix.mean(0, keepdims=True)
    total = float(np.sum(centred ** 2))
    return float(np.sum((basis.T @ centred) ** 2) / total) if total > 0 else float("nan")


def corrected(score: float, chance: float) -> float:
    return float((score - chance) / (1.0 - chance)) if chance < 1.0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--shared-rank", type=int, default=37)
    ap.add_argument("--draws", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.encoders import registry

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    plane = stored["plane"][keep].astype(int)
    brain = stored["brain"][keep].astype(int)
    patient = stored["patient"][keep]
    cache = Path(args.cache)
    n = int(keep.sum())

    everything = np.ones(n, bool)
    targets = {
        "plane": {"y": plane, "rows": everything, "chance": 1.0 / len(np.unique(plane))},
        "sub_plane": {"y": np.where(brain < 0, 0, brain), "rows": brain >= 0,
                      "chance": 1.0 / len(np.unique(brain[brain >= 0]))},
    }
    objective = {}
    for name in ENCODERS:
        try:
            objective[name] = str(getattr(registry.get(name), "objective", "UNRECORDED"))
        except Exception:
            objective[name] = "UNRECORDED"

    folds = list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))
    rank = args.shared_rank
    print("n=%d, %d encoders, views at %d, shared rank %d" % (n, len(ENCODERS), VIEW_WIDTH, rank),
          flush=True)

    record = {"design": __doc__, "n_rows": n, "shared_rank": rank, "folds": FOLDS,
              "pretraining_objective": objective,
              "arms": {"full_basis": {}, "leave_one_out": {}},
              "contribution": {}}

    # Per-fold accumulators: arm -> encoder -> target -> {"residual": [...], "control": [...]}
    scores: dict = {arm: {e: {t: {"residual": [], "control": []} for t in targets}
                          for e in ENCODERS} for arm in ("full_basis", "leave_one_out")}
    contribution_folds: dict = {e: [] for e in ENCODERS}

    for index, (train_idx, _) in enumerate(folds):
        train = np.zeros(n, bool)
        train[train_idx] = True
        rng = np.random.default_rng(args.seed * 100 + index)

        views = {}
        for name in ENCODERS:
            block = np.load(cache / ("E_%s.npy" % name))
            rows = (block[keep] if len(block) == len(keep) else block).astype(np.float64)
            scaler = StandardScaler().fit(rows[train])
            reducer = PCA(min(VIEW_WIDTH, int(train.sum()), rows.shape[1]),
                          whiten=False, random_state=0).fit(scaler.transform(rows[train]))
            views[name] = reducer.transform(scaler.transform(rows))
            del block, rows
        gc.collect()

        def basis_from(names: list) -> np.ndarray:
            block = np.concatenate([views[name][train] for name in names], axis=1)
            left, _, _ = np.linalg.svd(block, full_matrices=False)
            del block
            return left[:, :min(rank, left.shape[1])]

        full_basis = basis_from(list(ENCODERS))

        for name in ENCODERS:
            contribution_folds[name].append(inside_share(views[name][train], full_basis))

        for arm in ("full_basis", "leave_one_out"):
            for name in ENCODERS:
                basis = (full_basis if arm == "full_basis"
                         else basis_from([e for e in ENCODERS if e != name]))
                loadings = np.linalg.lstsq(views[name][train], basis, rcond=None)[0]
                span = orthonormal(loadings)
                residual = views[name] - (views[name] @ span) @ span.T
                control_map = orthonormal(rng.normal(
                    size=(views[name].shape[1], views[name].shape[1] - span.shape[1])))
                control = views[name] @ control_map
                for label, matrix in (("residual", residual), ("control", control)):
                    fitted = StandardScaler().fit(matrix[train])
                    scaled = fitted.transform(matrix)
                    for target, spec in targets.items():
                        mask_train = train & spec["rows"]
                        mask_test = (~train) & spec["rows"]
                        if mask_train.sum() < 10 or mask_test.sum() < 10:
                            continue
                        model = LogisticRegression(**PROBE).fit(
                            scaled[mask_train], spec["y"][mask_train])
                        scores[arm][name][target][label].append(float(balanced_accuracy_score(
                            spec["y"][mask_test], model.predict(scaled[mask_test]))))
                del residual, control, span, loadings
                if arm == "leave_one_out":
                    del basis
            gc.collect()
        del views, full_basis
        gc.collect()
        print("  fold %d done" % (index + 1), flush=True)

    for name in ENCODERS:
        record["contribution"][name] = {
            "inside_share_mean": float(np.mean(contribution_folds[name])),
            "per_fold": contribution_folds[name],
            "objective": objective[name]}

    for arm in ("full_basis", "leave_one_out"):
        for name in ENCODERS:
            record["arms"][arm][name] = {}
            for target, spec in targets.items():
                residual = scores[arm][name][target]["residual"]
                control = scores[arm][name][target]["control"]
                if not residual or not control:
                    continue
                record["arms"][arm][name][target] = {
                    "residual_corrected": corrected(float(np.mean(residual)), spec["chance"]),
                    "control_corrected": corrected(float(np.mean(control)), spec["chance"]),
                    "delta": corrected(float(np.mean(residual)), spec["chance"])
                             - corrected(float(np.mean(control)), spec["chance"]),
                    "residual_per_fold": residual, "control_per_fold": control,
                    "chance": spec["chance"]}

    # ---- 1. does contribution predict the delta? ----
    print("\n================ contribution to the shared basis vs the residual delta")
    print("  %-14s %-26s %14s %14s %14s"
          % ("encoder", "objective", "contribution", "delta plane", "delta sub_plane"))
    shares = []
    for name in sorted(ENCODERS, key=lambda e: record["contribution"][e]["inside_share_mean"]):
        share = record["contribution"][name]["inside_share_mean"]
        plane_delta = record["arms"]["full_basis"][name].get("plane", {}).get("delta")
        sub_delta = record["arms"]["full_basis"][name].get("sub_plane", {}).get("delta")
        shares.append((name, share, plane_delta, sub_delta))
        print("  %-14s %-26s %14.4f %14s %14s"
              % (name, objective[name], share,
                 "%+.4f" % plane_delta if plane_delta is not None else "-",
                 "%+.4f" % sub_delta if sub_delta is not None else "-"))
    record["contribution_vs_delta"] = {}
    for position, target in ((2, "plane"), (3, "sub_plane")):
        pairs = [(row[1], row[position]) for row in shares if row[position] is not None]
        x = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs])
        record["contribution_vs_delta"][target] = {
            "pearson": float(pearsonr(x, y).statistic),
            "spearman": float(spearmanr(x, y).statistic), "n": int(len(x))}
        print("  contribution vs delta on %-10s pearson %+.4f  spearman %+.4f  (n=%d)"
              % (target, record["contribution_vs_delta"][target]["pearson"],
                 record["contribution_vs_delta"][target]["spearman"], len(x)))
    seg = [row[1] for row in shares if objective[row[0]] == "segmentation"]
    other = [row[1] for row in shares if objective[row[0]] != "segmentation"]
    record["segmentation_contribution"] = {
        "segmentation_mean": float(np.mean(seg)), "other_mean": float(np.mean(other)),
        "segmentation_is_lower": bool(np.mean(seg) < np.mean(other))}
    print("  segmentation contribution mean %.4f vs others %.4f -> segmentation %s"
          % (np.mean(seg), np.mean(other),
             "contributes LESS (the ordering may be the fit)" if np.mean(seg) < np.mean(other)
             else "does NOT contribute less (the fit does not explain the ordering)"))

    # ---- 2. the objective permutation on BOTH arms ----
    groups: dict = {}
    for name in ENCODERS:
        groups.setdefault(objective[name], []).append(name)
    rng = np.random.default_rng(args.seed)
    print("\n================ objective permutation, full basis vs LEAVE-ONE-OUT")
    print("  %-14s %-10s %5s %12s %12s %12s %s"
          % ("arm", "target", "n", "mean rank", "null mean", "p upper", "verdict"))
    record["permutation"] = {}
    for arm in ("full_basis", "leave_one_out"):
        for target in targets:
            present = [e for e in ENCODERS if target in record["arms"][arm][e]]
            deltas = np.array([record["arms"][arm][e][target]["delta"] for e in present])
            ranks = rankdata(deltas)
            rank_of = dict(zip(present, ranks))
            inside = [m for m in groups.get("segmentation", []) if m in rank_of]
            observed = float(np.mean([rank_of[m] for m in inside]))
            draws = np.array([np.mean(rng.choice(ranks, size=len(inside), replace=False))
                              for _ in range(args.draws)])
            upper = float((1 + int((draws >= observed).sum())) / (1 + args.draws))
            record["permutation"]["%s|%s" % (arm, target)] = {
                "n_segmentation": len(inside), "mean_rank": observed,
                "null_mean": float(draws.mean()), "p_upper": upper,
                "ranks": {k: float(v) for k, v in rank_of.items()},
                "deltas": dict(zip(present, deltas.tolist())),
                "significant_at_05": bool(upper < 0.05),
                "survives_bonferroni_9": bool(upper < 0.05 / 9)}
            block = record["permutation"]["%s|%s" % (arm, target)]
            print("  %-14s %-10s %5d %12.3f %12.3f %12.5f %s"
                  % (arm, target, len(inside), observed, draws.mean(), upper,
                     "significant" if block["significant_at_05"] else "NOT significant"))

    loo = [record["permutation"]["leave_one_out|%s" % t]["significant_at_05"] for t in targets]
    record["verdict"] = (
        "the segmentation ordering SURVIVES leave-one-out on both targets: it is established and "
        "is a finding about objective, not about the fit" if all(loo) else
        "the segmentation ordering does NOT survive leave-one-out on both targets: it was the "
        "fit, and the result is withdrawn")
    print("\n  %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("RESIDUAL_LOO_DONE")


if __name__ == "__main__":
    main()
