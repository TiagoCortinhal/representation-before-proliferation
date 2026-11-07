#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The mechanism behind the 1.45e-6 scanner/operator margin agreement, not just its existence.

**What is already established** (job 5527971). The stored margins are 0.165407165150 (scanner) and
0.165408611757 (operator), so the agreement is real at 1.45e-6 and not a rounding artefact of a
six-decimal table. The random control is one array per fold shared across all targets BY DESIGN and
the row masks differ correctly, so it is not a same-array bug. And the predicted mechanism FAILED:
operator within the single scanner hosting two operators reads 0.9383 corrected against a 0.6784
control at chance 0.5, nowhere near chance, so "the scanner-to-operator difficulty is arithmetic"
is refuted. Finally, recomputing with the scaler fitted on each probe's OWN rows reproduced the
scanner arm to nine digits but moved the operator arm by 2.4e-4, which broke the agreement.

**That last fact localises it to the one object genuinely shared across targets: the scaler.** The
original fits `StandardScaler` once per block on the FULL training fold and then applies the target's
row mask, so the operator probe is scaled by statistics computed from 12,058 rows including the 3,271
`Other`-operator rows it never trains on. The scanner probe's mask is all-rows, so for scanner the
two choices are identical -- which is exactly why scanner reproduced and operator did not.

**Three things this job settles.**

1. ``scaler``   Both scaler policies, same folds, same seed, both targets, both arms. If the shared
                policy reproduces 1.45e-6 and the per-target policy does not, the agreement is a
                property of the scaling and carries no information about the representation.

2. ``classes``  Per-class recall for every target and arm. The chance correction at three classes is
                `1.5*raw - 0.5`, so if one class is recalled perfectly the corrected score collapses
                to the MEAN RECALL OF THE OTHER TWO: `corrected = (r1 + r2)/2` exactly. Operator's
                third class is `Op. 3`, which is precisely the Aloka scanner, and Aloka-vs-E6 reads
                1.0000 corrected. **If that identity holds, the operator column of section 1.2 is
                not "how well operator is encoded" but "how well two E6 operators are separated",
                and the scanner column is a different functional of a different partition. Two
                different functionals agreeing to 1e-6 would then be a coincidence with no
                mechanism at all, which is a reason to drop the comparison rather than explain it.**

3. ``balance``  Whether the agreement survives resampling the folds. A quantity that is stable under
                a different fold partition is a property of the data; one that moves by more than its
                own 1e-6 gap is noise that happened to cancel once. **This is the decisive test and
                the prediction is recorded here: the gap will exceed 1e-6 under almost any reseed,
                because nothing in the construction couples the two partitions.**
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from representation_analysis.config import Config
from representation_analysis.data import FrameSource

ENCODERS = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
            "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
            "SD-DIFT")
VIEW_WIDTH, SHARED_WIDTH, FOLDS = 150, 50, 5
PROBE = {"C": 0.1, "max_iter": 2000, "random_state": 0}


def orthonormal(matrix: np.ndarray) -> np.ndarray:
    basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if not len(singular):
        return np.zeros((matrix.shape[0], 0))
    return basis[:, :int((singular > 1e-10 * singular.max()).sum())]


def corrected(score: float, chance: float) -> float:
    return float((score - chance) / (1.0 - chance))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--reseeds", type=int, default=4,
                    help="additional fold partitions for the stability test. Each is a full "
                         "5-fold recomputation of the subspace, so this is the cost driver.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    stored = np.load(Path(args.labels), allow_pickle=True)
    machine = stored["machine"][keep].astype(int)
    operator = stored["operator"][keep].astype(int)
    patient = stored["patient"][keep]
    operator_names = [str(x) for x in stored["op_names"]]
    machine_names = [str(x) for x in stored["mach_names"]]
    n = int(keep.sum())
    named = operator != operator_names.index("Other")

    targets = {"scanner": {"y": machine, "rows": np.ones(n, bool)},
               "operator": {"y": operator, "rows": named}}
    for spec in targets.values():
        spec["classes"] = np.unique(spec["y"][spec["rows"]])
        spec["chance"] = 1.0 / len(spec["classes"])

    record = {"design": __doc__, "n_rows": n,
              "prediction": "the 1.45e-6 gap will exceed 1e-6 under almost any reseed, because "
                            "nothing in the construction couples the scanner and operator "
                            "partitions",
              "targets": {name: {"n": int(spec["rows"].sum()),
                                 "classes": [int(c) for c in spec["classes"]],
                                 "chance": spec["chance"]}
                          for name, spec in targets.items()}}

    features = {e: np.load(Path(args.cache) / ("E_%s.npy" % e))[keep].astype(np.float32)
                for e in ENCODERS}

    def make_folds(seed: int) -> list:
        """Patient-grouped folds. Seed 0 is `GroupKFold`, every other seed is a random partition.

        `GroupKFold` takes no `random_state` and assigns groups to folds greedily by descending
        group size, so it is DETERMINISTIC: calling it again with a different seed would return the
        identical split and the stability test would silently measure only the random control's
        seed. The reseeded partitions therefore deal the patients into five blocks directly, which
        is the same guarantee (no patient spans folds) under an actually different split.
        """
        if seed == 0:
            return list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))
        rng = np.random.default_rng(seed)
        unique = np.unique(patient)
        blocks = np.array_split(rng.permutation(unique), FOLDS)
        folds = []
        for held in blocks:
            held_set = set(held.tolist())
            test = np.flatnonzero(np.array([p in held_set for p in patient]))
            train = np.flatnonzero(np.array([p not in held_set for p in patient]))
            if not len(test) or not len(train):
                raise SystemExit("REFUSING: seed %d produced an empty fold" % seed)
            folds.append((train, test))
        # The test blocks must PARTITION the rows: disjoint and covering. Combined with dealing by
        # patient, that is exactly the guarantee GroupKFold gives, and it is checked rather than
        # trusted because a silently overlapping split would leak patients across folds.
        pooled = np.concatenate([test for _, test in folds])
        if len(np.unique(pooled)) != len(pooled) or len(pooled) != n:
            raise SystemExit("REFUSING: seed %d test folds cover %d rows (%d unique) of %d"
                             % (seed, len(pooled), len(np.unique(pooled)), n))
        return folds

    def run_partition(seed_offset: int, label: str) -> dict:
        """One full 5-fold pass. Both scaler policies and per-class recalls in the same loop."""
        folds = make_folds(seed_offset)
        collected = {policy: {t: {arm: [] for arm in ("shared", "random")} for t in targets}
                     for policy in ("shared_scaler", "per_target_scaler")}
        recalls = {t: {arm: [] for arm in ("shared", "random")} for t in targets}

        for index, (train_idx, _) in enumerate(folds):
            train = np.zeros(n, bool)
            train[train_idx] = True
            rng = np.random.default_rng(2000 + index + seed_offset)
            views = {}
            for name in ENCODERS:
                rows = features[name][train].astype(np.float64)
                scaler = StandardScaler().fit(rows)
                reducer = PCA(min(VIEW_WIDTH, rows.shape[0], rows.shape[1]),
                              whiten=False, random_state=0).fit(scaler.transform(rows))
                views[name] = reducer.transform(scaler.transform(
                    features[name].astype(np.float64)))
            block = np.concatenate([views[name][train] for name in ENCODERS], axis=1)
            left, _, _ = np.linalg.svd(block, full_matrices=False)
            basis = left[:, :SHARED_WIDTH]
            loadings = {name: np.linalg.lstsq(views[name][train], basis, rcond=None)[0]
                        for name in ENCODERS}
            control_map = {name: orthonormal(rng.normal(size=loadings[name].shape))
                           for name in ENCODERS}
            arms = {"shared": np.mean([views[name] @ loadings[name] for name in ENCODERS], axis=0),
                    "random": np.mean([views[name] @ control_map[name] for name in ENCODERS],
                                      axis=0)}

            for arm, matrix in arms.items():
                # POLICY A, the original: one scaler per block fitted on the FULL training fold,
                # the target's row mask applied afterwards. Every target shares the scaling.
                whole = StandardScaler().fit(matrix[train])
                for target, spec in targets.items():
                    mask_train, mask_test = train & spec["rows"], (~train) & spec["rows"]
                    truth = spec["y"][mask_test]
                    model = LogisticRegression(**PROBE).fit(
                        whole.transform(matrix[mask_train]), spec["y"][mask_train])
                    guess = model.predict(whole.transform(matrix[mask_test]))
                    collected["shared_scaler"][target][arm].append(
                        float(balanced_accuracy_score(truth, guess)))
                    recalls[target][arm].append(
                        [float(v) for v in recall_score(truth, guess, labels=spec["classes"],
                                                        average=None, zero_division=0)])

                    # POLICY B: the scaler is fitted on the probe's OWN training rows.
                    own = StandardScaler().fit(matrix[mask_train])
                    model = LogisticRegression(**PROBE).fit(
                        own.transform(matrix[mask_train]), spec["y"][mask_train])
                    collected["per_target_scaler"][target][arm].append(
                        float(balanced_accuracy_score(
                            truth, model.predict(own.transform(matrix[mask_test])))))
            del views, block, left, basis, loadings, control_map, arms
            print("    %s fold %d done" % (label, index + 1), flush=True)

        out = {"policies": {}, "recalls": {}}
        for policy, per_target in collected.items():
            entry = {}
            for target, spec in targets.items():
                raw = {arm: float(np.mean(per_target[target][arm])) for arm in per_target[target]}
                corr = {arm: corrected(raw[arm], spec["chance"]) for arm in raw}
                entry[target] = {"raw": raw, "corrected": corr,
                                 "margin": corr["shared"] - corr["random"],
                                 "per_fold": per_target[target]}
            entry["margin_gap"] = abs(entry["scanner"]["margin"] - entry["operator"]["margin"])
            entry["reproduces_coincidence"] = bool(entry["margin_gap"] < 1e-5)
            out["policies"][policy] = entry
        for target, spec in targets.items():
            out["recalls"][target] = {
                arm: {"per_class_mean": [float(v) for v in np.mean(recalls[target][arm], axis=0)],
                      "class_labels": [int(c) for c in spec["classes"]]}
                for arm in recalls[target]}
        return out

    print("================ primary partition")
    primary = run_partition(0, "primary")
    record["primary"] = primary

    print("\n%-22s %-9s %14s %14s %16s" % ("scaler policy", "target", "shared", "random", "MARGIN"))
    for policy, entry in primary["policies"].items():
        for target in ("scanner", "operator"):
            cell = entry[target]
            print("  %-20s %-9s %14.9f %14.9f %16.9f"
                  % (policy, target, cell["corrected"]["shared"], cell["corrected"]["random"],
                     cell["margin"]))
        print("  %-20s %-9s %14s %14s gap %12.3e  %s"
              % (policy, "", "", "", entry["margin_gap"],
                 "REPRODUCES the coincidence" if entry["reproduces_coincidence"]
                 else "does NOT reproduce it"))

    # ---- the identity: does a perfectly recalled third class collapse the corrected score? ----
    print("\n================ per-class recall, and the collapse identity")
    identity = {}
    for target in ("scanner", "operator"):
        spec = targets[target]
        names = (machine_names if target == "scanner" else operator_names)
        for arm in ("shared", "random"):
            per_class = primary["recalls"][target][arm]["per_class_mean"]
            labelled = {names[int(c)]: float(v) for c, v in zip(spec["classes"], per_class)}
            perfect = [k for k, v in labelled.items() if v >= 0.99999]
            rest = [v for k, v in labelled.items() if k not in perfect]
            cell = primary["policies"]["shared_scaler"][target]
            entry = {"per_class": labelled, "perfectly_recalled": perfect,
                     "mean_of_remaining": float(np.mean(rest)) if rest else None,
                     "corrected": cell["corrected"][arm], "raw": cell["raw"][arm]}
            if len(spec["classes"]) == 3 and len(perfect) == 1 and rest:
                entry["identity_residual"] = abs(entry["mean_of_remaining"] - entry["corrected"])
                entry["identity_holds"] = bool(entry["identity_residual"] < 1e-6)
            identity["%s/%s" % (target, arm)] = entry
            print("  %-9s %-7s corrected %.9f   per class %s"
                  % (target, arm, entry["corrected"], labelled))
            if "identity_holds" in entry:
                print("            perfect class %s -> mean of the other two %.9f, residual %.3e "
                      "-> identity %s"
                      % (perfect, entry["mean_of_remaining"], entry["identity_residual"],
                         "HOLDS" if entry["identity_holds"] else "fails"))
    record["identity"] = identity

    # ---- stability under reseeded fold partitions ----
    print("\n================ stability: %d further partitions" % args.reseeds)
    gaps = [primary["policies"]["shared_scaler"]["margin_gap"]]
    reseeded = []
    for draw in range(args.reseeds):
        result = run_partition(100000 * (draw + 1), "reseed %d" % (draw + 1))
        entry = result["policies"]["shared_scaler"]
        reseeded.append({"seed_offset": 100000 * (draw + 1),
                         "scanner_margin": entry["scanner"]["margin"],
                         "operator_margin": entry["operator"]["margin"],
                         "margin_gap": entry["margin_gap"]})
        gaps.append(entry["margin_gap"])
        print("  reseed %d: scanner %.9f  operator %.9f  gap %.3e"
              % (draw + 1, entry["scanner"]["margin"], entry["operator"]["margin"],
                 entry["margin_gap"]), flush=True)
    record["reseeded"] = reseeded
    record["gap_across_partitions"] = {
        "gaps": gaps, "min": float(np.min(gaps)), "median": float(np.median(gaps)),
        "max": float(np.max(gaps)),
        "primary_is_the_smallest": bool(np.argmin(gaps) == 0)}
    print("\n  gaps across %d partitions: min %.3e  median %.3e  max %.3e"
          % (len(gaps), np.min(gaps), np.median(gaps), np.max(gaps)))

    survives = float(np.median(gaps)) < 1e-5
    record["verdict"] = (
        "the margin agreement SURVIVES reseeding (median gap %.3e): it is a property of the data "
        "and needs a mechanism, which this job has not found -- escalate rather than drop it"
        % np.median(gaps) if survives else
        "the margin agreement is a ONE-PARTITION ARTEFACT. The primary fold split happens to make "
        "two different functionals of two different partitions land 1.45e-6 apart; the median gap "
        "over %d partitions is %.3e, %.0fx larger. There is no mechanism because there is nothing "
        "to explain. The two columns must not be compared to each other in the paper, and the "
        "margins must be quoted with their fold intervals rather than to six decimals."
        % (len(gaps), np.median(gaps), np.median(gaps) / max(gaps[0], 1e-12)))
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("MARGIN_MECHANISM_DONE")


if __name__ == "__main__":
    main()
