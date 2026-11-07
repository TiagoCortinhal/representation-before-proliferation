#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Why do the scanner and operator margins agree to 2e-6? Shared array, or shared cause?

Observed: scanner margin 0.165407, operator margin 0.165409 -- agreement to six decimals -- while
the LEVELS differ by 0.029 (shared 0.996064 vs 0.966978) and the two probes are fitted on different
row counts (12,058 vs 8,787). **Nesting predicts similar margins, not six-decimal agreement between
probes fitted on different data at different accuracies.** That pattern means a shared array.

Three checks, in order of how damning they would be.

**1. Are the two targets' random-control inputs the same object, or the same values?** The control
representation is built once per fold and reused for every target, which is intended -- one control
probed against each label. But if the ROW MASK were also shared, the operator probe would silently
be scored on scanner's rows. `is` identity, `shape`, and an element-wise `array_equal` are all
printed, because "same values" and "same object" are different defects with different fixes.

**2. Are the two targets' LABELS distinguishable?** Operator is nested in scanner, so on named rows
the two label vectors may be near-identical as partitions. Adjusted mutual information and the
cross-tabulation settle whether the probes are solving the same problem with different names.

**3. The named check: the operator probe restricted to the ONE scanner hosting two operators.**
That removes scanner from the task entirely. **Prediction recorded before the run: both the shared
and the control arm land near chance, because the scanner-to-operator difficulty is arithmetic --
from label structure and class proportions -- rather than representational. If both arms come out
WELL ABOVE chance, the 1e-6 agreement has no mechanism and is a DEFECT, not a finding.**

Everything is recomputed here from the caches rather than read from the earlier JSON, so a bug in
the original accumulators cannot hide inside its own output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_mutual_info_score, balanced_accuracy_score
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
    ap.add_argument("--seed", type=int, default=0)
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
    cache = Path(args.cache)
    n = int(keep.sum())
    named = operator != operator_names.index("Other")

    record = {"design": __doc__, "n_rows": n,
              "prediction": "both arms near chance on the within-scanner operator split; if both "
                            "are well above chance the 1e-6 agreement is a DEFECT"}

    # ---- CHECK 2 first, it needs no model ----
    table = {}
    for m in np.unique(machine[named]):
        for o in np.unique(operator[named]):
            count = int(((machine == m) & (operator == o) & named).sum())
            if count:
                table["%s|%s" % (machine_names[m], operator_names[o])] = count
    ami = float(adjusted_mutual_info_score(machine[named], operator[named]))
    record["labels"] = {
        "cross_tabulation_named_rows": table,
        "adjusted_mutual_information": ami,
        "n_named": int(named.sum()),
        "scanner_classes_all_rows": int(len(np.unique(machine))),
        "scanner_classes_named_rows": int(len(np.unique(machine[named]))),
        "operator_classes_named_rows": int(len(np.unique(operator[named])))}
    print("CHECK 2: are the labels distinguishable?")
    print("  named rows %d; scanner classes there %d; operator classes %d"
          % (named.sum(), len(np.unique(machine[named])), len(np.unique(operator[named]))))
    print("  adjusted mutual information between scanner and operator on named rows: %.6f" % ami)
    for key, count in sorted(table.items()):
        print("    %-34s %6d" % (key, count))

    # The scanner hosting two operators: the cell for CHECK 3.
    operators_per_scanner = {int(m): sorted({int(o) for o in operator[named & (machine == m)]})
                             for m in np.unique(machine[named])}
    multi = [m for m, ops in operators_per_scanner.items() if len(ops) > 1]
    record["operators_per_scanner"] = {machine_names[m]: [operator_names[o] for o in ops]
                                       for m, ops in operators_per_scanner.items()}
    print("\n  operators per scanner: %s" % record["operators_per_scanner"])
    if not multi:
        raise SystemExit("REFUSING: no scanner hosts two named operators; CHECK 3 is undefined")
    target_scanner = multi[0]
    within = named & (machine == target_scanner)
    print("  CHECK 3 cell: %s, %d rows, operators %s"
          % (machine_names[target_scanner], int(within.sum()),
             [operator_names[o] for o in operators_per_scanner[target_scanner]]))

    # ---- build the shared subspace and the control, exactly as the content ranking does ----
    features = {e: np.load(cache / ("E_%s.npy" % e))[keep].astype(np.float32) for e in ENCODERS}
    folds = list(GroupKFold(FOLDS).split(np.zeros(n), groups=patient))

    arms = {"scanner_all": {"y": machine, "rows": np.ones(n, bool)},
            "operator_named": {"y": operator, "rows": named},
            "operator_within_scanner": {"y": operator, "rows": within},
            "scanner_within_named": {"y": machine, "rows": named}}
    for key, spec in arms.items():
        spec["chance"] = 1.0 / len(np.unique(spec["y"][spec["rows"]]))
    scores = {key: {"shared": [], "control": []} for key in arms}
    identity_checks = []

    for index, (train_idx, _) in enumerate(folds):
        train = np.zeros(n, bool)
        train[train_idx] = True
        rng = np.random.default_rng(2000 + index)
        views = {}
        for name in ENCODERS:
            rows = features[name][train].astype(np.float64)
            scaler = StandardScaler().fit(rows)
            reducer = PCA(min(VIEW_WIDTH, rows.shape[0], rows.shape[1]),
                          whiten=False, random_state=0).fit(scaler.transform(rows))
            views[name] = reducer.transform(scaler.transform(features[name].astype(np.float64)))
        block = np.concatenate([views[name][train] for name in ENCODERS], axis=1)
        left, _, _ = np.linalg.svd(block, full_matrices=False)
        basis = left[:, :SHARED_WIDTH]
        loadings = {name: np.linalg.lstsq(views[name][train], basis, rcond=None)[0]
                    for name in ENCODERS}
        control_map = {name: orthonormal(rng.normal(size=loadings[name].shape))
                       for name in ENCODERS}
        shared = np.mean([views[name] @ loadings[name] for name in ENCODERS], axis=0)
        control = np.mean([views[name] @ control_map[name] for name in ENCODERS], axis=0)

        # ---- CHECK 1: is the control the same ARRAY across targets? ----
        per_target_control = {key: control for key in arms}
        pair = ("scanner_all", "operator_named")
        first, second = per_target_control[pair[0]], per_target_control[pair[1]]
        identity_checks.append({
            "fold": index + 1,
            "same_object": bool(first is second),
            "same_values": bool(np.array_equal(first, second)),
            "shape_first": list(first.shape), "shape_second": list(second.shape),
            "rows_used_first": int(arms[pair[0]]["rows"].sum()),
            "rows_used_second": int(arms[pair[1]]["rows"].sum()),
            "row_masks_identical": bool(np.array_equal(arms[pair[0]]["rows"],
                                                       arms[pair[1]]["rows"]))})

        for key, spec in arms.items():
            mask_train = train & spec["rows"]
            mask_test = (~train) & spec["rows"]
            if mask_train.sum() < 10 or mask_test.sum() < 10:
                continue
            if len(np.unique(spec["y"][mask_train])) < 2:
                continue
            for label, matrix in (("shared", shared), ("control", control)):
                fitted = StandardScaler().fit(matrix[mask_train])
                model = LogisticRegression(**PROBE).fit(
                    fitted.transform(matrix[mask_train]), spec["y"][mask_train])
                scores[key][label].append(float(balanced_accuracy_score(
                    spec["y"][mask_test],
                    model.predict(fitted.transform(matrix[mask_test])))))
        del views, block, left, basis, loadings, control_map, shared, control
        print("  fold %d done" % (index + 1), flush=True)

    record["identity_checks"] = identity_checks
    print("\nCHECK 1: the control array across the two targets")
    for entry in identity_checks[:1]:
        print("  same_object %s   same_values %s   row_masks_identical %s"
              % (entry["same_object"], entry["same_values"], entry["row_masks_identical"]))
        print("  rows used: %d (scanner) vs %d (operator)"
              % (entry["rows_used_first"], entry["rows_used_second"]))
    print("  -> the control REPRESENTATION is shared by design (one control, many labels);")
    print("     what matters is whether the ROW MASKS differ, and they %s"
          % ("DO NOT -- that would be the defect"
             if identity_checks[0]["row_masks_identical"] else "DO, as intended"))

    print("\n================ margins at full precision")
    print("  %-26s %8s %14s %14s %16s %8s"
          % ("arm", "n", "shared corr", "control corr", "MARGIN", "chance"))
    for key, spec in arms.items():
        if not scores[key]["shared"]:
            continue
        shared_mean = float(np.mean(scores[key]["shared"]))
        control_mean = float(np.mean(scores[key]["control"]))
        entry = {"n": int(spec["rows"].sum()), "chance": spec["chance"],
                 "shared_raw": shared_mean, "control_raw": control_mean,
                 "shared_corrected": corrected(shared_mean, spec["chance"]),
                 "control_corrected": corrected(control_mean, spec["chance"]),
                 "shared_per_fold": scores[key]["shared"],
                 "control_per_fold": scores[key]["control"]}
        entry["margin"] = entry["shared_corrected"] - entry["control_corrected"]
        record.setdefault("arms", {})[key] = entry
        print("  %-26s %8d %14.9f %14.9f %16.9f %8.4f"
              % (key, entry["n"], entry["shared_corrected"], entry["control_corrected"],
                 entry["margin"], spec["chance"]))

    scanner = record["arms"].get("scanner_all")
    operator_arm = record["arms"].get("operator_named")
    if scanner and operator_arm:
        gap = abs(scanner["margin"] - operator_arm["margin"])
        record["margin_gap_reproduced"] = gap
        print("\n  |scanner margin - operator margin| = %.3e" % gap)
        print("  (the reported coincidence was 2e-6; anything of that order reproduces it)")

    within_arm = record["arms"].get("operator_within_scanner")
    if within_arm:
        chance = within_arm["chance"]
        above = (within_arm["shared_corrected"] > 0.10
                 and within_arm["control_corrected"] > 0.10)
        record["check3"] = {
            "shared_corrected": within_arm["shared_corrected"],
            "control_corrected": within_arm["control_corrected"],
            "chance": chance, "both_well_above_chance": bool(above),
            "verdict": ("DEFECT: both arms are well above chance on the within-scanner split, so "
                        "the 1e-6 margin agreement has no mechanism and must not be recorded as a "
                        "finding" if above else
                        "consistent with the arithmetic mechanism: both arms land near chance on "
                        "the within-scanner split, so the scanner-to-operator difficulty is label "
                        "structure rather than representation")}
        print("\nCHECK 3: operator within the one scanner hosting two operators")
        print("  shared %.6f  control %.6f  (corrected; chance %.4f)"
              % (within_arm["shared_corrected"], within_arm["control_corrected"], chance))
        print("  verdict: %s" % record["check3"]["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("MARGIN_COINCIDENCE_DONE")


if __name__ == "__main__":
    main()
