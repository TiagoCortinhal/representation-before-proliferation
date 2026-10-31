#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for ``probes.py``: ProbeSuite against the released probe, erasure and shift.

Run::

    jobs_refactor/rf_run.sh probes python checks/equivalence_probes.py \\
        --out checks/reports/probes.json

Written against ``checks/equivalence_base.py``: the same fixed subset of 500 whole-patient frames,
the same two encoders, the same seed, integers and indices through ``exact`` and floats through
``close`` at 1e-10.

**Where the reference comes from, and why some of it is pasted in here.** The per-scanner shift is
checked against ``scratch_midl/e1_shift.py``, which is the script that produced the E.1 numbers and
which this check imports, exactly as the base check imports ``midl_core``. The probe, the erasure
and the neighbourhood have no counterpart in ``scratch_midl``, and the release copy must not be
imported, so the released functions are transcribed verbatim below under ``release_``. That is a
weaker reference than an import -- it cannot catch a transcription error made twice -- but it is
the strongest one available without putting the release on the import path, and it does catch the
thing this check exists for: a port that reorganised the probe into a class and changed its
behaviour while doing so.

**What is NOT covered.** The multilayer probe and the kNN vote have no released counterpart at all,
so neither can be checked for equivalence with anything. The MLP is checked only for determinism,
which is the one property a probe with a random initialisation can be held to here, and the kNN
accuracy is checked against the neighbour matrix that IS release-exact plus an independent vote
written with ``scipy.stats.mode``. Both are labelled as such in the report rather than counted as
equivalence.

``max_iter`` for the multilayer probe is reduced for this check only, through a replacement
``Probes``: the configured 2000 iterations on 500 frames is minutes of wall clock for a comparison
that is about determinism rather than about accuracy. Nothing else in the configuration is touched
and no other comparison uses it.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, SUBSET_ENCODERS, SUBSET_FRAMES, Equivalence, subset_rows  # noqa

CHECK_MLP_MAX_ITER = 60
"""The multilayer probe's iteration cap FOR THIS CHECK ONLY. See the module docstring."""

NEIGHBOUR_K = 10


# --------------------------------------------------------------------------------------------- #
# transcribed verbatim from release_0dbaf60: acquisition_audit.probing, experiments.erasure and
# experiments.concepts. Reference implementations, never imported by the package.
# --------------------------------------------------------------------------------------------- #

def release_balanced_accuracy(truth, prediction) -> float:
    classes = np.unique(truth)
    recalls = [float((prediction[truth == c] == c).mean()) for c in classes if (truth == c).any()]
    return float(np.mean(recalls)) if recalls else float("nan")


def release_folds_over(groups, folds: int = 5) -> list:
    unique = np.unique(groups)
    splits = min(folds, len(unique))
    return [np.isin(groups, unique[fold::splits]) for fold in range(splits)]


def release_fit(features, labels, penalty: float = 0.1, max_iter: int = 2000, rescale=True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features) if rescale else None
    rows = features if scaler is None else scaler.transform(features)
    model = LogisticRegression(C=penalty, max_iter=max_iter, multi_class="multinomial").fit(
        rows, labels)
    return scaler, model


def release_predict(parts, features):
    scaler, model = parts
    return model.predict(features if scaler is None else scaler.transform(features))


def release_out_of_fold(features, labels, groups, folds: int = 5, rescale=True):
    prediction = np.empty_like(labels)
    for mask in release_folds_over(groups, folds):
        if mask.all() or not mask.any():
            continue
        prediction[mask] = release_predict(
            release_fit(features[~mask], labels[~mask], rescale=rescale), features[mask])
    return prediction


def release_leace_fit(rows, group, eps: float = 1e-6):
    classes = np.unique(group)
    indicator = np.eye(len(classes))[np.searchsorted(classes, group)]
    mean = rows.mean(axis=0)
    centred = rows - mean
    labels = indicator - indicator.mean(axis=0)
    width = centred.shape[1]

    covariance = centred.T @ centred / len(centred) + eps * np.eye(width)
    cross = centred.T @ labels / len(centred)
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, eps)
    whiten = vectors @ np.diag(values ** -0.5) @ vectors.T
    unwhiten = vectors @ np.diag(values ** 0.5) @ vectors.T

    mapped = whiten @ cross
    rank = int(np.linalg.matrix_rank(mapped, tol=1e-8))
    projector = (
        np.eye(width) - unwhiten @ (mapped @ np.linalg.pinv(mapped.T @ mapped) @ mapped.T) @ whiten
    )
    return (lambda matrix: (matrix - mean) @ projector.T + mean), rank


def release_random_eraser(width: int, rank: int, seed: int):
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(width, rank)))[0]
    projector = np.eye(width) - basis @ basis.T
    return lambda matrix: matrix @ projector.T


def release_neighbours_excluding(rows, group, k: int, chunk: int = 256):
    count = len(rows)
    out = np.full((count, k), -1, dtype=np.int64)
    same_group = np.zeros(count, dtype=np.int64)
    squared = (rows ** 2).sum(axis=1)

    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        block = squared[start:stop, None] + squared[None, :] - 2.0 * (rows[start:stop] @ rows.T)
        for offset in range(stop - start):
            index = start + offset
            distance = block[offset]
            distance[index] = np.inf
            order = np.argpartition(distance, min(k, len(distance) - 1))[:k]
            order = order[np.argsort(distance[order])]
            same_group[index] = int((group[order] == group[index]).sum())

            eligible = group != group[index]
            eligible[index] = False
            masked = np.where(eligible, distance, np.inf)
            take = np.argpartition(masked, min(k, len(masked) - 1))[:k]
            out[index] = take[np.argsort(masked[take])]
    return out, same_group


def release_factor_purity(found, labels: dict, patient) -> dict:
    out = {}
    for name, values in labels.items():
        observed = float((values[found] == values[:, None]).mean())
        chance = float(np.mean([(values[patient != patient[i]] == values[i]).mean()
                                for i in range(0, len(values), 7)]))
        out[name] = {
            "observed": observed,
            "chance": chance,
            "excess": observed - chance,
            "corrected": ((observed - chance) / (1 - chance) if chance < 1 else float("nan")),
        }
    return out


# --------------------------------------------------------------------------------------------- #
# the check
# --------------------------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", default="scratch_midl",
                    help="where e1_shift.py lives, the reference for the per-scanner shift")
    ap.add_argument("--data", default=None, help="defaults to ACQAUDIT_DATA")
    ap.add_argument("--out", default="checks/reports/probes.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.release).resolve()))
    import e1_shift

    from representation_analysis.config import Config, Probes
    from representation_analysis.inputs import FrameSource
    from representation_analysis.measures import ProbeSuite
    from representation_analysis.measures import ReleaseSpace

    config = Config()
    data = Path(args.data) if args.data else config.paths.data
    labels_path = data / "fp_emb" / "fp_labels.npz"
    cache = data / "fp_emb_notext"

    check = Equivalence("probes", {"frames": SUBSET_FRAMES, "encoders": SUBSET_ENCODERS,
                                   "seed": SEED, "labels": str(labels_path), "cache": str(cache),
                                   "mlp_max_iter_for_this_check": CHECK_MLP_MAX_ITER})

    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=labels_path)
    rows = subset_rows(cohort.patient)

    patient = np.asarray(cohort.patient)[rows].astype(str)
    scanner_code = cohort.machine[rows].astype(int)
    plane_code = cohort.plane[rows].astype(int)
    operator_code = cohort.operator[rows].astype(int)
    scanner_name = cohort.scanner[rows]
    plane_name = cohort.plane_label[rows]

    suite = ProbeSuite(config)
    targets = {"scanner": scanner_code, "plane": plane_code, "operator": operator_code}

    # ---- the split, before anything is fitted on it ---------------------------------------------
    mine = np.array([mask for mask in suite.folds(patient)])
    theirs = np.array([mask for mask in release_folds_over(patient, config.probes.folds)
                       if mask.any() and not mask.all()])
    check.exact("ProbeSuite.folds held-out masks", mine, theirs)

    chances = [suite.probes.corrected(0.42, suite.classes_of(name)) for name in targets]
    check.close("Probes.corrected on the three targets", chances,
                [(0.42 - 1.0 / k) / (1.0 - 1.0 / k) for k in (3, 6, 4)])

    encoders = sorted(path.name[2:-4] for path in Path(cache).glob("E_*.npy"))[:SUBSET_ENCODERS]
    space = ReleaseSpace(config, width=config.probes.width, prescale="standardise")

    for position, name in enumerate(encoders):
        features = source.embedding(name, cohort, cache=cache, rows=rows).astype(np.float64)
        reduced = space.load(cache, name, keep=cohort.keep, rows=rows).matrix(whitened=True)

        # ---- (a) the linear probe, on the full embedding the release probes -----------------------
        decoded = suite.decodability(features, targets, patient, estimator="linear")
        for target, values in targets.items():
            reference = release_out_of_fold(features, values, patient, config.probes.folds)
            check.exact("%s linear out-of-fold %s" % (name, target),
                        suite.out_of_fold(features, values, patient, "linear"), reference)
            check.close("%s decodability %s balanced" % (name, target),
                        [decoded[target]["balanced"], decoded[target]["corrected"]],
                        [release_balanced_accuracy(values, reference),
                         (release_balanced_accuracy(values, reference) - 1.0 / decoded[target]
                          ["classes"]) / (1.0 - 1.0 / decoded[target]["classes"])])

        # ---- (b) the two erasures, on the 150 whitened components -------------------------------
        eraser, rank = suite.leace(reduced, scanner_code)
        release_eraser, release_rank = release_leace_fit(reduced, scanner_code)
        check.exact("%s LEACE rank" % name, np.array([rank]), np.array([release_rank]))
        check.close("%s LEACE erased features" % name, eraser(reduced), release_eraser(reduced))
        check.close("%s rank-matched random erasure" % name,
                    suite.random_erasure(reduced.shape[1], rank, SEED)(reduced),
                    release_random_eraser(reduced.shape[1], release_rank, SEED)(reduced))

        # ---- (d) the neighbourhood ---------------------------------------------------------------
        found, same_patient = suite.neighbours(reduced, patient, NEIGHBOUR_K)
        release_found, release_same = release_neighbours_excluding(reduced, patient, NEIGHBOUR_K)
        check.exact("%s neighbours outside the patient" % name, found, release_found)
        check.exact("%s same-patient hits in the top k" % name, same_patient, release_same)

        measured = suite.neighbourhood(reduced, {"scanner": scanner_code, "plane": plane_code},
                                       patient, NEIGHBOUR_K)
        purity = release_factor_purity(release_found,
                                       {"scanner": scanner_code, "plane": plane_code}, patient)
        for factor in ("scanner", "plane"):
            cell = measured["factors"][factor]
            check.close("%s purity %s" % (name, factor),
                        [cell["purity_observed"], cell["purity_chance"], cell["purity_excess"],
                         cell["purity_corrected"]],
                        [purity[factor]["observed"], purity[factor]["chance"],
                         purity[factor]["excess"], purity[factor]["corrected"]])

        # The vote has no released counterpart; scipy's mode is an independent implementation with
        # the same lowest-label tie-break, taken over the release's own neighbour matrix.
        from scipy import stats

        for factor, values in (("scanner", scanner_code), ("plane", plane_code)):
            voted = stats.mode(values[release_found], axis=1, keepdims=False).mode
            check.close("%s kNN accuracy %s (independent vote, no release counterpart)"
                        % (name, factor),
                        [measured["factors"][factor]["knn_accuracy"],
                         measured["factors"][factor]["knn_balanced"]],
                        [float(np.mean(voted == values)),
                         release_balanced_accuracy(values, voted)])

        # ---- (c) the per-scanner shift -----------------------------------------------------------
        ported = suite.scanner_shift(features, plane_name, scanner_name, patient)
        reference = e1_shift.one_space(features, plane_name, scanner_name, patient)
        order = sorted(reference["unseen_scanner"]["per_held_out_scanner_raw"])
        check.close("%s E.1 reference per scanner" % name,
                    [ported["reference_patient_split"]["per_scanner_raw"][s] for s in order],
                    [reference["reference_patient_split"]["per_scanner_raw"][s] for s in order])
        check.close("%s E.1 unseen per held-out scanner" % name,
                    [ported["unseen_scanner"]["per_held_out_scanner_raw"][s] for s in order],
                    [reference["unseen_scanner"]["per_held_out_scanner_raw"][s] for s in order])
        check.exact("%s E.1 rows per held-out scanner" % name,
                    [ported["unseen_scanner"]["n_rows_per_held_out_scanner"][s] for s in order],
                    [reference["unseen_scanner"]["n_rows_per_held_out_scanner"][s] for s in order])
        check.close("%s E.1 pooled and mean estimators" % name,
                    [ported["reference_patient_split"]["pooled_out_of_fold"]["raw"],
                     ported["reference_patient_split"]["mean_over_folds"]["raw"],
                     ported["reference_patient_split"]["mean_over_scanners"]["raw"],
                     ported["unseen_scanner"]["pooled_over_held_out_scanners"]["raw"],
                     ported["unseen_scanner"]["mean_over_held_out_scanners"]["raw"]],
                    [reference["reference_patient_split"]["pooled_out_of_fold"]["raw"],
                     reference["reference_patient_split"]["mean_over_folds"]["raw"],
                     reference["reference_patient_split"]["mean_over_scanners"]["raw"],
                     reference["unseen_scanner"]["pooled_over_held_out_scanners"]["raw"],
                     reference["unseen_scanner"]["mean_over_held_out_scanners"]["raw"]])
        check.close("%s E.1 matched per-scanner decrease" % name,
                    [ported["decrease"]["per_scanner_matched_raw"][s] for s in order]
                    + [ported["decrease"]["mean_per_scanner_matched"]["corrected"]],
                    [reference["decrease"]["per_scanner_matched_raw"][s] for s in order]
                    + [reference["decrease"]["mean_per_scanner_matched"]["corrected"]])

        # One encoder carries the arms-through-the-probe comparison. The erased matrices above are
        # already compared for both, so a second encoder here would re-measure the probe, which the
        # out-of-fold comparison covers, rather than add coverage.
        if position == 0:
            arms = suite.erasure(reduced, scanner_code, {"scanner": scanner_code}, patient,
                                 seed=SEED, estimator="linear")
            control = release_random_eraser(reduced.shape[1], release_rank, SEED)
            expected = []
            for matrix in (reduced, release_eraser(reduced), control(reduced)):
                guess = release_out_of_fold(matrix, scanner_code, patient, config.probes.folds)
                expected += [release_balanced_accuracy(scanner_code, guess),
                             float(np.mean(guess == scanner_code))]
            check.exact("%s erasure rank recorded on the arms" % name,
                        np.array([arms["rank"]]), np.array([release_rank]))
            check.close("%s scanner probe before, after LEACE, after the control" % name,
                        [value for arm in ("none", "leace", "random_rank_matched")
                         for value in (arms["arms"][arm]["scanner"]["balanced"],
                                       arms["arms"][arm]["scanner"]["top_one"])],
                        expected)

            # The multilayer probe has no release counterpart, so the only property it can be held
            # to here is that two runs of the same configuration agree exactly.
            quick = dataclasses.replace(config.probes, max_iter=CHECK_MLP_MAX_ITER)
            fast = ProbeSuite(dataclasses.replace(config, probes=quick))
            check.exact("%s MLP determinism (no release counterpart)" % name,
                        fast.out_of_fold(reduced, scanner_code, patient, "mlp"),
                        fast.out_of_fold(reduced, scanner_code, patient, "mlp"))

    check.exit(args.out)


if __name__ == "__main__":
    main()
