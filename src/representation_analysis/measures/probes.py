# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What a probe reads from frozen features, what erasing a concept costs, and who is near whom.

One probe configuration for the whole paper, because the argument is comparative throughout and
two experiments that differ in their penalty or their fold split produce numbers that cannot be
put in the same table. The configuration itself lives in :class:`~representation_analysis.config.Probes`
and is never restated here; what lives here is the protocol built on top of it.

**Patients are the grouping unit, always.** A patient contributes many frames of the same anatomy
on the same machine, so a row-wise split puts near-duplicates on both sides and the probe scores
memorisation. Memorisation reads as a strong result rather than as a broken one, which is why it
is the single easiest way to get a wrong number out of this cohort.

**The folds are the deterministic interleave, not a shuffle.** ``Probes.fold_assignment`` slices
the sorted unique patients as ``unique[i::5]``. A shuffled split would need its seed recorded to
be reproducible and would still move between numpy versions, and every published interval here is
taken over the same deletions.

**Chance is declared, not counted.** The scanner is three classes, the plane six and the operator
four, as stated in the config, and the correction uses those numbers even when a subset happens to
contain fewer. Correcting against the classes present would give a subset its own scale and two
accuracies computed that way are not comparable, which defeats the purpose of correcting at all.

**Erasure is only readable beside its control.** Removing the scanner subspace costs something,
but so does removing any subspace of the same rank, so :meth:`ProbeSuite.erasure` always runs the
rank-matched random eraser on the same features and reports the pair. The rank is measured from
the concept subspace rather than inferred from the class count, because a leave-one-machine-out
training set holds two machines and gives rank 1 where a patient fold holds three and gives rank 2.

**A surprise worth stating before someone rediscovers it.** Erasure leaves almost no variance along
the directions it removed, and a standardiser fitted afterwards divides by that variance, restoring
the direction with its noise amplified. Fitted on one fold and applied to another, this drives the
held-out score BELOW a constant predictor, which looks like a broken erasure and is an artefact of
the rescaling. That is why :meth:`ProbeSuite.fit_linear` takes ``rescale`` at all: the released
diagnostic exists to separate those two readings and needs the probe without a scaler.

**The MLP has no released counterpart.** The linear probe, the erasure and the shift estimator are
ports of code that produced published numbers. The multilayer probe is defined only by the three
constants in ``Probes`` (``mlp_hidden``, ``mlp_alpha``, ``mlp_validation``), so no number it
produces can be checked against the release, and :meth:`ProbeSuite.fit_mlp` records the caveat that
matters most: ``early_stopping`` holds out its validation rows at random inside the training fold,
so those rows share patients with the rows the network trains on. The outer fold is still grouped,
so the reported accuracy is honest; only the stopping point is chosen optimistically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..config import Config

Erasure = Callable[[np.ndarray], np.ndarray]
"""An erasure applied to a feature matrix, so the concept and the control share a return type."""

TARGET_CLASSES = {"scanner": "scanner_classes", "plane": "plane_classes",
                  "operator": "operator_classes"}
"""The three probed targets and the config field that declares each one's class count."""

NEIGHBOUR_K = 10
CHUNK = 256
"""Queries per distance block. The full matrix at 12,058 frames is 1.2 GB per model and only the
k smallest entries of each row are wanted, so the distances are built a block at a time."""

CHANCE_STRIDE = 7
"""Every seventh query contributes to the purity chance rate.

The released ``factor_purity`` subsamples here and the full rate is a mean over every row, so the
chance is an estimate with a few per cent of noise on it rather than the exact rate. Kept because
the published purities were corrected with this estimate, and recomputing them against the exact
rate would move them for a reason that is not a change in the representation.
"""


@dataclass(frozen=True)
class Fitted:
    """A probe fitted on one set of rows, ready to score another.

    ``scaler`` is optional rather than always present because whether the features are
    re-standardised after an erasure is the variable the LEACE diagnostic measures.
    """

    scaler: object | None
    model: object

    def features(self, rows: np.ndarray) -> np.ndarray:
        return rows if self.scaler is None else self.scaler.transform(rows)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        return self.model.predict(self.features(rows))

    def predict_proba(self, rows: np.ndarray, classes: np.ndarray | None = None) -> np.ndarray:
        """Class probabilities, optionally widened to ``classes`` column order.

        A training fold need not contain every class, and ``model.classes_`` is then shorter than
        the cohort's label set. Stacking two folds' probabilities without aligning them would put
        different classes in the same column, so a caller that compares folds passes ``classes``
        and the absent ones come back as zero columns rather than as a silently shifted class.

        The transfer arm reads only ``max(axis=1)`` off this, as a confidence, which is invariant
        to the column order; the argument exists for the callers that are not that one.
        """
        probabilities = self.model.predict_proba(self.features(rows))
        if classes is None:
            return probabilities

        aligned = np.zeros((len(probabilities), len(classes)), dtype=float)
        position = {label: index for index, label in enumerate(classes)}
        for column, label in enumerate(self.model.classes_):
            if label in position:
                aligned[:, position[label]] = probabilities[:, column]
        return aligned


class ProbeSuite:
    """The probes, the erasures, the per-scanner shift and the neighbourhood readouts."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.probes = self.config.probes

    # ---- the split and the two scales ----------------------------------------------------------

    def folds(self, patient: np.ndarray) -> list:
        """Boolean held-out masks, one per fold, with the degenerate ones already dropped.

        A fold that holds out every row or none of them cannot be fitted, and every call site in
        the released code opened with the same two-line guard against it. Dropping them here
        instead means a caller cannot forget, and the behaviour is unchanged.
        """
        patient = np.asarray(patient)
        masks = [np.isin(patient, block)
                 for block in self.probes.fold_assignment(np.unique(patient))]
        return [mask for mask in masks if mask.any() and not mask.all()]

    def classes_of(self, target: str) -> int:
        if target not in TARGET_CLASSES:
            raise KeyError("%r is not a declared target; one of %s"
                           % (target, sorted(TARGET_CLASSES)))
        return int(getattr(self.probes, TARGET_CLASSES[target]))

    @property
    def label(self) -> str:
        """The probe's configuration as one string, as it appears in every result file.

        Carried over from the retired ``GroupedProbe.label`` because six scripts write it into
        their output under ``"probe"``, and the string itself is therefore part of the result
        schema rather than a log line. The spelling is exact for that reason: ``width=full``
        because this probe is always the full dimension and a width is an ablation the caller
        applies, ``whiten=False`` because it never whitens, and ``C`` from the config.

        It was missing when the scripts moved onto ``ProbeSuite``, and the resulting
        ``AttributeError`` would have fired where it costs most: at the write, after every encoder
        had been probed. No import-time check could see it, which is why
        ``checks/check_public_api_surface.py`` now resolves attribute access on these classes.
        """
        return "logreg(width=full, whiten=False, C=%s)" % self.probes.logistic_c

    @staticmethod
    def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
        """Mean per-class recall, so an imbalanced plane distribution cannot flatter a probe."""
        truth, prediction = np.asarray(truth), np.asarray(prediction)
        recalls = [float((prediction[truth == value] == value).mean())
                   for value in np.unique(truth)]
        return float(np.mean(recalls)) if recalls else float("nan")

    # ---- the probes ------------------------------------------------------------------------------

    def fit_linear(self, features: np.ndarray, labels: np.ndarray, class_weight=None,
                   rescale: bool = True) -> Fitted:
        """Multinomial logistic regression at the configured penalty, on the full dimension.

        Full dimension rather than the reduced space: nested selection picks it, and an earlier
        round found that a PCA step chosen once for the whole paper moved an unseen-machine number
        by more than any experimental arm did. A width is therefore an ablation and the caller
        reduces the features itself rather than asking the probe to.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(features) if rescale else None
        rows = features if scaler is None else scaler.transform(features)
        model = LogisticRegression(C=self.probes.logistic_c, max_iter=self.probes.max_iter,
                                   class_weight=class_weight)
        return Fitted(scaler, model.fit(rows, labels))

    def fit_mlp(self, features: np.ndarray, labels: np.ndarray, rescale: bool = True) -> Fitted:
        """One hidden layer at the configured size, stopped early on an inner validation split.

        The inner split is where this probe differs from every other estimator in the module, and
        it differs in a way worth saying out loud: ``MLPClassifier`` draws its validation rows at
        random from the training fold, so frames of the same patient sit on both sides of it. The
        stopping epoch is therefore chosen partly on rows the network has memorised and will tend
        to be late. The score itself is still measured on a held-out patient fold and is not
        affected, so the consequence is a slightly over-trained network rather than a leak into the
        reported number. Grouping the inner split would be better and would also make this probe
        something other than what the configuration declares, so it is recorded instead of fixed.
        """
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(features) if rescale else None
        rows = features if scaler is None else scaler.transform(features)
        model = MLPClassifier(hidden_layer_sizes=(self.probes.mlp_hidden,),
                              alpha=self.probes.mlp_alpha, max_iter=self.probes.max_iter,
                              early_stopping=True,
                              validation_fraction=self.probes.mlp_validation,
                              random_state=self.probes.seed)
        return Fitted(scaler, model.fit(rows, labels))

    def fit(self, features: np.ndarray, labels: np.ndarray, estimator: str = "linear",
            class_weight=None, rescale: bool = True) -> Fitted:
        if estimator == "linear":
            return self.fit_linear(features, labels, class_weight, rescale)
        if estimator == "mlp":
            if class_weight is not None:
                raise ValueError("MLPClassifier has no class_weight; reweighting the multilayer "
                                 "probe would need sample weights and would not be the same arm")
            return self.fit_mlp(features, labels, rescale)
        raise ValueError("estimator must be 'linear' or 'mlp', not %r" % estimator)

    # ---- the regression counterpart, for the biometry readouts ----------------------------------

    def fit_ridge(self, features: np.ndarray, target: np.ndarray) -> Fitted:
        """Ridge at the configured penalty, with the scaler fitted inside the fold.

        Here beside the classifier rather than in a module of its own, which is the point the
        retired ``GroupedRidge`` made in its own docstring: plane and scanner are classes and every
        biometric is a continuous quantity, so the estimators must differ, and the PROTOCOL must
        not. Whole patients held out, one scaler per fit, one configuration for every cohort. Two
        classes in two files is how UCL's millimetre readouts and HC18's would stop being
        comparable.
        """
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(features)
        model = Ridge(alpha=self.probes.ridge_alpha).fit(scaler.transform(features), target)
        return Fitted(scaler, model)

    def out_of_fold_ridge(self, features: np.ndarray, target: np.ndarray,
                          patient: np.ndarray) -> np.ndarray:
        """One prediction per row from a ridge that never saw that row's patient.

        **Returns NaN throughout rather than falling back to a row-wise split**, and that is the
        behaviour worth preserving exactly. A row-wise split puts the same pregnancy on both sides
        and the model scores memorisation, which reads as a strong result and not as a broken one.
        An all-NaN column is visibly absent; a memorised R-squared of 0.95 is not.

        The guard is the retired one, unchanged: fewer than two patient blocks, or fewer rows than
        blocks, and nothing is fitted. The fold partition itself is :meth:`folds`, which
        ``checks/equivalence_generation_a.py`` already proves identical to the retired stride for
        every patient count.
        """
        target = np.asarray(target, dtype=float)
        unique = np.unique(patient)
        splits = min(self.probes.folds, len(unique))
        if splits < 2 or len(target) < splits:
            return np.full_like(target, np.nan)

        prediction = np.zeros_like(target)
        for mask in self.folds(patient):
            fitted = self.fit_ridge(features[~mask], target[~mask])
            prediction[mask] = fitted.predict(features[mask])
        return prediction

    def r2(self, features: np.ndarray, target: np.ndarray, patient: np.ndarray) -> float:
        """Out-of-fold R-squared with whole patients held out.

        Against the target's own mean, not against a per-fold mean: the quantity reported is how
        much of the cohort's variation the encoder explains, and a per-fold baseline would make the
        number depend on the fold sizes. NaN if any prediction is missing, so a partially fitted
        column cannot be averaged into a table.
        """
        target = np.asarray(target, dtype=float)
        prediction = self.out_of_fold_ridge(features, target, patient)
        if not np.isfinite(prediction).all():
            return float("nan")
        residual = float(((target - prediction) ** 2).sum())
        total = float(((target - target.mean()) ** 2).sum())
        return 1.0 - residual / total if total else float("nan")

    @property
    def ridge_label(self) -> str:
        """The regression probe's configuration, as it appears in a result file."""
        return "ridge(alpha=%s, grouped %d-fold)" % (self.probes.ridge_alpha, self.probes.folds)

    def out_of_fold(self, features: np.ndarray, labels: np.ndarray, patient: np.ndarray,
                    estimator: str = "linear", class_weight=None,
                    rescale: bool = True) -> np.ndarray:
        """One prediction per row, each from a probe that never saw that row's patient.

        The only honest way to quote an in-distribution number beside an unseen-scanner one. A
        probe fitted and scored on the same rows reports its capacity, and the comparison the paper
        makes is between two generalisation numbers.
        """
        labels = np.asarray(labels)
        predicted = np.empty_like(labels)
        for mask in self.folds(patient):
            fitted = self.fit(features[~mask], labels[~mask], estimator, class_weight, rescale)
            predicted[mask] = fitted.predict(features[mask])
        return predicted

    def decodability(self, features: np.ndarray, labels: dict, patient: np.ndarray,
                     estimator: str = "linear", save_predictions: bool = False) -> dict:
        """Pooled out-of-fold accuracy for each declared target, raw and chance-corrected.

        Both scales are reported and neither replaces the other. The correction divides by
        ``1 - chance``, which magnifies a difference by 1.2 for the plane and 1.5 for the scanner,
        so a raw gap and a corrected gap are different numbers; and two label spaces with different
        class counts cannot be compared at all without it.

        If ``save_predictions=True``, saves out-of-fold prediction vectors as required by the
        5 Nov 2026 freeze (save_out_of_fold_predictions: true).
        """
        out = {}
        for target, values in labels.items():
            classes = self.classes_of(target)
            values = np.asarray(values)
            predicted = self.out_of_fold(features, values, patient, estimator)
            raw = self.balanced_accuracy(values, predicted)
            record = {"balanced": raw,
                      "top_one": float(np.mean(predicted == values)),
                      "corrected": float(self.probes.corrected(raw, classes)),
                      "chance": float(self.probes.chance(classes)),
                      "classes": classes,
                      "estimator": estimator}
            if save_predictions:
                record["predictions"] = predicted
            out[target] = record
        return out

    # ---- erasure, and the control that makes it readable -----------------------------------------

    @staticmethod
    def leace(rows: np.ndarray, concept: np.ndarray, eps: float = 1e-6) -> tuple:
        """LEACE (Belrose et al., NeurIPS 2023): the least-squares-optimal linear erasure.

        The affine map that makes the concept unpredictable by any linear probe while moving the
        features as little as possible. Transcribed from the project's own implementation rather
        than rewritten from the paper, so the operator whose neighbourhoods are read here is the
        one whose probe numbers are already on record.

        Returns the eraser and the rank of the concept subspace it removes. The rank comes from the
        whitened cross-covariance rather than from the class count, because the two disagree
        whenever a training set is missing a class and the control has to match the rank actually
        removed rather than the one a reader would assume.
        """
        classes = np.unique(concept)
        indicator = np.eye(len(classes))[np.searchsorted(classes, concept)]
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
        projector = (np.eye(width)
                     - unwhiten @ (mapped @ np.linalg.pinv(mapped.T @ mapped) @ mapped.T) @ whiten)
        return (lambda matrix: (matrix - mean) @ projector.T + mean), rank

    @staticmethod
    def random_erasure(width: int, rank: int, seed: int) -> Erasure:
        """Remove the same number of directions, chosen without reference to any label."""
        rng = np.random.default_rng(seed)
        basis = np.linalg.qr(rng.normal(size=(width, rank)))[0]
        projector = np.eye(width) - basis @ basis.T
        return lambda matrix: matrix @ projector.T

    def erasure(self, features: np.ndarray, concept: np.ndarray, labels: dict,
                patient: np.ndarray, seed: int | None = None,
                estimator: str = "mlp") -> dict:
        """Decodability on the untouched features, after LEACE, and after the matched control.

        The three arms share one feature matrix, one fold split and one rank, so the only thing
        that differs between them is which subspace was removed. Without the random arm a fall in
        accuracy says nothing at all: removing any two directions of a 150-dimensional space costs
        something, and only the excess over that cost belongs to the concept.

        The eraser is fitted on every row, which is deliberate and is not a leak of the kind it
        looks like: the concept being erased is the scanner, the probe is scored out of fold, and
        fitting the eraser inside each fold instead would make the erasure itself a different
        operator per fold and the rank a mean rather than a number.
        """
        seed = self.probes.seed if seed is None else int(seed)
        features = np.asarray(features, dtype=np.float64)
        eraser, rank = self.leace(features, np.asarray(concept))
        control = self.random_erasure(features.shape[1], rank, seed)
        arms = {"none": features, "leace": eraser(features),
                "random_rank_matched": control(features)}
        return {"rank": int(rank), "seed": int(seed), "estimator": estimator,
                "arms": {name: self.decodability(matrix, labels, patient, estimator)
                         for name, matrix in arms.items()}}

    # ---- E.1, the per-scanner shift ----------------------------------------------------------------

    def _plane_scales(self, value: float) -> dict:
        return {"raw": float(value),
                "corrected": float(self.probes.corrected(value, self.classes_of("plane")))}

    def scanner_shift(self, features: np.ndarray, plane: np.ndarray, scanner: np.ndarray,
                      patient: np.ndarray) -> dict:
        """Plane accuracy on held-out patients against an unseen scanner, per scanner and in mean.

        The estimator question this answers is not cosmetic. The published pair, 0.870 against
        0.718, puts a POOLED out-of-fold value next to a POOLED leave-one-machine-out value, and
        the two pool over different things: the reference pools three scanners that every training
        fold had seen, while the unseen arm pools three classifiers that each missed a different
        scanner. So this returns the matched partner as well, the same out-of-fold predictions read
        one scanner at a time, and the per-scanner difference between the two. Both terms of that
        difference are scored on exactly the same rows, so what is left is the cost of never having
        seen the scanner and nothing else.

        The mean over scanners and the pooled value also answer different questions, and the
        scanners here are very unequal in size. The mean over held-out scanners is the one that
        matches the sentence the paper makes, "how much does an unseen scanner cost on average over
        scanners", and the pooled value weights by how many frames each scanner contributed.
        """
        plane, scanner = np.asarray(plane), np.asarray(scanner)

        pooled = np.empty_like(plane)
        per_fold = []
        for mask in self.folds(patient):
            predicted = self.fit_linear(features[~mask], plane[~mask]).predict(features[mask])
            pooled[mask] = predicted
            per_fold.append(self.balanced_accuracy(plane[mask], predicted))

        reference_raw, planes_present = {}, {}
        for held in sorted(set(scanner.tolist())):
            rows = scanner == held
            if not rows.any():
                continue
            reference_raw[held] = self.balanced_accuracy(plane[rows], pooled[rows])
            planes_present[held] = int(len(np.unique(plane[rows])))
        reference = {
            "pooled_out_of_fold": self._plane_scales(self.balanced_accuracy(plane, pooled)),
            "mean_over_folds": self._plane_scales(float(np.mean(per_fold))),
            "per_fold_raw": per_fold,
            "per_scanner_raw": reference_raw,
            "per_scanner_corrected": {name: self._plane_scales(value)["corrected"]
                                      for name, value in reference_raw.items()},
            "mean_over_scanners": self._plane_scales(float(np.mean(list(reference_raw.values())))),
            "n_planes_present_per_scanner": planes_present,
        }

        unseen = np.empty_like(plane)
        covered = np.zeros(len(plane), dtype=bool)
        unseen_raw, sizes = {}, {}
        for held in sorted(set(scanner.tolist())):
            mask = scanner == held
            if mask.all() or not mask.any():
                continue
            predicted = self.fit_linear(features[~mask], plane[~mask]).predict(features[mask])
            unseen[mask] = predicted
            covered |= mask
            unseen_raw[held] = self.balanced_accuracy(plane[mask], predicted)
            sizes[held] = int(mask.sum())
        shift = {
            "pooled_over_held_out_scanners":
                self._plane_scales(self.balanced_accuracy(plane[covered], unseen[covered])),
            "mean_over_held_out_scanners":
                self._plane_scales(float(np.mean(list(unseen_raw.values())))),
            "per_held_out_scanner_raw": unseen_raw,
            "per_held_out_scanner_corrected": {name: self._plane_scales(value)["corrected"]
                                               for name, value in unseen_raw.items()},
            "n_rows_per_held_out_scanner": sizes,
        }

        def gap(left: str, right: str) -> dict:
            return {scale: reference[left][scale] - shift[right][scale]
                    for scale in ("raw", "corrected")}

        decrease = {
            "printed_pairing_pooled_minus_pooled":
                gap("pooled_out_of_fold", "pooled_over_held_out_scanners"),
            "matched_mean_minus_mean": gap("mean_over_folds", "mean_over_held_out_scanners"),
            "reference_pooled_minus_shift_mean":
                gap("pooled_out_of_fold", "mean_over_held_out_scanners"),
            "per_scanner_matched_raw": {
                held: reference_raw[held] - unseen_raw[held]
                for held in unseen_raw if held in reference_raw},
            "mean_per_scanner_matched": gap("mean_over_scanners",
                                            "mean_over_held_out_scanners"),
        }
        return {"reference_patient_split": reference, "unseen_scanner": shift,
                "decrease": decrease}

    # ---- the neighbourhood -------------------------------------------------------------------------

    @staticmethod
    def neighbours(rows: np.ndarray, patient: np.ndarray, k: int = NEIGHBOUR_K) -> tuple:
        """The k nearest frames of a DIFFERENT patient, and how many of the k nearest overall
        were the same patient's.

        Excluding the query's own patient is the whole measurement. A patient contributes many
        frames of the same anatomy on the same machine, so without the exclusion the purity of any
        property constant within a patient, which the scanner is, is read off the patient rather
        than off the representation. The discarded same-patient hits are returned rather than
        thrown away because their count is the size of the confound being removed.
        """
        rows = np.asarray(rows, dtype=np.float64)
        patient = np.asarray(patient)
        count = len(rows)
        found = np.full((count, k), -1, dtype=np.int64)
        same_patient = np.zeros(count, dtype=np.int64)
        squared = (rows ** 2).sum(axis=1)

        for start in range(0, count, CHUNK):
            stop = min(start + CHUNK, count)
            block = (squared[start:stop, None] + squared[None, :]
                     - 2.0 * (rows[start:stop] @ rows.T))
            for offset in range(stop - start):
                index = start + offset
                distance = block[offset]
                distance[index] = np.inf
                order = np.argpartition(distance, min(k, len(distance) - 1))[:k]
                order = order[np.argsort(distance[order])]
                same_patient[index] = int((patient[order] == patient[index]).sum())

                eligible = patient != patient[index]
                eligible[index] = False
                masked = np.where(eligible, distance, np.inf)
                take = np.argpartition(masked, min(k, len(masked) - 1))[:k]
                found[index] = take[np.argsort(masked[take])]
        return found, same_patient

    @staticmethod
    def _vote(found: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Majority label among the neighbours, ties going to the lowest label.

        A deterministic tie-break rather than a random one: with k = 10 and three scanners ties are
        common, and a random break would make the accuracy depend on a seed that nothing else in
        this module depends on. It does bias the figure towards whichever class sorts first, which
        is why the kNN accuracy is read beside the purity rather than alone.
        """
        labels, coded = np.unique(values, return_inverse=True)
        tally = np.zeros((len(found), len(labels)), dtype=np.int64)
        np.add.at(tally, (np.arange(len(found))[:, None], coded[found]), 1)
        return labels[tally.argmax(axis=1)]

    def neighbourhood(self, rows: np.ndarray, labels: dict, patient: np.ndarray,
                      k: int = NEIGHBOUR_K) -> dict:
        """kNN accuracy beside neighbourhood purity, for each declared factor.

        The two are different questions about the same neighbourhood and they come apart. Purity
        asks what share of a frame's neighbours carry its own value; kNN accuracy asks whether the
        majority of them does. A factor can sit barely above chance on purity and still be
        classified almost perfectly, because the majority only has to tip the right way, and the
        pair is what separates "the neighbourhood is organised by this" from "this is recoverable
        from the neighbourhood". Reporting either one alone has been the source of the confusion
        this method exists to end.

        The purity chance rate is what a random frame from another patient would share, estimated
        over every seventh query; see :data:`CHANCE_STRIDE` for why it is an estimate.
        """
        patient = np.asarray(patient)
        found, same_patient = self.neighbours(rows, patient, k)
        out = {"k": int(k), "same_patient_in_top_k": float(same_patient.mean()), "factors": {}}
        for target, values in labels.items():
            classes = self.classes_of(target)
            values = np.asarray(values)
            observed = float((values[found] == values[:, None]).mean())
            chance = float(np.mean([(values[patient != patient[row]] == values[row]).mean()
                                    for row in range(0, len(values), CHANCE_STRIDE)]))
            voted = self._vote(found, values)
            balanced = self.balanced_accuracy(values, voted)
            out["factors"][target] = {
                "knn_accuracy": float(np.mean(voted == values)),
                "knn_balanced": balanced,
                "knn_corrected": float(self.probes.corrected(balanced, classes)),
                "purity_observed": observed,
                "purity_chance": chance,
                "purity_excess": observed - chance,
                # Bounded by 1 for every factor, unlike the lift the released code also carried:
                # a lift's ceiling is 1/chance, so it ranks how rare a factor is rather than how
                # strongly the neighbourhood is organised by it.
                "purity_corrected": ((observed - chance) / (1.0 - chance)
                                     if chance < 1.0 else float("nan")),
                "classes": classes,
            }
        return out
