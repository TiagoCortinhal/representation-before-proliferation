# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""The probes, the erasures, the per-scanner shift and neighbourhood readouts."""

from __future__ import annotations

import numpy as np

from ...config import Config
from .classification import (
    balanced_accuracy as _balanced_accuracy,
    fit_linear as _fit_linear,
    fit_mlp as _fit_mlp,
    neighbours as _neighbours,
    vote_neighbours as _vote_neighbours,
)
from .erasure import (
    leace as _leace,
    random_erasure as _random_erasure,
)
from .folds import (
    CHANCE_STRIDE,
    NEIGHBOUR_K,
    TARGET_CLASSES,
    Erasure,
    Fitted,
)
from .regression import (
    fit_ridge as _fit_ridge,
    out_of_fold_ridge as _out_of_fold_ridge,
    r2_score as _r2_score,
)
from .subspaces import (
    evaluate_subspace_probe as _evaluate_subspace_probe,
    project_to_basis as _project_to_basis,
)


class ProbeSuite:
    """The probes, erasures, per-scanner shift, and neighbourhood readouts."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.probes = self.config.probes

    def folds(self, patient: np.ndarray) -> list:
        """Boolean held-out masks, one per fold, with degenerate ones dropped."""
        patient = np.asarray(patient)
        masks = [
            np.isin(patient, block)
            for block in self.probes.fold_assignment(np.unique(patient))
        ]
        return [mask for mask in masks if mask.any() and not mask.all()]

    def classes_of(self, target: str) -> int:
        if target not in TARGET_CLASSES:
            raise KeyError(
                "%r is not a declared target; one of %s"
                % (target, sorted(TARGET_CLASSES))
            )
        return int(getattr(self.probes, TARGET_CLASSES[target]))

    @property
    def label(self) -> str:
        """The probe's configuration as one string, as it appears in result files."""
        return "logreg(width=full, whiten=False, C=%s)" % self.probes.logistic_c

    @staticmethod
    def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
        """Mean per-class recall."""
        return _balanced_accuracy(truth, prediction)

    def fit_linear(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        class_weight=None,
        rescale: bool = True,
    ) -> Fitted:
        """Multinomial logistic regression at the configured penalty."""
        return _fit_linear(
            features,
            labels,
            c_val=self.probes.logistic_c,
            max_iter=self.probes.max_iter,
            class_weight=class_weight,
            rescale=rescale,
        )

    def fit_mlp(
        self, features: np.ndarray, labels: np.ndarray, rescale: bool = True
    ) -> Fitted:
        """One hidden layer at configured size, early stopped on validation split."""
        return _fit_mlp(
            features,
            labels,
            hidden_layer_sizes=(self.probes.mlp_hidden,),
            alpha=self.probes.mlp_alpha,
            max_iter=self.probes.max_iter,
            validation_fraction=self.probes.mlp_validation,
            seed=self.probes.seed,
            rescale=rescale,
        )

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        estimator: str = "linear",
        class_weight=None,
        rescale: bool = True,
    ) -> Fitted:
        if estimator == "linear":
            return self.fit_linear(features, labels, class_weight, rescale)
        if estimator == "mlp":
            if class_weight is not None:
                raise ValueError(
                    "MLPClassifier has no class_weight; reweighting the multilayer "
                    "probe would need sample weights and would not be the same arm"
                )
            return self.fit_mlp(features, labels, rescale)
        raise ValueError(
            "estimator must be 'linear' or 'mlp', not %r" % estimator
        )

    def fit_ridge(self, features: np.ndarray, target: np.ndarray) -> Fitted:
        """Ridge at configured penalty, with scaler fitted inside the fold."""
        return _fit_ridge(features, target, alpha=self.probes.ridge_alpha)

    def out_of_fold_ridge(
        self, features: np.ndarray, target: np.ndarray, patient: np.ndarray
    ) -> np.ndarray:
        """One prediction per row from a ridge that never saw that row's patient."""
        return _out_of_fold_ridge(
            features,
            target,
            patient,
            folds_masks=self.folds(patient),
            alpha=self.probes.ridge_alpha,
            max_folds=self.probes.folds,
        )

    def r2(
        self, features: np.ndarray, target: np.ndarray, patient: np.ndarray
    ) -> float:
        """Out-of-fold R-squared with whole patients held out."""
        return _r2_score(
            features,
            target,
            patient,
            folds_masks=self.folds(patient),
            alpha=self.probes.ridge_alpha,
            max_folds=self.probes.folds,
        )

    @property
    def ridge_label(self) -> str:
        """The regression probe's configuration, as it appears in a result file."""
        return "ridge(alpha=%s, grouped %d-fold)" % (
            self.probes.ridge_alpha,
            self.probes.folds,
        )

    def out_of_fold(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        patient: np.ndarray,
        estimator: str = "linear",
        class_weight=None,
        rescale: bool = True,
    ) -> np.ndarray:
        """One prediction per row from a probe that never saw that row's patient."""
        labels = np.asarray(labels)
        predicted = np.empty_like(labels)
        for mask in self.folds(patient):
            fitted = self.fit(
                features[~mask],
                labels[~mask],
                estimator,
                class_weight,
                rescale,
            )
            predicted[mask] = fitted.predict(features[mask])
        return predicted

    def decodability(
        self,
        features: np.ndarray,
        labels: dict,
        patient: np.ndarray,
        estimator: str = "linear",
        save_predictions: bool = False,
    ) -> dict:
        """Pooled out-of-fold accuracy for each target, raw and chance-corrected."""
        out = {}
        for target, values in labels.items():
            classes = self.classes_of(target)
            values = np.asarray(values)
            predicted = self.out_of_fold(features, values, patient, estimator)
            raw = self.balanced_accuracy(values, predicted)
            record = {
                "balanced": raw,
                "top_one": float(np.mean(predicted == values)),
                "corrected": float(self.probes.corrected(raw, classes)),
                "chance": float(self.probes.chance(classes)),
                "classes": classes,
                "estimator": estimator,
            }
            if save_predictions:
                record["predictions"] = predicted
            out[target] = record
        return out

    @staticmethod
    def project_to_basis(features: np.ndarray, basis: np.ndarray) -> np.ndarray:
        """Project feature matrix onto an orthonormal basis."""
        return _project_to_basis(features, basis)

    def evaluate_subspace_probe(
        self,
        features: np.ndarray,
        basis: np.ndarray,
        labels: np.ndarray,
        patient: np.ndarray,
        target_name: str = "plane",
        n_null_draws: int = 10,
        seed: int = 0,
    ) -> dict:
        """Evaluate out-of-fold probe in subspace vs. random null of matched rank."""
        return _evaluate_subspace_probe(
            features=features,
            basis=basis,
            labels=labels,
            patient=patient,
            oof_evaluator=lambda x, y, p: self.out_of_fold(
                x, y, p, estimator="linear"
            ),
            balanced_acc_fn=self.balanced_accuracy,
            corrected_fn=self.probes.corrected,
            classes=self.classes_of(target_name),
            target_name=target_name,
            n_null_draws=n_null_draws,
            seed=seed,
        )

    @staticmethod
    def leace(
        rows: np.ndarray, concept: np.ndarray, eps: float = 1e-6
    ) -> tuple[Erasure, int]:
        """LEACE (Belrose et al., NeurIPS 2023): linear concept erasure."""
        return _leace(rows, concept, eps=eps)

    @staticmethod
    def random_erasure(width: int, rank: int, seed: int) -> Erasure:
        """Remove the same number of directions, chosen without reference to labels."""
        return _random_erasure(width, rank, seed)

    def erasure(
        self,
        features: np.ndarray,
        concept: np.ndarray,
        labels: dict,
        patient: np.ndarray,
        seed: int | None = None,
        estimator: str = "mlp",
    ) -> dict:
        """Decodability on raw features, after LEACE, and after matched control."""
        seed = self.probes.seed if seed is None else int(seed)
        features = np.asarray(features, dtype=np.float64)
        eraser, rank = self.leace(features, np.asarray(concept))
        control = self.random_erasure(features.shape[1], rank, seed)
        arms = {
            "none": features,
            "leace": eraser(features),
            "random_rank_matched": control(features),
        }
        return {
            "rank": int(rank),
            "seed": int(seed),
            "estimator": estimator,
            "arms": {
                name: self.decodability(
                    matrix, labels, patient, estimator
                )
                for name, matrix in arms.items()
            },
        }

    def _plane_scales(self, value: float) -> dict:
        return {
            "raw": float(value),
            "corrected": float(
                self.probes.corrected(value, self.classes_of("plane"))
            ),
        }

    def scanner_shift(
        self,
        features: np.ndarray,
        plane: np.ndarray,
        scanner: np.ndarray,
        patient: np.ndarray,
    ) -> dict:
        """Plane accuracy on held-out patients against unseen scanner."""
        plane, scanner = np.asarray(plane), np.asarray(scanner)

        pooled = np.empty_like(plane)
        per_fold = []
        for mask in self.folds(patient):
            predicted = self.fit_linear(
                features[~mask], plane[~mask]
            ).predict(features[mask])
            pooled[mask] = predicted
            per_fold.append(self.balanced_accuracy(plane[mask], predicted))

        reference_raw, planes_present = {}, {}
        for held in sorted(set(scanner.tolist())):
            rows = scanner == held
            if not rows.any():
                continue
            reference_raw[held] = self.balanced_accuracy(
                plane[rows], pooled[rows]
            )
            planes_present[held] = int(len(np.unique(plane[rows])))
        reference = {
            "pooled_out_of_fold": self._plane_scales(
                self.balanced_accuracy(plane, pooled)
            ),
            "mean_over_folds": self._plane_scales(float(np.mean(per_fold))),
            "per_fold_raw": per_fold,
            "per_scanner_raw": reference_raw,
            "per_scanner_corrected": {
                name: self._plane_scales(value)["corrected"]
                for name, value in reference_raw.items()
            },
            "mean_over_scanners": self._plane_scales(
                float(np.mean(list(reference_raw.values())))
            ),
            "n_planes_present_per_scanner": planes_present,
        }

        unseen = np.empty_like(plane)
        covered = np.zeros(len(plane), dtype=bool)
        unseen_raw, sizes = {}, {}
        for held in sorted(set(scanner.tolist())):
            mask = scanner == held
            if mask.all() or not mask.any():
                continue
            predicted = self.fit_linear(
                features[~mask], plane[~mask]
            ).predict(features[mask])
            unseen[mask] = predicted
            covered |= mask
            unseen_raw[held] = self.balanced_accuracy(plane[mask], predicted)
            sizes[held] = int(mask.sum())
        shift = {
            "pooled_over_held_out_scanners": self._plane_scales(
                self.balanced_accuracy(plane[covered], unseen[covered])
            ),
            "mean_over_held_out_scanners": self._plane_scales(
                float(np.mean(list(unseen_raw.values())))
            ),
            "per_held_out_scanner_raw": unseen_raw,
            "per_held_out_scanner_corrected": {
                name: self._plane_scales(value)["corrected"]
                for name, value in unseen_raw.items()
            },
            "n_rows_per_held_out_scanner": sizes,
        }

        def gap(left: str, right: str) -> dict:
            return {
                scale: reference[left][scale] - shift[right][scale]
                for scale in ("raw", "corrected")
            }

        decrease = {
            "printed_pairing_pooled_minus_pooled": gap(
                "pooled_out_of_fold", "pooled_over_held_out_scanners"
            ),
            "matched_mean_minus_mean": gap(
                "mean_over_folds", "mean_over_held_out_scanners"
            ),
            "reference_pooled_minus_shift_mean": gap(
                "pooled_out_of_fold", "mean_over_held_out_scanners"
            ),
            "per_scanner_matched_raw": {
                held: reference_raw[held] - unseen_raw[held]
                for held in unseen_raw
                if held in reference_raw
            },
            "mean_per_scanner_matched": gap(
                "mean_over_scanners", "mean_over_held_out_scanners"
            ),
        }
        return {
            "reference_patient_split": reference,
            "unseen_scanner": shift,
            "decrease": decrease,
        }

    @staticmethod
    def neighbours(
        rows: np.ndarray, patient: np.ndarray, k: int = NEIGHBOUR_K
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest frames of a DIFFERENT patient, and same-patient hit count."""
        return _neighbours(rows, patient, k=k)

    @staticmethod
    def _vote(found: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Majority label among neighbours with deterministic tie-break."""
        return _vote_neighbours(found, values)

    def neighbourhood(
        self,
        rows: np.ndarray,
        labels: dict,
        patient: np.ndarray,
        k: int = NEIGHBOUR_K,
    ) -> dict:
        """kNN accuracy beside neighbourhood purity, for each declared factor."""
        patient = np.asarray(patient)
        found, same_patient = self.neighbours(rows, patient, k)
        out = {
            "k": int(k),
            "same_patient_in_top_k": float(same_patient.mean()),
            "factors": {},
        }
        for target, values in labels.items():
            classes = self.classes_of(target)
            values = np.asarray(values)
            observed = float((values[found] == values[:, None]).mean())
            chance = float(
                np.mean(
                    [
                        (values[patient != patient[row]] == values[row]).mean()
                        for row in range(0, len(values), CHANCE_STRIDE)
                    ]
                )
            )
            voted = self._vote(found, values)
            balanced = self.balanced_accuracy(values, voted)
            out["factors"][target] = {
                "knn_accuracy": float(np.mean(voted == values)),
                "knn_balanced": balanced,
                "knn_corrected": float(
                    self.probes.corrected(balanced, classes)
                ),
                "purity_observed": observed,
                "purity_chance": chance,
                "purity_excess": observed - chance,
                "purity_corrected": (
                    (observed - chance) / (1.0 - chance)
                    if chance < 1.0
                    else float("nan")
                ),
                "classes": classes,
            }
        return out
