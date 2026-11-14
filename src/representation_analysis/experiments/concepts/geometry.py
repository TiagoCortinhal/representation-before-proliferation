# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Whether category geometry is organised by anatomical plane or acquisition."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np

from ...config import CATCH_ALL, Config
from ...measures import Interval, Resampler
from .concept_cohorts import ConceptCohortsMixin
from .concept_structures import (
    BALANCED_DRAWS,
    CategorySpace,
    Contrasts,
    DROPPED_ACQUISITION,
    EXTERNAL_MIN_CELL,
    EXTERNAL_WIDTH,
    GROUPS,
    H0_SUBSETS,
    MINIMUM_KEPT_FRACTION,
    NO_CATEGORY,
    PER_CATEGORY,
    SPLITS,
    TERMS,
    replicate_splits,
)
from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements

__all__ = [
    "BALANCED_DRAWS",
    "CategorySpace",
    "Contrasts",
    "DROPPED_ACQUISITION",
    "EXTERNAL_MIN_CELL",
    "EXTERNAL_WIDTH",
    "GROUPS",
    "Geometry",
    "GeometryAnalysis",
    "H0_SUBSETS",
    "MINIMUM_KEPT_FRACTION",
    "NO_CATEGORY",
    "PER_CATEGORY",
    "SPLITS",
    "TERMS",
    "replicate_splits",
]


class Geometry(ConceptCohortsMixin):
    """H.0, H.1 and H.2 on cross-validated distances between centroids."""

    def __init__(
        self,
        config: Config | None = None,
        prescale: str = "standardise",
    ):
        self.config = config or Config()
        self.probes = self.config.probes
        self.prescale = prescale
        self.sampler = Resampler(
            groups=self.probes.jackknife_groups,
            seed=self.probes.seed,
            half_samples=self.probes.half_samples,
        )

    # ---- entries and contrasts ----

    def contrasts(self, setup: CategorySpace) -> Contrasts:
        """Single-factor entries, two indicators, and named deletion subsets."""
        left, right = np.triu_indices(setup.n_categories, k=1)
        same_acq = setup.acquisition[left] == setup.acquisition[right]
        same_plane = setup.plane[left] == setup.plane[right]
        return Contrasts(
            plane_change=same_acq & ~same_plane,
            acquisition_change=same_plane & ~same_acq,
            different_plane=(~same_plane).astype(float),
            different_acquisition=(~same_acq).astype(float),
            subsets=self._subsets(setup, left, right),
        )

    def _subsets(
        self,
        setup: CategorySpace,
        left: np.ndarray,
        right: np.ndarray,
    ) -> dict:
        """Entries surviving each deletion subset."""
        out = {"all": np.ones(len(left), dtype=bool)}
        for level in sorted(set(setup.acquisition.tolist())):
            if level not in DROPPED_ACQUISITION:
                continue
            kept = setup.acquisition != level
            out[f"without_{level.replace(' ', '_')}"] = kept[left] & kept[right]

        if CATCH_ALL in set(setup.plane.tolist()):
            kept = setup.plane != CATCH_ALL
            out[f"without_plane_{CATCH_ALL}"] = kept[left] & kept[right]
            for level in DROPPED_ACQUISITION:
                key = f"without_{level.replace(' ', '_')}"
                if key in out:
                    out[f"{key}_and_plane_{CATCH_ALL}"] = (
                        out[key] & out[f"without_plane_{CATCH_ALL}"]
                    )
        return out

    # ---- distances ----

    def _halvings(
        self,
        code: np.ndarray,
        patient: np.ndarray,
        n_splits: int,
        seed: int,
    ) -> list:
        """Stratified, patient-disjoint partitions into two halves."""
        from sklearn.model_selection import StratifiedGroupKFold

        ignored = np.zeros((len(code), 1))
        out = []
        for replicate in range(n_splits):
            splitter = StratifiedGroupKFold(
                n_splits=2, shuffle=True, random_state=seed + replicate
            )
            out.append(
                [held for _, held in splitter.split(ignored, code, groups=patient)]
            )
        return out

    @staticmethod
    def centroids(
        matrix: np.ndarray,
        code: np.ndarray,
        n_categories: int,
        rows: np.ndarray,
    ) -> np.ndarray:
        """Category means over rows, NaN for absent categories."""
        out = np.full((n_categories, matrix.shape[1]), np.nan, dtype=np.float64)
        picked = code[rows]
        for cat in range(n_categories):
            chosen = rows[picked == cat]
            if len(chosen):
                out[cat] = matrix[chosen].mean(0)
        return out

    @staticmethod
    def cross_validated_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Inner product of difference vectors over upper triangle."""
        rows, cols = np.triu_indices(len(left), k=1)
        diff_left = left[rows] - left[cols]
        diff_right = right[rows] - right[cols]
        return np.einsum("ij,ij->i", diff_left, diff_right)

    @staticmethod
    def normalise(vector: np.ndarray) -> np.ndarray:
        """Divide distance vector by its own mean entry."""
        mean = float(np.nanmean(vector))
        return vector / mean if abs(mean) > 1e-12 else vector

    def deletions(
        self,
        setup: CategorySpace,
        groups: int,
        rows: np.ndarray | None = None,
    ):
        """Yield kept row indices for each deleted patient group."""
        rows = np.arange(setup.n_rows) if rows is None else np.asarray(rows)
        labels = setup.patient[rows]
        for block in self.sampler.patient_groups(setup.patient, groups=groups):
            kept = rows[~np.isin(labels, block)]
            if len(kept) >= MINIMUM_KEPT_FRACTION * len(rows):
                yield kept

    def distances(
        self,
        setup: CategorySpace,
        rows: np.ndarray | None,
        n_splits: int,
        seed: int,
    ) -> dict:
        """Normalised distance vector per model averaged over n_splits halvings."""
        rows = np.arange(setup.n_rows) if rows is None else np.asarray(rows)
        code, patient = setup.code[rows], setup.patient[rows]
        halvings = self._halvings(code, patient, n_splits, seed)
        out = {}
        for name, matrix in setup.spaces.items():
            restricted = matrix[rows]
            draws = [
                self.cross_validated_distance(
                    self.centroids(restricted, code, setup.n_categories, p[0]),
                    self.centroids(restricted, code, setup.n_categories, p[1]),
                )
                for p in halvings
            ]
            out[name] = self.normalise(np.nanmean(draws, axis=0))
        return out

    # ---- regression ----

    @staticmethod
    def _standardised(values: np.ndarray) -> np.ndarray:
        vals = np.asarray(values, dtype=np.float64)
        spread = vals.std()
        return (vals - vals.mean()) / spread if spread > 0 else vals - vals.mean()

    def regression(
        self,
        vector: np.ndarray,
        different_plane: np.ndarray,
        different_acquisition: np.ndarray,
    ) -> dict:
        """Standardised coefficients and variance share explained."""
        measured = np.isfinite(vector)
        target = self._standardised(np.asarray(vector, dtype=np.float64)[measured])
        design = np.column_stack([
            np.ones(int(measured.sum())),
            self._standardised(np.asarray(different_plane)[measured]),
            self._standardised(np.asarray(different_acquisition)[measured]),
        ])
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ beta
        total = float(((target - target.mean()) ** 2).sum())
        r2 = (
            1.0 - float((residual ** 2).sum()) / total
            if total > 0
            else float("nan")
        )
        return {
            "plane": float(beta[1]),
            "acquisition": float(beta[2]),
            "r2": r2,
            "n_entries": int(measured.sum()),
        }

    # ---- H.1 and H.2 ----

    @staticmethod
    def _two_means(
        vector: np.ndarray,
        keep: np.ndarray,
        contrasts: Contrasts,
    ) -> tuple:
        plane_m = float(np.nanmean(vector[keep & contrasts.plane_change]))
        acq_m = float(np.nanmean(vector[keep & contrasts.acquisition_change]))
        return plane_m, acq_m

    def plane_against_acquisition(
        self,
        setup: CategorySpace,
        n_splits: int = SPLITS,
        seed: int | None = None,
        groups: int | None = None,
    ) -> dict:
        """H.1 and H.2 per model with patient jackknife on difference."""
        seed = self.probes.seed if seed is None else int(seed)
        groups = self.sampler.groups if groups is None else int(groups)
        contrasts = self.contrasts(setup)

        full = self.distances(setup, None, n_splits, seed)
        replicates = [
            self.distances(setup, kept, replicate_splits(n_splits), seed)
            for kept in self.deletions(setup, groups)
        ]

        out = {
            "design": {
                "n_splits": n_splits,
                "n_replicate_splits": replicate_splits(n_splits),
                "n_jackknife_groups": groups,
                "n_replicates": len(replicates),
                "seed": seed,
            },
            "entry_counts": contrasts.counts(),
            "subsets": {},
        }

        for name, keep in contrasts.subsets.items():
            if (
                (keep & contrasts.plane_change).sum() < 2
                or (keep & contrasts.acquisition_change).sum() < 2
            ):
                out["subsets"][name] = {"skipped": "fewer than two entries in arm"}
                continue
            per_model = {}
            for model, vector in full.items():
                p_mean, a_mean = self._two_means(vector, keep, contrasts)
                paired = [
                    self._two_means(rep[model], keep, contrasts)
                    for rep in replicates
                ]
                interval = self.sampler.paired(
                    a_mean,
                    p_mean,
                    [pr[1] for pr in paired],
                    [pr[0] for pr in paired],
                )
                per_model[model] = {
                    "plane_change_same_acquisition": p_mean,
                    "acquisition_change_same_plane": a_mean,
                    "acquisition_minus_plane": a_mean - p_mean,
                    "acquisition_minus_plane_interval": interval.as_dict(),
                    "interval_excludes_zero": not interval.includes_zero,
                    "regression_on_subset_entries": self.regression(
                        vector[keep],
                        contrasts.different_plane[keep],
                        contrasts.different_acquisition[keep],
                    ),
                    "regression_on_all_entries_for_contrast": self.regression(
                        vector,
                        contrasts.different_plane,
                        contrasts.different_acquisition,
                    ),
                }
            out["subsets"][name] = {
                "n_entries": int(keep.sum()),
                "per_model": per_model,
                "groups": self._group_means(setup, per_model),
            }
        return out

    @staticmethod
    def _group_means(setup: CategorySpace, per_model: dict) -> dict:
        """Collapse per-model metrics into group means."""
        out = {}
        for group in GROUPS:
            members = [name for name in setup.members(group) if name in per_model]
            if not members:
                continue
            rows = [per_model[name] for name in members]
            diffs = [row["acquisition_minus_plane"] for row in rows]
            fits = [row["regression_on_subset_entries"] for row in rows]
            out[group] = {
                "n_models": len(members),
                "n_with_acquisition_change_larger": int(
                    sum(1 for d in diffs if d > 0)
                ),
                "n_with_interval_excluding_zero": int(
                    sum(1 for r in rows if r["interval_excludes_zero"])
                ),
                "mean_acquisition_minus_plane": float(np.mean(diffs)),
                "mean_plane_change": float(
                    np.mean([r["plane_change_same_acquisition"] for r in rows])
                ),
                "mean_acquisition_change": float(
                    np.mean([r["acquisition_change_same_plane"] for r in rows])
                ),
                "mean_standardised_plane": float(
                    np.mean([fit["plane"] for fit in fits])
                ),
                "mean_standardised_acquisition": float(
                    np.mean([fit["acquisition"] for fit in fits])
                ),
                "n_with_standardised_acquisition_larger": int(
                    sum(1 for fit in fits if fit["acquisition"] > fit["plane"])
                ),
            }
        return out

    # ---- H.0: balanced design ----

    def balanced_rows(
        self,
        setup: CategorySpace,
        per_category: int,
        seed: int,
    ) -> tuple:
        """Draw per_category rows per category, keeping patients whole."""
        rng = np.random.default_rng(seed)
        chosen, cut_patients, short = [], 0, {}
        for cat in np.unique(setup.code[setup.code >= 0]):
            pool = np.flatnonzero(setup.code == cat)
            if len(pool) < per_category:
                short[int(cat)] = int(len(pool))
                chosen.append(pool)
                continue
            by_patient: dict = {}
            for r in pool:
                by_patient.setdefault(setup.patient[r], []).append(r)
            order = list(by_patient)
            rng.shuffle(order)
            taken: list = []
            for person in order:
                p_rows = np.asarray(by_patient[person])
                if len(taken) + len(p_rows) <= per_category:
                    taken.extend(p_rows.tolist())
                elif len(taken) < per_category:
                    need = per_category - len(taken)
                    taken.extend(
                        rng.choice(p_rows, size=need, replace=False).tolist()
                    )
                    cut_patients += 1
                if len(taken) == per_category:
                    break
            chosen.append(np.asarray(sorted(taken)))
        rows = np.concatenate(chosen)
        return rows, {
            "n_rows": int(len(rows)),
            "n_cut_patients": int(cut_patients),
            "categories_below_target": short,
        }

    def size_term(
        self,
        setup: CategorySpace,
        rows: np.ndarray,
        vectors: dict,
    ) -> dict:
        """Evaluate size confound contribution on sampled rows."""
        left, right = np.triu_indices(setup.n_categories, k=1)
        counts = np.array(
            [
                float((setup.code[rows] == pos).sum())
                for pos in range(setup.n_categories)
            ]
        )
        term = 1.0 / counts[left] + 1.0 / counts[right]
        distinct = int(len(np.unique(np.round(term, 12))))
        out = {
            "counts_min": float(counts.min()),
            "counts_max": float(counts.max()),
            "size_term_unique_values": distinct,
            "size_term_variance": float(np.var(term)),
        }
        if distinct == 1:
            out["spearman_with_size_term"] = None
            out["reading"] = (
                f"size term is constant at {term[0]:.6f}; removed by construction"
            )
        else:
            from scipy.stats import spearmanr

            out["spearman_with_size_term"] = {
                name: float(spearmanr(vec, term).statistic)
                for name, vec in vectors.items()
            }
            out["reading"] = "categories varied in count; size term non-constant"
        return out

    def balanced_draw(
        self,
        setup: CategorySpace,
        rows: np.ndarray,
        contrasts: Contrasts,
        n_splits: int,
        seed: int,
        design: dict,
    ) -> dict:
        """H.1, H.2 and regressions on one balanced draw."""
        vectors = self.distances(setup, rows, n_splits, seed)
        out = {
            "design": design,
            "size_term": self.size_term(setup, rows, vectors),
            "subsets": {},
        }
        for name, keep in contrasts.subsets.items():
            if (
                (keep & contrasts.plane_change).sum() < 2
                or (keep & contrasts.acquisition_change).sum() < 2
            ):
                out["subsets"][name] = {"skipped": "fewer than two entries in arm"}
                continue
            per_model = {}
            for model, vector in vectors.items():
                p_mean, a_mean = self._two_means(vector, keep, contrasts)
                per_model[model] = {
                    "plane_change_same_acquisition": p_mean,
                    "acquisition_change_same_plane": a_mean,
                    "acquisition_minus_plane": a_mean - p_mean,
                    "regression_on_subset_entries": self.regression(
                        vector[keep],
                        contrasts.different_plane[keep],
                        contrasts.different_acquisition[keep],
                    ),
                    "regression_on_all_entries_for_contrast": self.regression(
                        vector,
                        contrasts.different_plane,
                        contrasts.different_acquisition,
                    ),
                }
            out["subsets"][name] = {
                "n_entries": int(keep.sum()),
                "per_model": per_model,
            }
        return out

    def _coefficients(
        self,
        setup: CategorySpace,
        draw: dict,
        subsets: tuple,
    ) -> dict:
        """Group-mean coefficients and differences from one draw."""
        out: dict = {}
        for subset in subsets:
            block = draw["subsets"].get(subset)
            if not block or "per_model" not in block:
                continue
            here: dict = out.setdefault(subset, {})
            means: dict = {}
            for group in GROUPS:
                members = [
                    name for name in setup.members(group)
                    if name in block["per_model"]
                ]
                if not members:
                    continue
                for term in TERMS:
                    val = float(
                        np.mean([
                            block["per_model"][m]["regression_on_subset_entries"][term]
                            for m in members
                        ])
                    )
                    means[(group, term)] = val
                    here.setdefault(group, {})[term] = val
            for term in TERMS:
                for other in ("untrained", "pixels"):
                    if ("encoders", term) in means and (other, term) in means:
                        here.setdefault(f"encoders_minus_{other}", {})[term] = (
                            means[("encoders", term)] - means[(other, term)]
                        )
        return out

    @staticmethod
    def combine(point: float, patient_errors: list, over_draws: list) -> dict:
        """Combine within-draw and across-draw variance components."""
        within = [v for v in patient_errors if v is not None and np.isfinite(v)]
        across = np.asarray(
            [v for v in over_draws if np.isfinite(v)], dtype=float
        )
        patient_se = float(np.mean(within)) if within else float("nan")
        draw_se = (
            float(across.std(ddof=1) / np.sqrt(len(across)))
            if len(across) > 1
            else 0.0
        )
        combined = float(np.sqrt(np.nansum([patient_se ** 2, draw_se ** 2])))
        return {
            "point": float(point),
            "patient_se": patient_se,
            "draw_se": draw_se,
            "combined_se": combined,
            "ci95": [float(point - 1.96 * combined), float(point + 1.96 * combined)],
            "excludes_zero": bool(abs(point) > 1.96 * combined),
            "n_draws": int(len(across)),
        }

    def balanced_coefficients(
        self,
        setup: CategorySpace,
        draws: int = BALANCED_DRAWS,
        per_category: int = PER_CATEGORY,
        n_splits: int = SPLITS,
        seed: int | None = None,
        groups: int | None = None,
        subsets: tuple = H0_SUBSETS,
        progress=None,
    ) -> dict:
        """H.0: balanced coefficients with nested patient jackknife."""
        seed = self.probes.seed if seed is None else int(seed)
        groups = self.sampler.groups if groups is None else int(groups)
        contrasts = self.contrasts(setup)

        design, per_draw, patient_errors = [], [], []
        for idx in range(draws):
            rows, drawn = self.balanced_rows(setup, per_category, seed + idx)
            point = self._coefficients(
                setup,
                self.balanced_draw(
                    setup, rows, contrasts, n_splits, seed + idx, drawn
                ),
                subsets,
            )
            replicates = []
            for kept in self.deletions(setup, groups, rows):
                replicates.append(
                    self._coefficients(
                        setup,
                        self.balanced_draw(
                            setup,
                            kept,
                            contrasts,
                            n_splits,
                            seed + idx,
                            {
                                "n_rows": int(len(kept)),
                                "n_cut_patients": None,
                                "categories_below_target": {},
                            },
                        ),
                        subsets,
                    )
                )
            errors = {}
            for subset, per_group in point.items():
                for group, term_dict in per_group.items():
                    for term, val in term_dict.items():
                        series = [
                            rep[subset][group][term]
                            for rep in replicates
                            if subset in rep and group in rep[subset]
                        ]
                        errors.setdefault(subset, {}).setdefault(group, {})[term] = (
                            Resampler.jackknife(val, series).standard_error
                        )
            drawn["n_jackknife_replicates"] = len(replicates)
            design.append(drawn)
            per_draw.append(point)
            patient_errors.append(errors)
            if progress is not None:
                progress(idx, drawn)

        out = {
            "design": {
                "per_category": per_category,
                "n_draws": draws,
                "n_splits": n_splits,
                "n_jackknife_groups": groups,
                "seed": seed,
                "subsets_summarised": list(subsets),
                "per_draw": design,
            },
            "entry_counts": contrasts.counts(),
            "subsets": {},
        }
        for subset in per_draw[0]:
            for group in per_draw[0][subset]:
                for term in per_draw[0][subset][group]:
                    over_draws = [d[subset][group][term] for d in per_draw]
                    within = [d[subset][group][term] for d in patient_errors]
                    out["subsets"].setdefault(subset, {}).setdefault(group, {})[
                        term
                    ] = self.combine(float(np.mean(over_draws)), within, over_draws)
        return out

    # ---- external cohort arm ----

    def external_difference(
        self,
        setup: CategorySpace,
        n_splits: int = SPLITS,
        seed: int | None = None,
        groups: int | None = None,
    ) -> dict:
        """Group mean difference on external cohort with patient jackknife."""
        seed = self.probes.seed if seed is None else int(seed)
        groups = self.sampler.groups if groups is None else int(groups)
        contrasts = self.contrasts(setup)

        def group_means(rows: np.ndarray | None, splits: int) -> dict:
            vectors = self.distances(setup, rows, splits, seed)
            keep = contrasts.subsets["all"]
            out = {}
            for group in GROUPS:
                members = [n for n in setup.members(group) if n in vectors]
                if not members:
                    continue
                diffs = []
                for name in members:
                    p_mean, a_mean = self._two_means(vectors[name], keep, contrasts)
                    diffs.append(a_mean - p_mean)
                out[group] = float(np.mean(diffs))
            for other in ("untrained", "pixels"):
                if "encoders" in out and other in out:
                    out[f"encoders_minus_{other}"] = out["encoders"] - out[other]
            return out

        point = group_means(None, n_splits)
        replicates = [
            group_means(kept, replicate_splits(n_splits))
            for kept in self.deletions(setup, groups)
        ]
        return {
            "design": {
                "n_splits": n_splits,
                "n_replicate_splits": replicate_splits(n_splits),
                "n_jackknife_groups": groups,
                "n_replicates": len(replicates),
                "seed": seed,
            },
            "entry_counts": contrasts.counts(),
            "acquisition_minus_plane": {
                group: self._interval(
                    val,
                    [rep[group] for rep in replicates if group in rep],
                )
                for group, val in point.items()
            },
        }

    @staticmethod
    def _interval(point: float, replicates: list) -> dict:
        got: Interval = Resampler.jackknife(point, replicates)
        record = got.as_dict()
        record["excludes_zero"] = not got.includes_zero
        return record


# ---- registered analysis ----

@analyses.register()
class GeometryAnalysis(Analysis):
    """Category geometry: anatomical plane vs acquisition organisation."""

    name = "geometry"
    design = (
        "Whether category geometry is organised by anatomical plane or acquisition."
    )
    requires = Requirements(
        columns=("plane", "machine", "patient"),
        min_encoders=2,
        description="geometry needs plane/machine/patient for category distances",
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
        balanced: bool = True,
    ) -> None:
        super().__init__(config)
        self.cohort = cohort
        self.balanced = balanced

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--cohort",
            default="FETAL_PLANES",
            help="Cohort to analyse (default: FETAL_PLANES)",
        )
        parser.add_argument(
            "--balanced",
            action="store_true",
            help="Use balanced category design (default: True)",
        )
        parser.add_argument(
            "--out",
            type=Path,
            required=True,
            help="Output JSON path",
        )

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": self.cohort,
            "balanced": self.balanced,
            "note": "Category geometry - anatomical vs acquisition organisation",
            "hypotheses": [
                "H.1: plane change with acquisition fixed",
                "H.2: acquisition change with plane fixed",
                "H.0: balanced design",
            ],
        }
