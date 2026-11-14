# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Model stitching, and what survives it: labels, or geometry.

Stitching asks whether two encoders hold the same representation up to a linear
change of coordinates (Bansal, Nakkiran and Barak, NeurIPS 2021).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ...config import Config
from ...measures import Interval, ProbeSuite, Resampler
from ...registry import analyses
from ...registry.analysis_base import Analysis, Requirements
from .stitching_geometry import StitchingGeometryMixin
from .stitching_structures import (
    ALPHAS,
    CHUNK,
    GROUPED_BY,
    MAP_ALPHA,
    NEIGHBOURS,
    PROBE_MAX_ITER,
    TEST_FRACTION,
    WIDTH,
    Fold,
    PairScore,
    Property,
    RidgeMap,
    StitchMatrix,
)


def prepare(features, width: int | None = None) -> np.ndarray:
    """Standardise and reduce, at module level."""
    return Stitching().prepare(features, width)


class Stitching(StitchingGeometryMixin):
    """The retention matrix, per-property stitch, and geometry after map."""

    def __init__(
        self,
        config: Config | None = None,
        width: int | None = None,
    ) -> None:
        self.config = config or Config()
        self.probes = self.config.probes
        self.width = self.probes.width if width is None else width

    def load_spaces(
        self,
        cache,
        encoders: Iterable[str],
        keep: np.ndarray,
        width: int | None = None,
        whiten: bool = True,
        announce: bool = True,
    ) -> dict:
        """Each encoder's kept rows, reduced to width components."""
        cache_path = Path(cache)
        spaces = {}
        for name in encoders:
            rows = np.load(cache_path / f"E_{name}.npy")
            if keep is not None and len(rows) == len(keep):
                rows = rows[keep]
            spaces[name] = self.reduced(rows, whiten=whiten, width=width)
            if announce:
                print(f"  {name:<14} {spaces[name].shape}", flush=True)
        return spaces

    def reduced(
        self,
        features: np.ndarray,
        whiten: bool = True,
        width: int | None = None,
    ) -> np.ndarray:
        """Standardise, then reduce to width components."""
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        width_val = self.width if width is None else width
        scaled = StandardScaler().fit_transform(
            np.asarray(features, dtype=np.float64)
        )
        if width_val <= 0 or width_val >= scaled.shape[1]:
            return scaled
        return PCA(
            min(width_val, *scaled.shape),
            whiten=whiten,
            random_state=self.probes.seed,
        ).fit_transform(scaled)

    def prepare(
        self,
        features: np.ndarray,
        width: int | None = None,
    ) -> np.ndarray:
        """Standardise then whiten to a fixed width."""
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        width_val = self.width if width is None else width
        scaled = StandardScaler().fit_transform(
            np.asarray(features, dtype=np.float64)
        )
        return PCA(
            min(width_val, *scaled.shape),
            whiten=True,
            random_state=self.probes.seed,
        ).fit_transform(scaled)

    def load_spaces_for_features(
        self,
        features: dict,
        encoders: list,
        width: int | None = None,
    ) -> dict:
        """Build shared space from memory features using randomized PCA."""
        spaces = {}
        for name in encoders:
            if name not in features:
                raise KeyError(f"encoder {name} not in provided features")
            spaces[name] = self.reduced(
                features[name], whiten=True, width=width
            )
            print(f"  {name:<14} {spaces[name].shape}", flush=True)
        return spaces

    def standardised(self, features: np.ndarray) -> np.ndarray:
        """No reduction, keeping full dimension standardisation."""
        from sklearn.preprocessing import StandardScaler

        return StandardScaler().fit_transform(
            np.asarray(features, dtype=np.float64)
        )

    def spaces(
        self,
        source,
        cohort,
        names: Iterable[str],
        cache=None,
        rows: np.ndarray | None = None,
        report=None,
    ) -> dict:
        """Each named encoder's kept frames in the shared space."""
        built = {}
        for name in names:
            block = source.embedding(name, cohort, cache=cache, rows=rows)
            built[name] = self.reduced(block)
            if report is not None:
                report(f"  {name:<14} {built[name].shape}")
        return built

    def folds(
        self,
        plane: np.ndarray,
        patient: np.ndarray,
        count: int | None = None,
    ) -> list:
        """Patient-grouped folds using GroupKFold."""
        from sklearn.model_selection import GroupKFold

        count_val = self.probes.folds if count is None else count
        plane_arr = np.asarray(plane)
        splitter = GroupKFold(count_val)
        return [
            Fold(index, train, test)
            for index, (train, test) in enumerate(
                splitter.split(
                    plane_arr.reshape(-1, 1), plane_arr, groups=patient
                )
            )
        ]

    def plane_probe(self, rows: np.ndarray, plane: np.ndarray):
        """Target's probe read on mapped features."""
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            max_iter=PROBE_MAX_ITER, C=self.probes.logistic_c
        ).fit(rows, plane)

    def grouped_probe(self, rows: np.ndarray, labels: np.ndarray):
        """Configured multinomial probe for per-property readouts."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=self.probes.logistic_c, max_iter=self.probes.max_iter
            ),
        ).fit(rows, labels)

    @staticmethod
    def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
        """Mean per-class recall across valid classes."""
        t_arr, p_arr = np.asarray(truth), np.asarray(prediction)
        classes = np.unique(t_arr)
        recalls = [
            float((p_arr[t_arr == c] == c).mean())
            for c in classes
            if (t_arr == c).any()
        ]
        return float(np.mean(recalls)) if recalls else float("nan")

    @staticmethod
    def top_one(truth: np.ndarray, prediction: np.ndarray) -> float:
        """Top-1 classification accuracy."""
        return float((np.asarray(truth) == np.asarray(prediction)).mean())

    def metric(self, name: str):
        """Retrieve evaluation metric by name."""
        if name == "balanced":
            return self.balanced_accuracy
        if name == "top1":
            return self.top_one
        raise ValueError(f"metric must be 'balanced' or 'top1', not {name!r}")

    def matrix(
        self,
        spaces: dict,
        plane: np.ndarray,
        patient: np.ndarray,
        report=None,
    ) -> StitchMatrix:
        """Every ordered pair's out-of-fold stitched plane accuracy."""
        encoders = list(spaces)
        plane_arr = np.asarray(plane)
        size = len(plane_arr)
        predicted = {
            a: {b: np.full(size, -1) for b in encoders} for a in encoders
        }
        permuted = {b: np.full(size, -1) for b in encoders}
        alphas = {a: {b: [] for b in encoders} for a in encoders}
        fold_list = self.folds(plane_arr, patient)
        rng = np.random.default_rng(self.probes.seed)

        for fold in fold_list:
            probes = {
                b: self.plane_probe(
                    spaces[b][fold.train], plane_arr[fold.train]
                )
                for b in encoders
            }
            shuffle = rng.permutation(len(fold.train))
            for source in encoders:
                rows = spaces[source]
                for target in encoders:
                    mapping = RidgeMap.fit(
                        rows[fold.train], spaces[target][fold.train]
                    )
                    predicted[source][target][fold.test] = probes[
                        target
                    ].predict(mapping.apply(rows[fold.test]))
                    alphas[source][target].append(mapping.alpha)
                floor = RidgeMap.fit(
                    rows[fold.train][shuffle], rows[fold.train]
                )
                permuted[source][fold.test] = probes[source].predict(
                    floor.apply(rows[fold.test])
                )
            if report is not None:
                report(f"fold {fold.index + 1}/{len(fold_list)} done")

        stitched = {
            a: {
                b: self.balanced_accuracy(plane_arr, predicted[a][b])
                for b in encoders
            }
            for a in encoders
        }
        return StitchMatrix(
            encoders=encoders,
            stitched=stitched,
            self_accuracy={b: stitched[b][b] for b in encoders},
            permuted_floor={
                b: self.balanced_accuracy(plane_arr, permuted[b])
                for b in encoders
            },
            alphas={
                a: {b: float(np.median(alphas[a][b])) for b in encoders}
                for a in encoders
            },
            n=size,
            width=int(spaces[encoders[0]].shape[1]),
            classes=int(len(np.unique(plane_arr))),
            majority=float(np.bincount(plane_arr.astype(int)).max() / size),
        )

    @staticmethod
    def grouping(field: str, names: Iterable[str]) -> dict:
        """Extract encoder metadata attributes from the registry."""
        from ...encoders import registry

        out = {}
        for name in names:
            value = getattr(registry.get(name), field)
            if value != registry.UNRECORDED:
                out[name] = value
        return out

    def groupings(
        self,
        matrix: StitchMatrix,
        fields: Iterable[str] = GROUPED_BY,
    ) -> dict:
        """Evaluate within-group vs across-group retentions."""
        out = {}
        for field in fields:
            assignment = self.grouping(field, matrix.encoders)
            within, across, per_group = [], [], {}
            for (source, target), value in matrix.retentions().items():
                if (
                    np.isnan(value)
                    or source not in assignment
                    or target not in assignment
                ):
                    continue
                if assignment[source] == assignment[target]:
                    within.append(value)
                    per_group.setdefault(assignment[source], []).append(value)
                else:
                    across.append(value)
            mean_within = float(np.mean(within)) if within else float("nan")
            mean_across = float(np.mean(across)) if across else float("nan")
            out[field] = {
                "assignment": assignment,
                "mean_within_group": mean_within,
                "mean_across_group": mean_across,
                "difference_within_minus_across": mean_within - mean_across,
                "n_within": len(within),
                "n_across": len(across),
                "mean_within_each_group": {
                    key: float(np.mean(values))
                    for key, values in sorted(per_group.items())
                },
            }
        return out

    def properties(
        self, cohort, sub_plane: np.ndarray | None = None
    ) -> list:
        """The readouts evaluated by property stitching."""
        from ...config import CATCH_ALL

        kept = np.ones(cohort.n_frames, dtype=bool)
        named = (
            cohort.operator.astype(int)
            != cohort.operator_names.index(CATCH_ALL)
            if cohort.operator_names and CATCH_ALL in cohort.operator_names
            else kept
        )
        found = [
            Property("plane", cohort.plane.astype(int), kept),
            Property("scanner", cohort.machine.astype(int), kept),
            Property("operator", cohort.operator.astype(int), kept & named),
        ]
        if sub_plane is not None:
            code = np.asarray(sub_plane).astype(int)
            found.insert(
                1,
                Property(
                    "sub-plane",
                    np.where(code < 0, 0, code),
                    kept & (code >= 0),
                ),
            )
        return found

    def grouped_split(
        self, groups: np.ndarray, test_fraction: float = TEST_FRACTION
    ) -> tuple:
        """Patient-disjoint split ensuring independent test patients."""
        rng = np.random.default_rng(self.probes.seed)
        patients = np.unique(groups)
        held = rng.choice(
            patients,
            max(1, int(len(patients) * test_fraction)),
            replace=False,
        )
        test = np.isin(groups, held)
        return ~test, test

    def score_pair(
        self,
        giver_name: str,
        giver: np.ndarray,
        receiver_name: str,
        receiver: np.ndarray,
        properties: Iterable[Property],
        groups: np.ndarray,
        metric: str = "balanced",
    ) -> list:
        """Fit one map, then evaluate with each property probe."""
        score = self.metric(metric)
        train, test = self.grouped_split(groups)

        mapped_test = RidgeMap.at(
            giver[train], receiver[train]
        ).apply(giver[test])
        shuffled = np.random.default_rng(self.probes.seed).permutation(
            np.flatnonzero(train)
        )
        permuted_test = RidgeMap.at(
            giver[train], receiver[shuffled]
        ).apply(giver[test])

        scores = []
        for prop in properties:
            fit_rows = train & prop.valid
            eval_rows = test & prop.valid
            if len(np.unique(prop.labels[fit_rows])) < 2 or eval_rows.sum() < 25:
                continue
            own_probe = self.grouped_probe(
                receiver[fit_rows], prop.labels[fit_rows]
            )
            truth = prop.labels[eval_rows]
            within = prop.valid[test]
            scores.append(
                PairScore(
                    giver=giver_name,
                    receiver=receiver_name,
                    prop=prop.name,
                    n_eval=int(eval_rows.sum()),
                    own=score(truth, own_probe.predict(receiver[eval_rows])),
                    stitched=score(
                        truth, own_probe.predict(mapped_test[within])
                    ),
                    permuted_floor=score(
                        truth, own_probe.predict(permuted_test[within])
                    ),
                    chance=(
                        prop.balanced_chance
                        if metric == "balanced"
                        else prop.majority
                    ),
                )
            )
        return scores

    def score_all(
        self,
        spaces: dict,
        properties: Iterable[Property],
        groups: np.ndarray,
        givers: Iterable[str] | None = None,
        metric: str = "balanced",
        report=None,
    ) -> list:
        """Evaluate all ordered pairs across properties."""
        prop_list = list(properties)
        scores = []
        giver_list = list(spaces) if givers is None else list(givers)
        for giver in giver_list:
            for receiver in spaces:
                if giver == receiver:
                    continue
                scores.extend(
                    self.score_pair(
                        giver,
                        spaces[giver],
                        receiver,
                        spaces[receiver],
                        prop_list,
                        groups,
                        metric,
                    )
                )
            if report is not None:
                report(f"  {giver:<14} done ({len(scores)} scores so far)")
        return scores

    def over_models(self, values: dict) -> Interval:
        """Delete-one-model jackknife interval estimator."""
        models = sorted({name for pair in values for name in pair})
        overall = float(np.mean(list(values.values())))
        replicates = [
            float(
                np.mean([v for pair, v in values.items() if model not in pair])
            )
            for model in models
            if any(model not in pair for pair in values)
        ]
        return Resampler(
            groups=len(models), seed=self.probes.seed
        ).jackknife(overall, replicates)

    def _mean_over_pairs(
        self, rows: Iterable[PairScore], field: str
    ) -> dict:
        """Compute pair mean and jackknife confidence intervals."""
        series = {
            (row.giver, row.receiver): float(getattr(row, field))
            for row in rows
            if np.isfinite(getattr(row, field))
        }
        if not series:
            return {
                "mean": float("nan"),
                "low": float("nan"),
                "high": float("nan"),
                "n": 0,
                "estimator": "jackknife",
            }
        interval = self.over_models(series)
        low, high = (
            interval.ci95
            if interval.ci95 is not None
            else (float("nan"), float("nan"))
        )
        return {
            "mean": interval.point,
            "low": float(low),
            "high": float(high),
            "n": len(series),
            "estimator": "jackknife",
            "interval": interval.as_dict(),
        }

    def summarise(self, scores: Iterable[PairScore]) -> dict:
        """Per-property summary of plain and corrected retentions."""
        score_list = list(scores)
        out = {}
        for name in dict.fromkeys(s.prop for s in score_list):
            rows = [s for s in score_list if s.prop == name]
            out[name] = {
                "n_pairs": len(rows),
                "n_eval": rows[0].n_eval,
                "chance": rows[0].chance,
                "mean_own": float(np.mean([r.own for r in rows])),
                "mean_stitched": float(np.mean([r.stitched for r in rows])),
                "mean_permuted_floor": float(
                    np.mean([r.permuted_floor for r in rows])
                ),
                "retention": self._mean_over_pairs(rows, "retention"),
                "corrected_retention": self._mean_over_pairs(
                    rows, "corrected_retention"
                ),
                "pairs_above_permuted_floor": int(
                    sum(r.stitched > r.permuted_floor for r in rows)
                ),
            }
        return out


@analyses.register()
class StitchingAnalysis(Analysis):
    """All-pairs stitching retention matrix for plane classification."""

    name = "stitch_matrix"
    design = "All-pairs stitching retention matrix for plane classification."
    requires = Requirements(
        columns=("plane", "patient"),
        min_encoders=2,
        description=(
            "pairwise retention matrix needs plane labels and patient grouping"
        ),
    )

    def __init__(
        self,
        config: Config | None = None,
        width: int = 150,
        include_catch_all: bool = False,
    ) -> None:
        super().__init__(config)
        self.width = width
        self.include_catch_all = include_catch_all

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--cohort",
            default="FETAL_PLANES",
            help="Cohort to analyse (default: FETAL_PLANES)",
        )
        parser.add_argument(
            "--cache",
            type=Path,
            help="Cache directory (default: cohort's text-filled cache)",
        )
        parser.add_argument(
            "--labels",
            type=Path,
            help="Labels file path (default: cohort's default)",
        )
        parser.add_argument(
            "--encoders",
            nargs="*",
            help="Encoder names (default: paper audit set)",
        )
        parser.add_argument(
            "--width",
            type=int,
            default=150,
            help="PCA width (default: 150)",
        )
        parser.add_argument(
            "--include-catch-all",
            action="store_true",
            help="Keep the catch-all machine frames",
        )
        parser.add_argument(
            "--out",
            type=Path,
            required=True,
            help="Output JSON path",
        )

    def run(self, labels, features: dict, encoders: list) -> dict:
        plane = np.asarray(labels.plane).astype(int)
        patient = np.asarray(labels.patient).astype(str)

        stitching_obj = Stitching(self.config, width=self.width)
        spaces = stitching_obj.load_spaces_for_features(
            features, encoders, self.width
        )
        matrix = stitching_obj.matrix(spaces, plane, patient)

        report = matrix.as_json()
        report["groupings"] = stitching_obj.groupings(matrix)

        summary = report["summary"]
        return {
            "n_frames": labels.n_frames,
            "width": self.width,
            "include_catch_all": self.include_catch_all,
            "encoders": encoders,
            "summary": summary,
            "per_pair": report.get("stitched", {}),
            "groupings": report["groupings"],
        }


@analyses.register()
class StitchingPropertyAnalysis(Analysis):
    """Read plane-stitching maps with scanner, operator, sub-plane probes."""

    name = "property_stitch"
    design = (
        "Read plane-stitching maps with scanner, operator, sub-plane probes."
    )
    requires = Requirements(
        columns=("plane", "patient", "machine", "operator"),
        min_encoders=2,
        description=(
            "property stitching needs plane/patient/machine/operator columns"
        ),
    )

    def __init__(
        self,
        config: Config | None = None,
        width: str = "150",
        metric: str = "balanced",
        givers: list[str] | None = None,
    ) -> None:
        super().__init__(config)
        self.width = width
        self.metric = metric
        self.givers = givers

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--cohort",
            default="FETAL_PLANES",
            help="Cohort to analyse (default: FETAL_PLANES)",
        )
        parser.add_argument(
            "--cache",
            type=Path,
            default=None,
            help="Cache directory (default: cohort's text-filled cache)",
        )
        parser.add_argument(
            "--labels",
            type=Path,
            help="Labels file path (default: cohort's default)",
        )
        parser.add_argument(
            "--encoders",
            nargs="*",
            help="Encoder names (default: paper audit set)",
        )
        parser.add_argument(
            "--width",
            default="150",
            help="Whitened PCA width or 'full' (default: 150)",
        )
        parser.add_argument(
            "--metric",
            default="balanced",
            choices=["balanced", "top1"],
            help="Scoring metric",
        )
        parser.add_argument(
            "--givers",
            nargs="*",
            default=None,
            help="Restrict giver encoders to split pairs across jobs",
        )
        parser.add_argument(
            "--out",
            type=Path,
            required=True,
            help="Output JSON path",
        )

    def run(self, labels, features: dict, encoders: list) -> dict:
        width_val = (
            0 if str(self.width).lower() == "full" else int(self.width)
        )
        stitching_obj = Stitching(
            self.config, width=width_val if width_val > 0 else WIDTH
        )
        spaces = (
            {
                name: stitching_obj.standardised(features[name])
                for name in encoders
            }
            if width_val <= 0
            else stitching_obj.load_spaces_for_features(
                features, encoders, width_val
            )
        )
        properties = stitching_obj.properties(labels)
        groups = labels.patient

        probe = ProbeSuite(self.config)
        scores = stitching_obj.score_all(
            spaces,
            properties,
            groups,
            givers=self.givers or encoders,
            metric=self.metric,
        )

        width = int(next(iter(spaces.values())).shape[1])
        report = {
            "design": __doc__,
            "probe": probe.label,
            "pca_dim": width,
            "width_setting": self.width,
            "metric": self.metric,
            "n_frames_restricted": labels.n_frames,
            "encoders": list(spaces),
            "properties": {
                p.name: {
                    "levels": p.levels,
                    "n_rows": int(p.valid.sum()),
                    "balanced_chance": p.balanced_chance,
                    "majority": p.majority,
                }
                for p in properties
            },
            "rows": [score.as_dict() for score in scores],
            "summary": stitching_obj.summarise(scores),
        }
        return report


__all__ = [
    "ALPHAS",
    "CHUNK",
    "Fold",
    "GROUPED_BY",
    "MAP_ALPHA",
    "NEIGHBOURS",
    "PairScore",
    "PROBE_MAX_ITER",
    "Property",
    "RidgeMap",
    "StitchMatrix",
    "Stitching",
    "StitchingAnalysis",
    "StitchingPropertyAnalysis",
    "TEST_FRACTION",
    "WIDTH",
    "prepare",
]
