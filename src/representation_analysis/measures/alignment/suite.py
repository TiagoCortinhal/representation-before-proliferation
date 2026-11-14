# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Representational alignment and similarity suite."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Callable

import numpy as np

from ...config import Config, check_pinned
from ..resampling import Interval, Resampler
from .distances import (
    CANONICAL_DISTANCES,
    CEILING_SPLITS,
    DISTANCE_KINDS,
    PIXEL_BASELINE,
    UNTRAINED_PREFIX,
    Categories,
    CategoryDistances,
)
from .kernels import KernelAlignmentMixin


class Similarity(KernelAlignmentMixin):
    """Kernel alignment with nulls, category distances with ceiling, and partial RSA."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.probes = self.config.probes
        self.resampler = Resampler(
            groups=self.probes.jackknife_groups,
            seed=self.probes.seed,
            half_samples=self.probes.half_samples,
        )

    def category_cells(
        self,
        machine: np.ndarray,
        plane: np.ndarray,
        machine_names: list,
        plane_names: list,
        min_cell: int | None = None,
        catch_all_plane: str = "Other",
    ) -> Categories:
        """Scanner-plane categories with >= min_cell images, and rows in them."""
        min_cell = self.probes.min_cell if min_cell is None else int(min_cell)
        code = (
            np.asarray(machine).astype(np.int64) * 10
            + np.asarray(plane).astype(np.int64)
        )
        present, counts = np.unique(code, return_counts=True)
        kept = present[counts >= min_cell]
        label = lambda v: f"{machine_names[v // 10]}|{plane_names[v % 10]}"
        return Categories(
            names=tuple(label(value) for value in kept),
            scanner=np.asarray([value // 10 for value in kept]),
            plane=np.asarray([value % 10 for value in kept]),
            code=code,
            keep=np.isin(code, kept),
            counts=tuple(
                int(count)
                for value, count in zip(present, counts)
                if count >= min_cell
            ),
            dropped=tuple(
                (label(value), int(count))
                for value, count in zip(present, counts)
                if count < min_cell
            ),
            catch_all_plane=(
                plane_names.index(catch_all_plane)
                if catch_all_plane in plane_names
                else None
            ),
        )

    @staticmethod
    def centroid_distances(
        features: np.ndarray, code: np.ndarray, order: np.ndarray
    ) -> np.ndarray:
        """Euclidean distance upper triangle between category centroids."""
        points = np.stack(
            [features[code == value].mean(axis=0) for value in order]
        )
        difference = points[:, None, :] - points[None, :, :]
        distances = np.linalg.norm(difference, axis=2)
        rows, columns = np.triu_indices(len(points), k=1)
        return distances[rows, columns]

    @staticmethod
    def category_centroids(
        features: np.ndarray,
        cells: np.ndarray,
        categories: list,
        rows: np.ndarray | None = None,
    ) -> np.ndarray:
        """Category means in the order ``categories`` gives, over ``rows`` only."""
        cells = np.asarray(cells)
        rows = np.arange(len(cells)) if rows is None else np.asarray(rows)
        return np.stack(
            [features[rows[cells[rows] == name]].mean(0) for name in categories]
        )

    @staticmethod
    def rdm_upper(centroids: np.ndarray) -> np.ndarray:
        """One-minus-cosine upper triangle between mean-centred centroids."""
        centred = np.asarray(centroids, dtype=np.float64)
        centred = centred - centred.mean(0, keepdims=True)
        norms = np.clip(
            np.linalg.norm(centred, axis=1, keepdims=True), 1e-9, None
        )
        unit = centred / norms
        return (1.0 - unit @ unit.T)[np.triu_indices(len(centroids), k=1)]

    @staticmethod
    def patient_halves(
        code: np.ndarray,
        patient: np.ndarray,
        order: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple:
        """Two disjoint halves of patients per category, split independently."""
        left = np.zeros(len(code), dtype=bool)
        right = np.zeros(len(code), dtype=bool)
        for value in order:
            inside = code == value
            people = rng.permutation(np.unique(patient[inside]))
            chosen = inside & np.isin(
                patient, people[: max(1, len(people) // 2)]
            )
            left |= chosen
            right |= inside & ~chosen
        return left, right

    @staticmethod
    def spearman_brown(reliability: float) -> float:
        """A half-data reliability extrapolated to the full sample, ``2r / (1 + r)``."""
        reliability = float(reliability)
        if not np.isfinite(reliability) or reliability <= -1.0:
            return float("nan")
        return 2.0 * reliability / (1.0 + reliability)

    def split_half_ceiling(
        self,
        features: np.ndarray,
        code: np.ndarray,
        patient: np.ndarray,
        order: np.ndarray,
        groups: dict,
        splits: int = CEILING_SPLITS,
        seed: int | None = None,
    ) -> dict:
        """Measure model reproducibility from a disjoint half of its patients."""
        seed = self.probes.seed if seed is None else int(seed)
        rng = np.random.default_rng(seed)
        collected: dict = {name: [] for name in groups}
        for _ in range(splits):
            left, right = self.patient_halves(code, patient, order, rng)
            if not left.any() or not right.any():
                continue
            first = self.centroid_distances(features[left], code[left], order)
            second = self.centroid_distances(features[right], code[right], order)
            for name, index in groups.items():
                collected[name].append(
                    self.spearman(first[index], second[index])
                )
        half = {
            name: float(np.nanmean(values)) if values else float("nan")
            for name, values in collected.items()
        }
        return {
            "splits": int(splits),
            "seed": int(seed),
            "half_data": half,
            "spearman_brown": {
                name: self.spearman_brown(value) for name, value in half.items()
            },
        }

    def load_category_distances(
        self,
        path: Path | str | None = None,
        cohort: str = "fetal_planes",
        kind: str = "cv",
    ) -> CategoryDistances:
        """Read one cohort's distance vectors out of the pinned canonical file."""
        if kind not in DISTANCE_KINDS:
            raise ValueError(
                f"distance must be one of {list(DISTANCE_KINDS)}, not {kind!r}"
            )
        if path is not None:
            resolved_path = Path(path)
        else:
            candidates = [
                self.config.paths.data
                / "metadata"
                / "derived"
                / CANONICAL_DISTANCES,
                self.config.paths.data
                / "metadata"
                / "canonical"
                / CANONICAL_DISTANCES,
                self.config.paths.data / "canonical" / CANONICAL_DISTANCES,
                self.config.paths.data / "derived" / CANONICAL_DISTANCES,
            ]
            resolved_path = next(
                (c for c in candidates if c.exists()), candidates[0]
            )
        path = resolved_path
        digest = check_pinned(path)
        payload = json.loads(Path(path).read_text())
        if cohort not in payload["cohorts"]:
            raise KeyError(
                "%s holds %s, not %r"
                % (path, sorted(payload["cohorts"]), cohort)
            )
        block = payload["cohorts"][cohort]
        vector = lambda table: {
            name: np.asarray(values, dtype=np.float64)
            for name, values in table.items()
        }
        return CategoryDistances(
            cohort=cohort,
            path=str(path),
            md5=digest,
            kind=kind,
            n_splits=int(payload["n_splits"]),
            seed=int(payload["seed"]),
            n_frames=int(block["n_frames"]),
            categories=tuple(block["categories"]),
            pretrained=tuple(sorted(block["pretrained"])),
            baselines=tuple(sorted(block["baselines"])),
            rdm=vector(block["distances"][kind]),
            replicates=tuple(
                vector(group[kind]) for group in block["jackknife"]["groups"]
            ),
            reliability={
                name: float(cell["half_data_reliability"])
                for name, cell in block.get("ceiling", {}).items()
            },
            raw=block,
        )

    def rdm_agreement(
        self, rdm: dict, pairs: list, correlation: str = "pearson"
    ) -> dict:
        """One correlation per pair of spaces, on shared entries."""
        if correlation not in ("pearson", "spearman"):
            raise ValueError(
                f"correlation must be 'pearson' or 'spearman', not {correlation!r}"
            )
        call = self.pearson if correlation == "pearson" else self.spearman
        return {pair: call(rdm[pair[0]], rdm[pair[1]]) for pair in pairs}

    @staticmethod
    def architecture(name: str) -> str:
        """The architecture an untrained network's name encodes."""
        parts = str(name).split("_")
        is_rand = len(parts) >= 3 and parts[0] == UNTRAINED_PREFIX.rstrip("_")
        return parts[1] if is_rand else "other"

    def pair_groups(self, distances: CategoryDistances) -> dict:
        """The named pair sets every floor and every group mean is taken over."""
        pretrained = list(distances.pretrained)
        pixels = [
            name
            for name in distances.baselines
            if name.startswith(PIXEL_BASELINE)
        ]
        untrained = [
            name
            for name in distances.baselines
            if name.startswith(UNTRAINED_PREFIX)
        ]
        combinations = list(itertools.combinations(untrained, 2))
        return {
            "pretrained_pairs": list(itertools.combinations(pretrained, 2)),
            "pretrained_vs_downsampled": [
                (a, b) for a in pretrained for b in pixels
            ],
            "pretrained_vs_random_networks": [
                (a, b) for a in pretrained for b in untrained
            ],
            "among_random_networks_all_pairs": combinations,
            "among_random_networks_same_architecture": [
                (a, b)
                for a, b in combinations
                if self.architecture(a) == self.architecture(b)
            ],
            "among_random_networks_cross_architecture": [
                (a, b)
                for a, b in combinations
                if self.architecture(a) != self.architecture(b)
            ],
            "downsampled_vs_random_networks": [
                (a, b) for a in pixels for b in untrained
            ],
        }

    def group_mean(
        self, rdm: dict, pairs: list, correlation: str = "pearson"
    ) -> float:
        """The mean agreement over one pair set, dropping non-finite pairs."""
        values = [
            value
            for value in self.rdm_agreement(rdm, pairs, correlation).values()
            if np.isfinite(value)
        ]
        return float(np.mean(values)) if values else float("nan")

    def group_means(
        self, rdm: dict, groups: dict, correlation: str = "pearson"
    ) -> dict:
        return {
            name: self.group_mean(rdm, pairs, correlation)
            for name, pairs in groups.items()
        }

    def cross_validated_rsa(self, distances: CategoryDistances) -> dict:
        """Full-cohort agreement between pinned distance vectors, with floors."""
        groups = self.pair_groups(distances)
        pearson = self.rdm_agreement(
            distances.rdm, groups["pretrained_pairs"], "pearson"
        )
        values = np.array(list(pearson.values()), dtype=np.float64)
        return {
            "n_pairs": len(pearson),
            "mean_pearson": float(np.mean(values)),
            "mean_spearman": self.group_means(
                distances.rdm, groups, "spearman"
            )["pretrained_pairs"],
            "min": float(values.min()),
            "max": float(values.max()),
            "per_pair": {
                "|".join(pair): value for pair, value in pearson.items()
            },
            "floors": self.group_means(distances.rdm, groups),
            "n_pairs_per_group": {
                name: len(pairs) for name, pairs in groups.items()
            },
        }

    def corrected_ceiling(
        self, distances: CategoryDistances, names: list | None = None
    ) -> dict:
        """Pinned per-model split-half reliabilities, measured and Spearman-Brown."""
        names = list(distances.pretrained) if names is None else list(names)
        measured = {
            name: distances.reliability[name]
            for name in names
            if name in distances.reliability
        }
        corrected = {
            name: self.spearman_brown(value)
            for name, value in measured.items()
        }
        return {
            "n_models": len(measured),
            "half_data": (
                float(np.mean(list(measured.values())))
                if measured
                else float("nan")
            ),
            "spearman_brown": (
                float(np.mean(list(corrected.values())))
                if corrected
                else float("nan")
            ),
            "per_model_half_data": measured,
            "per_model_spearman_brown": corrected,
        }

    def disjoint_patient_rsa(self, distances: CategoryDistances) -> dict:
        """Disjoint-patient agreement block, recomputed from pooled per-pair table."""
        block = distances.raw["d4"]["disjoint_patient_agreement"]
        per_pair = block["per_pair_disjoint"]
        per_model = block["per_model_ceiling"]

        def pooled(keys: list) -> float:
            values = [
                per_pair[key]
                for key in keys
                if key in per_pair and np.isfinite(per_pair[key])
            ]
            return float(np.mean(values)) if values else float("nan")

        def named(pair: tuple) -> str:
            forward = "|".join(pair)
            return (
                forward if forward in per_pair else "|".join(reversed(pair))
            )

        pretrained_pairs = [
            named(pair)
            for pair in itertools.combinations(distances.pretrained, 2)
        ]
        cross = pooled(sorted(per_pair))
        ceiling = float(np.mean(list(per_model.values())))
        return {
            "n_outer_halvings": int(block["n_outer_halvings"]),
            "n_inner_splits": int(block["n_inner_splits"]),
            "n_pairs_all_spaces": len(per_pair),
            "cross_model_all_spaces": cross,
            "cross_model_pretrained_pairs": pooled(pretrained_pairs),
            "n_pairs_pretrained": len(pretrained_pairs),
            "cross_model_same_half": float(block["cross_model_same_half"]),
            "within_model_ceiling_all_spaces": ceiling,
            "within_model_ceiling_pretrained": float(
                np.mean(
                    [
                        per_model[name]
                        for name in distances.pretrained
                        if name in per_model
                    ]
                )
            ),
            "ratio_cross_over_within": (
                cross / ceiling if ceiling else float("nan")
            ),
        }

    def over_patient_groups(
        self, distances: CategoryDistances, statistic: Callable[[dict], float]
    ) -> Interval:
        """A delete-a-group jackknife interval on distance vector statistics."""
        full = float(statistic(distances.rdm))
        replicates = [
            float(statistic(replicate)) for replicate in distances.replicates
        ]
        return self.resampler.jackknife(full, replicates)

    @staticmethod
    def residualise(vector: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """What is left of one distance vector once the other is regressed out."""
        reference = np.asarray(reference, dtype=np.float64)
        vector = np.asarray(vector, dtype=np.float64)
        design = np.column_stack([np.ones(len(reference)), reference])
        coefficients, *_ = np.linalg.lstsq(design, vector, rcond=None)
        return vector - design @ coefficients

    def partial_rsa(
        self, distances: CategoryDistances, pixel: str = PIXEL_BASELINE
    ) -> dict:
        """Agreement before and after pixel distances are regressed out, by group."""
        if pixel not in distances.rdm:
            raise KeyError(
                "%r is not in %s; the partial arm needs the pixel distances"
                % (pixel, distances.path)
            )
        groups = self.pair_groups(distances)
        wanted = (
            "pretrained_pairs",
            "among_random_networks_cross_architecture",
            "among_random_networks_same_architecture",
        )
        members = {
            "pretrained_pairs": list(distances.pretrained),
            "among_random_networks_cross_architecture": [
                name
                for name in distances.baselines
                if name.startswith(UNTRAINED_PREFIX)
            ],
            "among_random_networks_same_architecture": [
                name
                for name in distances.baselines
                if name.startswith(UNTRAINED_PREFIX)
            ],
        }

        def arm(rdm: dict, with_ceiling: bool) -> dict:
            out = {}
            for key in wanted:
                values = [
                    value
                    for value in self.rdm_agreement(rdm, groups[key]).values()
                    if np.isfinite(value)
                ]
                agreement = float(np.mean(values)) if values else float("nan")
                ceiling = float("nan")
                if with_ceiling:
                    ceiling = self.corrected_ceiling(distances, members[key])[
                        "half_data"
                    ]
                out[key] = {
                    "agreement": agreement,
                    "own_ceiling": ceiling,
                    "share_of_own_ceiling": (
                        agreement / ceiling
                        if np.isfinite(ceiling) and ceiling
                        else float("nan")
                    ),
                    "n_pairs": len(groups[key]),
                    "n_models_in_ceiling": len(members[key]),
                }
            for other in wanted[1:]:
                out[f"pretrained_minus_{other}"] = (
                    out["pretrained_pairs"]["agreement"]
                    - out[other]["agreement"]
                )
                out[f"pretrained_minus_{other}_share"] = (
                    out["pretrained_pairs"]["share_of_own_ceiling"]
                    - out[other]["share_of_own_ceiling"]
                )
            return out

        def residual_of(rdm: dict) -> dict:
            reference = rdm[pixel]
            return {
                name: self.residualise(vector, reference)
                for name, vector in rdm.items()
            }

        intervals = {}
        for key in wanted:
            for scale, which in (("raw", False), ("partial", True)):

                def statistic(rdm: dict, key=key, which=which) -> float:
                    table = residual_of(rdm) if which else rdm
                    values = [
                        value
                        for value in self.rdm_agreement(
                            table, groups[key]
                        ).values()
                        if np.isfinite(value)
                    ]
                    return float(np.mean(values)) if values else float("nan")

                intervals["%s|%s|agreement" % (scale, key)] = (
                    self.over_patient_groups(
                        distances, statistic
                    ).as_dict()
                )

        return {
            "pixel_regressor": pixel,
            "raw": arm(distances.rdm, True),
            "partial": arm(residual_of(distances.rdm), False),
            "partial_ceiling_unavailable": (
                "the pinned file stores each model's split-half "
                "reliability, not the two half-sample vectors it was "
                "computed from, so the residualised ceiling cannot be "
                "formed and every partial share is nan"
            ),
            "intervals": intervals,
        }
