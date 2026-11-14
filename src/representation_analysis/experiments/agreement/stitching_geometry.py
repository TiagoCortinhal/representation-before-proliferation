# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Geometry, neighborhood retention, and alignment after model stitching."""

from __future__ import annotations

from collections.abc import Iterable
from math import comb

import numpy as np

from .stitching_structures import (
    ALPHAS,
    CHUNK,
    NEIGHBOURS,
    Fold,
    RidgeMap,
)


class StitchingGeometryMixin:
    """Methods evaluating geometric and neighborhood structure after stitching."""

    @staticmethod
    def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
        """Linear CKA between centred feature matrices on the same rows."""
        a = np.atleast_2d(left) - np.atleast_2d(left).mean(axis=0)
        b = np.atleast_2d(right) - np.atleast_2d(right).mean(axis=0)
        cross = float(np.sum((a.T @ b) ** 2))
        norm_a = float(np.sum((a.T @ a) ** 2))
        norm_b = float(np.sum((b.T @ b) ** 2))
        if norm_a <= 0 or norm_b <= 0:
            return float("nan")
        return cross / np.sqrt(norm_a * norm_b)

    @staticmethod
    def neighbours_outside_group(
        rows: np.ndarray,
        group: np.ndarray,
        k: int = NEIGHBOURS,
    ) -> np.ndarray:
        """Each row's k nearest neighbours belonging to a different group."""
        count = len(rows)
        out = np.full((count, k), -1, dtype=np.int64)
        squared = (rows ** 2).sum(axis=1)
        for start in range(0, count, CHUNK):
            stop = min(start + CHUNK, count)
            block = (
                squared[start:stop, None]
                + squared[None, :]
                - 2.0 * (rows[start:stop] @ rows.T)
            )
            for offset in range(stop - start):
                index = start + offset
                eligible = group != group[index]
                eligible[index] = False
                masked = np.where(eligible, block[offset], np.inf)
                take = np.argpartition(masked, min(k, len(masked) - 1))[:k]
                out[index] = take[np.argsort(masked[take])]
        return out

    @staticmethod
    def mutual_overlap(left: np.ndarray, right: np.ndarray) -> float:
        """Mean share of neighbour sets agreed on by both spaces."""
        k = left.shape[1]
        return float(
            np.mean(
                [
                    len(set(a.tolist()) & set(b.tolist())) / k
                    for a, b in zip(left, right)
                ]
            )
        )

    def permuted_overlap(self, left: np.ndarray, right: np.ndarray) -> float:
        """Floor overlap with destroyed correspondence."""
        rng = np.random.default_rng(self.probes.seed)
        return self.mutual_overlap(left, right[rng.permutation(len(right))])

    @staticmethod
    def within_cell_overlap(
        left: np.ndarray,
        right: np.ndarray,
        order: np.ndarray,
    ) -> float:
        """Mutual k-NN against correspondence shuffled inside scanner cells."""
        return StitchingGeometryMixin.mutual_overlap(left, right[order])

    @staticmethod
    def within_cell_cka(
        left: np.ndarray,
        right: np.ndarray,
        order: np.ndarray,
    ) -> float:
        """Linear CKA against correspondence shuffled inside scanner cells."""
        return StitchingGeometryMixin.linear_cka(left[order], right)

    def permuted_cka(self, left: np.ndarray, right: np.ndarray) -> float:
        """CKA floor with destroyed correspondence."""
        rng = np.random.default_rng(self.probes.seed)
        return self.linear_cka(left[rng.permutation(len(left))], right)

    def split_half_ceiling(
        self,
        rows: np.ndarray,
        group: np.ndarray,
        k: int = NEIGHBOURS,
    ) -> dict:
        """How far an encoder's own neighbourhoods survive split dimensions."""
        rng = np.random.default_rng(self.probes.seed)
        order = rng.permutation(rows.shape[1])
        half = order[:rows.shape[1] // 2]
        other = order[rows.shape[1] // 2:]
        found_half = self.neighbours_outside_group(rows[:, half], group, k)
        found_other = self.neighbours_outside_group(rows[:, other], group, k)
        found_full = self.neighbours_outside_group(rows, group, k)
        return {
            "half_vs_half": self.mutual_overlap(found_half, found_other),
            "half_vs_full": 0.5 * (
                self.mutual_overlap(found_full, found_half)
                + self.mutual_overlap(found_full, found_other)
            ),
        }

    @staticmethod
    def shared_neighbour_factors(
        left: np.ndarray,
        right: np.ndarray,
        factors: dict,
    ) -> dict:
        """Share of agreed neighbours sharing query's acquisition factor."""
        out = {name: [] for name in factors}
        for index, (a, b) in enumerate(zip(left, right)):
            shared = sorted(set(a.tolist()) & set(b.tolist()))
            if not shared:
                continue
            for name, values in factors.items():
                out[name].append(
                    float((values[shared] == values[index]).mean())
                )
        return {
            name: (float(np.mean(values)) if values else float("nan"))
            for name, values in out.items()
        }

    @staticmethod
    def chance_factor_rates(factors: dict, group: np.ndarray) -> dict:
        """Average factor sharing rate for random other-group rows."""
        out = {}
        for name, values in factors.items():
            shares = []
            for index in range(len(values)):
                eligible = group != group[index]
                if eligible.any():
                    shares.append(
                        float((values[eligible] == values[index]).mean())
                    )
            out[name] = float(np.mean(shares))
        return out

    @staticmethod
    def purity(found: np.ndarray, values: np.ndarray, chance: float) -> dict:
        """Share of neighbours sharing query's value, raw and corrected."""
        raw = float(
            np.mean(
                [
                    (values[row] == values[index]).mean()
                    for index, row in enumerate(found)
                ]
            )
        )
        corrected = (
            (raw - chance) / (1.0 - chance) if chance < 1.0 else float("nan")
        )
        return {"raw": raw, "corrected": float(corrected)}

    def pair_geometry(
        self,
        spaces: dict,
        source: str,
        target: str,
        fold: Fold,
        group: np.ndarray,
        factors: dict,
        chance: dict,
        own: dict,
        k: int = NEIGHBOURS,
    ) -> dict:
        """One ordered pair's geometry measures on held-out rows."""
        train, test = fold.train, fold.test
        mapping = RidgeMap.fit(spaces[source][train], spaces[target][train])
        mapped = mapping.apply(spaces[source][test])
        own_target = spaces[target][test]
        raw_source = spaces[source][test]

        found_mapped = self.neighbours_outside_group(mapped, group, k)
        return {
            "mutual_knn_mapped": self.mutual_overlap(
                found_mapped, own[target]
            ),
            "mutual_knn_raw": self.mutual_overlap(own[source], own[target]),
            "mutual_knn_null": self.permuted_overlap(
                found_mapped, own[target]
            ),
            "mutual_knn_raw_null": self.permuted_overlap(
                own[source], own[target]
            ),
            "cka_mapped": self.linear_cka(mapped, own_target),
            "cka_raw": self.linear_cka(raw_source, own_target),
            "cka_null": self.permuted_cka(mapped, own_target),
            "cka_raw_null": self.permuted_cka(raw_source, own_target),
            "reconstruction_r2": mapping.reconstruction(
                raw_source, own_target
            ),
            "purity_mapped": {
                name: self.purity(found_mapped, values, chance[name])
                for name, values in factors.items()
            },
            "shared_factors": self.shared_neighbour_factors(
                found_mapped, own[target], factors
            ),
            "alpha": mapping.alpha,
            "n_rows": int(len(test)),
        }

    @staticmethod
    def pool(values: Iterable[float], weights: Iterable[int]) -> float:
        """Row-weighted mean over folds."""
        v_arr = np.asarray(list(values))
        w_arr = np.asarray(list(weights))
        total = float(np.sum(w_arr))
        return float(np.sum(v_arr * w_arr) / total) if total else float("nan")

    @classmethod
    def pool_nested(cls, blocks: list, weights: Iterable[int]) -> dict:
        """Pool per-fold dicts of floats, weighting each fold by its rows."""
        w_list = list(weights)
        out = {}
        for key in blocks[0]:
            if isinstance(blocks[0][key], dict):
                out[key] = cls.pool_nested(
                    [b[key] for b in blocks], w_list
                )
            else:
                out[key] = cls.pool([b[key] for b in blocks], w_list)
        return out

    @staticmethod
    def sign_test(greater: int, total: int) -> float:
        """Exact two-sided sign test excluding ties."""
        if total == 0:
            return float("nan")
        tail = sum(
            comb(total, i)
            for i in range(min(greater, total - greater) + 1)
        )
        return float(min(1.0, 2.0 * tail / (2 ** total)))

    def geometry(
        self,
        spaces: dict,
        plane: np.ndarray,
        patient: np.ndarray,
        factors: dict,
        k: int = NEIGHBOURS,
        folds: int | None = None,
        report=None,
    ) -> dict:
        """The stitch geometry row: evaluate CKA, k-NN, and purity."""
        encoders = list(spaces)
        plane_arr = np.asarray(plane)
        patient_arr = np.asarray(patient)
        splits = self.folds(plane_arr, patient_arr)
        if folds is not None and folds > 0:
            splits = splits[:folds]

        per_fold, target_purity, ceilings, weights, chances = (
            {}, {}, {}, [], []
        )
        for fold in splits:
            group = patient_arr[fold.test]
            held = {
                name: np.asarray(values)[fold.test]
                for name, values in factors.items()
            }
            chance = self.chance_factor_rates(held, group)
            own = {
                name: self.neighbours_outside_group(
                    spaces[name][fold.test], group, k
                )
                for name in encoders
            }
            weights.append(len(fold.test))
            chances.append(chance)
            for name in encoders:
                target_purity.setdefault(name, []).append(
                    {
                        factor: self.purity(
                            own[name], values, chance[factor]
                        )
                        for factor, values in held.items()
                    }
                )
                ceilings.setdefault(name, []).append(
                    self.split_half_ceiling(
                        spaces[name][fold.test], group, k
                    )
                )
            for source in encoders:
                for target in encoders:
                    if source == target:
                        continue
                    per_fold.setdefault((source, target), []).append(
                        self.pair_geometry(
                            spaces, source, target, fold, group, held,
                            chance, own, k
                        )
                    )
            if report is not None:
                report(f"fold {fold.index + 1}/{len(splits)} done")

        pooled_target = {
            name: self.pool_nested(blocks, weights)
            for name, blocks in target_purity.items()
        }
        pooled_ceiling = {
            name: self.pool_nested(blocks, weights)
            for name, blocks in ceilings.items()
        }
        pooled_chance = {
            name: self.pool([c[name] for c in chances], weights)
            for name in factors
        }

        pairs = []
        for (source, target), blocks in per_fold.items():
            entry = self.pool_nested(
                [
                    {k: v for k, v in b.items() if k != "n_rows"}
                    for b in blocks
                ],
                [b["n_rows"] for b in blocks],
            )
            entry.update(
                {
                    "source": source,
                    "target": target,
                    "purity_target": pooled_target[target],
                    "ceiling_target": pooled_ceiling[target],
                    "chance": pooled_chance,
                }
            )
            pairs.append(entry)

        return {
            "encoders": encoders,
            "n_frames": int(len(plane_arr)),
            "width": self.width,
            "k": k,
            "folds": len(splits),
            "chance_factor_rates": pooled_chance,
            "ridge_alphas": list(ALPHAS),
            "n_pairs": len(pairs),
            "per_pair": pairs,
            "summary": self.geometry_summary(pairs),
        }

    def geometry_summary(self, pairs: list) -> dict:
        """Mean, interval, and sign test for each geometry measure."""
        out = {}
        for label, after, before in (
            ("S1a_mutual_knn", "mutual_knn_mapped", "mutual_knn_raw"),
            ("S1b_cka", "cka_mapped", "cka_raw"),
        ):
            deltas = [pair[after] - pair[before] for pair in pairs]
            greater = int(sum(1 for v in deltas if v > 0))
            ties = int(sum(1 for v in deltas if v == 0))
            interval = self.over_models(
                {
                    (pair["source"], pair["target"]): pair[after]
                    for pair in pairs
                }
            )
            null_key = before.rsplit("_", 1)[0] + "_null"
            out[label] = {
                "mean_after_map": float(
                    np.nanmean([pair[after] for pair in pairs])
                ),
                "ci95_over_models": interval.ci95,
                "estimator": "jackknife",
                "mean_raw_reference": float(
                    np.nanmean([pair[before] for pair in pairs])
                ),
                "mean_permutation_null": float(
                    np.nanmean([pair[null_key] for pair in pairs])
                ),
                "mean_permutation_null_before_map": float(
                    np.nanmean([pair[before + "_null"] for pair in pairs])
                ),
                "mean_difference": float(np.nanmean(deltas)),
                "pairs_above_raw": greater,
                "pairs_total": len(pairs),
                "ties": ties,
                "sign_test_p": self.sign_test(greater, len(pairs) - ties),
            }
            if label == "S1a_mutual_knn":
                cost = float(
                    np.nanmean(
                        [pair["ceiling_target"]["half_vs_full"] for pair in pairs]
                    )
                )
                out[label]["split_half_ceiling"] = {
                    "half_vs_half": float(
                        np.nanmean(
                            [
                                pair["ceiling_target"]["half_vs_half"]
                                for pair in pairs
                            ]
                        )
                    ),
                    "half_vs_full": cost,
                    "usable_as_a_denominator": False,
                    "why_not": (
                        "each half has half the width and a half reproduces "
                        f"only {cost:.2f} of its own full space's neighbours, "
                        "so half_vs_half is the agreement of two DEGRADED "
                        "representations while the cross-model value it "
                        "would normalise uses full width on both sides"
                    ),
                }

        r2 = [pair["reconstruction_r2"] for pair in pairs]
        out["S1c_reconstruction_r2"] = {
            "mean": float(np.nanmean(r2)),
            "min": float(np.nanmin(r2)),
            "max": float(np.nanmax(r2)),
            "estimator": "jackknife",
            "ci95_over_models": self.over_models(
                {
                    (pair["source"], pair["target"]): pair["reconstruction_r2"]
                    for pair in pairs
                }
            ).ci95,
        }

        out["S1d_purity"] = {}
        for factor in pairs[0]["purity_mapped"]:
            mapped = [
                pair["purity_mapped"][factor]["corrected"] for pair in pairs
            ]
            target = [
                pair["purity_target"][factor]["corrected"] for pair in pairs
            ]
            deltas = [a - b for a, b in zip(mapped, target)]
            greater = int(sum(1 for v in deltas if v > 0))
            out["S1d_purity"][factor] = {
                "mean_mapped_corrected": float(np.nanmean(mapped)),
                "mean_target_own_corrected": float(np.nanmean(target)),
                "mean_difference": float(np.nanmean(deltas)),
                "pairs_above_target": greater,
                "pairs_total": len(pairs),
                "sign_test_p": self.sign_test(greater, len(pairs)),
            }

        out["S1a_shared_neighbour_factors"] = {}
        for factor in pairs[0]["shared_factors"]:
            shares = [pair["shared_factors"][factor] for pair in pairs]
            chances = [pair["chance"][factor] for pair in pairs]
            out["S1a_shared_neighbour_factors"][factor] = {
                "mean_share_of_shared_neighbours": float(np.nanmean(shares)),
                "mean_chance": float(np.nanmean(chances)),
                "excess_over_chance": float(
                    np.nanmean(shares) - np.nanmean(chances)
                ),
            }
        return out
