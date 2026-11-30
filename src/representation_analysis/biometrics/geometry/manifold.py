#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Model manifold geometry, multidimensional scaling, and topology."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.linalg import svd as _scipy_svd
from scipy.spatial.distance import pdist, squareform
from sklearn.isotonic import IsotonicRegression
from sklearn.manifold import MDS

from representation_analysis.config import pair_sets


class ManifoldStressDiagnostics:
    """Computes goodness-of-fit stress measures and preservation metrics."""

    @staticmethod
    def compute_shepard_stresses(
        true_distances: np.ndarray,
        embedded_distances: np.ndarray,
    ) -> dict[str, float]:
        """Compute Ratio, Interval (affine), and Kruskal Monotonic Stress-1."""
        denom_ratio = float(np.sum(true_distances ** 2))
        denom_embedded = float(np.sum(embedded_distances ** 2))

        ratio_diff = np.sum((true_distances - embedded_distances) ** 2)
        ratio_stress = (
            float(np.sqrt(ratio_diff / denom_ratio))
            if denom_ratio > 0 else 0.0
        )

        design_matrix = np.vstack(
            [np.ones_like(true_distances), true_distances]
        ).T
        affine_coefficients, _, _, _ = np.linalg.lstsq(
            design_matrix, embedded_distances, rcond=None
        )
        affine_disparities = design_matrix @ affine_coefficients
        interval_diff = np.sum((embedded_distances - affine_disparities) ** 2)
        interval_stress = (
            float(np.sqrt(interval_diff / denom_embedded))
            if denom_embedded > 0 else 0.0
        )

        isotonic_disparities = IsotonicRegression(
            increasing=True
        ).fit_transform(true_distances, embedded_distances)
        monotonic_diff = np.sum(
            (embedded_distances - isotonic_disparities) ** 2
        )
        monotonic_stress = (
            float(np.sqrt(monotonic_diff / denom_embedded))
            if denom_embedded > 0 else 0.0
        )

        return {
            "ratio_stress1": ratio_stress,
            "interval_stress1": interval_stress,
            "monotonic_stress1": monotonic_stress,
            "interval_intercept": float(affine_coefficients[0]),
            "interval_slope": float(affine_coefficients[1]),
        }

    @staticmethod
    def _compute_distance_ranks(distances: np.ndarray) -> np.ndarray:
        """Compute integer rank order matrix for distance rows."""
        num_items = distances.shape[0]
        ranks = np.zeros((num_items, num_items), dtype=int)
        for i in range(num_items):
            order = np.argsort(distances[i])
            order = order[order != i]
            for rank_pos, neighbor_idx in enumerate(order):
                ranks[i, neighbor_idx] = rank_pos + 1
        return ranks

    @staticmethod
    def _evaluate_neighbor_penalties(
        ranks_high: np.ndarray,
        ranks_low: np.ndarray,
        num_items: int,
        k: int,
    ) -> tuple[float, float, int]:
        """Compute intruder penalties, missing neighbor penalties, overlap."""
        t_penalty = 0.0
        c_penalty = 0.0
        overlap_count = 0
        for i in range(num_items):
            low_set = {
                j for j in range(num_items) if j != i and ranks_low[i, j] <= k
            }
            high_set = {
                j for j in range(num_items) if j != i and ranks_high[i, j] <= k
            }
            overlap_count += len(low_set & high_set)
            for intruder in (low_set - high_set):
                t_penalty += ranks_high[i, intruder] - k
            for missing in (high_set - low_set):
                c_penalty += ranks_low[i, missing] - k
        return t_penalty, c_penalty, overlap_count

    @staticmethod
    def compute_neighborhood_metrics(
        high_dim_distances: np.ndarray,
        low_dim_distances: np.ndarray,
        neighborhood_size: int,
    ) -> dict[str, float]:
        """Compute Trustworthiness, Continuity, and co-ranking Q_NX at k."""
        num_items = high_dim_distances.shape[0]
        k = neighborhood_size
        ranks_high = ManifoldStressDiagnostics._compute_distance_ranks(
            high_dim_distances
        )
        ranks_low = ManifoldStressDiagnostics._compute_distance_ranks(
            low_dim_distances
        )

        t_pen, c_pen, overlaps = (
            ManifoldStressDiagnostics._evaluate_neighbor_penalties(
                ranks_high, ranks_low, num_items, k
            )
        )

        normalizer = num_items * k * (2 * num_items - 3 * k - 1)
        trustworthiness = (
            float(1.0 - (2.0 / normalizer) * t_pen) if normalizer > 0 else 0.0
        )
        continuity = (
            float(1.0 - (2.0 / normalizer) * c_pen) if normalizer > 0 else 0.0
        )
        q_nx = (
            float(overlaps / (num_items * k)) if num_items * k > 0 else 0.0
        )

        return {
            "trustworthiness": trustworthiness,
            "continuity": continuity,
            "Q_NX": q_nx,
        }


class ModelManifoldAnalyzer:
    """Embeds models into low-dimensional geometric configurations."""

    def __init__(
        self,
        pairwise_record: dict[str, Any],
        *,
        measure: str = "procrustes",
        null_draws: int = 20,
        cluster_threshold: float = 0.88,
        seed: int = 0,
    ) -> None:
        self.pairwise_record = pairwise_record
        self.measure = measure
        self.null_draws = null_draws
        self.cluster_threshold = cluster_threshold
        self.seed = seed
        self.panel_encoders = list(pair_sets.PANEL)
        self.num_encoders = len(self.panel_encoders)

    def analyze(self) -> dict[str, Any]:
        """Compute 2D metric and rank-monotonic MDS layouts."""
        raw_mat = self._build_dissimilarity_matrix()
        upper_idx = np.triu_indices(self.num_encoders, k=1)
        orig_dist = raw_mat[upper_idx]

        coords_metric, dist_metric, shepard_metric = (
            self._compute_metric_embedding(raw_mat, upper_idx, orig_dist)
        )
        coords_rank, dist_rank, shepard_rank, rank_mat, norm_ranks = (
            self._compute_rank_embedding(
                raw_mat, orig_dist, upper_idx, coords_metric
            )
        )
        coords_5d, dist_5d, shepard_5d = self._compute_multiscale_benchmark(
            raw_mat, upper_idx, orig_dist
        )

        var_metric = self._compute_classical_mds_variance_share(raw_mat)
        var_rank = self._compute_classical_mds_variance_share(rank_mat)

        nulls = self._compute_permutation_nulls(
            raw_mat,
            rank_mat,
            orig_dist,
            norm_ranks,
            upper_idx,
            shepard_metric,
            shepard_rank,
        )
        mst_16d = self._extract_minimum_spanning_tree(raw_mat)
        mst_5d = self._extract_minimum_spanning_tree(dist_5d)
        mst_2d = self._extract_minimum_spanning_tree(dist_metric)
        cophenetic, clusters = self._compute_clustering_and_cophenetic(
            raw_mat, dist_5d, dist_metric, orig_dist, upper_idx
        )

        return self._assemble_manifold_record(
            raw_mat,
            (coords_metric, dist_metric, shepard_metric, var_metric),
            (coords_rank, dist_rank, shepard_rank, var_rank),
            coords_5d,
            shepard_5d,
            nulls,
            (mst_16d, mst_5d, mst_2d),
            cophenetic,
            clusters,
        )

    def _compute_metric_embedding(
        self,
        raw_mat: np.ndarray,
        upper_idx: tuple[np.ndarray, np.ndarray],
        orig_dist: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Fit 2D metric MDS and compute Shepard disparity stresses."""
        coords = self._fit_metric_mds(raw_mat, n_components=2, n_init=32)
        dist_mat = squareform(pdist(coords, metric="euclidean"))
        shepard = ManifoldStressDiagnostics.compute_shepard_stresses(
            orig_dist, dist_mat[upper_idx]
        )
        return coords, dist_mat, shepard

    def _compute_rank_embedding(
        self,
        raw_mat: np.ndarray,
        orig_dist: np.ndarray,
        upper_idx: tuple[np.ndarray, np.ndarray],
        ref_coords: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], np.ndarray, np.ndarray]:
        """Fit rank-monotonic uncrowded MDS and align it to metric layout."""
        norm_ranks = (
            np.argsort(np.argsort(orig_dist)) + 1
        ) / float(len(orig_dist))
        rank_mat = np.zeros_like(raw_mat)
        rank_mat[upper_idx] = norm_ranks
        rank_mat += rank_mat.T

        coords = self._fit_rank_monotonic_mds(
            rank_mat, reference_coordinates=ref_coords
        )
        dist_mat = squareform(pdist(coords, metric="euclidean"))
        shepard = ManifoldStressDiagnostics.compute_shepard_stresses(
            norm_ranks, dist_mat[upper_idx]
        )
        return coords, dist_mat, shepard, rank_mat, norm_ranks

    def _compute_multiscale_benchmark(
        self,
        raw_mat: np.ndarray,
        upper_idx: tuple[np.ndarray, np.ndarray],
        orig_dist: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Fit 5D configuration as ground-truth low-dimensional benchmark."""
        coords = self._fit_metric_mds(raw_mat, n_components=5, n_init=32)
        dist_mat = squareform(pdist(coords, metric="euclidean"))
        shepard = ManifoldStressDiagnostics.compute_shepard_stresses(
            orig_dist, dist_mat[upper_idx]
        )
        return coords, dist_mat, shepard

    def _assemble_shepard_diagnostics(
        self,
        raw_mat: np.ndarray,
        dist_metric: np.ndarray,
        shep_metric: dict[str, float],
        var_metric: float,
        dist_rank: np.ndarray,
        shep_rank: dict[str, float],
        var_rank: float,
        shep_5d: dict[str, float],
        nulls: dict[str, Any],
    ) -> dict[str, Any]:
        """Assemble Shepard diagnostic goodness-of-fit blocks."""
        k3_metric = ManifoldStressDiagnostics.compute_neighborhood_metrics(
            raw_mat, dist_metric, 3
        )
        k5_metric = ManifoldStressDiagnostics.compute_neighborhood_metrics(
            raw_mat, dist_metric, 5
        )
        k3_rank = ManifoldStressDiagnostics.compute_neighborhood_metrics(
            raw_mat, dist_rank, 3
        )
        k5_rank = ManifoldStressDiagnostics.compute_neighborhood_metrics(
            raw_mat, dist_rank, 5
        )

        return {
            "raw_metric_mds": {
                **shep_metric,
                "classical_mds_2d_variance_share": var_metric,
                "null_ratio": nulls["raw_ratio"],
                "null_interval": nulls["raw_interval"],
                "null_monotonic": nulls["raw_monotonic"],
                "k3": k3_metric,
                "k5": k5_metric,
            },
            "rank_monotonic_uncrowded_mds": {
                **shep_rank,
                "classical_mds_2d_variance_share": var_rank,
                "null_monotonic": nulls["rank_monotonic"],
                "k3": k3_rank,
                "k5": k5_rank,
            },
            "mds_5d": shep_5d,
        }

    def _assemble_topology_section(
        self,
        raw_mat: np.ndarray,
        coords_metric: np.ndarray,
        coords_rank: np.ndarray,
        mst_16d: list[tuple[int, int, float]],
        mst_5d: list[tuple[int, int, float]],
        mst_2d: list[tuple[int, int, float]],
        cophenetic: dict[str, float],
    ) -> dict[str, Any]:
        """Assemble minimum spanning tree and topological crossings."""
        edge_set_5d = {(u, v) for u, v, _ in mst_5d}
        edge_set_16d = {(u, v) for u, v, _ in mst_16d}
        edge_set_2d = {(u, v) for u, v, _ in mst_2d}

        return {
            "edges_5d": [
                {
                    "u": self.panel_encoders[u],
                    "v": self.panel_encoders[v],
                    "distance_5d": w5,
                    "distance_true": float(raw_mat[u, v]),
                }
                for u, v, w5 in mst_5d
            ],
            "overlap_with_true_16d_mst": int(
                len(edge_set_5d & edge_set_16d)
            ),
            "overlap_with_naive_2d_mst": int(
                len(edge_set_5d & edge_set_2d)
            ),
            "crossings_on_metric_2d": self._find_2d_crossings(
                mst_5d, coords_metric
            ),
            "crossings_on_rank_monotonic_2d": self._find_2d_crossings(
                mst_5d, coords_rank
            ),
            "cophenetic_correlation": cophenetic,
        }

    def _map_coords_by_encoder(
        self, coordinates: np.ndarray
    ) -> dict[str, list[float]]:
        """Map coordinate rows to encoder names."""
        return {
            self.panel_encoders[i]: [float(c) for c in coordinates[i]]
            for i in range(self.num_encoders)
        }

    def _assemble_manifold_record(
        self,
        raw_mat: np.ndarray,
        metric_pack: tuple[np.ndarray, np.ndarray, dict[str, float], float],
        rank_pack: tuple[np.ndarray, np.ndarray, dict[str, float], float],
        coords_5d: np.ndarray,
        shep_5d: dict[str, float],
        nulls: dict[str, Any],
        mst_pack: tuple[list, list, list],
        cophenetic: dict[str, float],
        clusters: dict[str, int],
    ) -> dict[str, Any]:
        """Assemble comprehensive output dictionary for manifold."""
        coords_m, dist_m, shep_m, var_m = metric_pack
        coords_r, dist_r, shep_r, var_r = rank_pack
        mst_16d, mst_5d, mst_2d = mst_pack

        shep_dict = self._assemble_shepard_diagnostics(
            raw_mat,
            dist_m,
            shep_m,
            var_m,
            dist_r,
            shep_r,
            var_r,
            shep_5d,
            nulls,
        )
        topo_dict = self._assemble_topology_section(
            raw_mat, coords_m, coords_r, mst_16d, mst_5d, mst_2d, cophenetic
        )
        mst_true = [
            {
                "u": self.panel_encoders[u],
                "v": self.panel_encoders[v],
                "distance": w,
            }
            for u, v, w in mst_16d
        ]

        return {
            "name": "model_manifold_geometry",
            "measure": self.measure,
            "encoders": self.panel_encoders,
            "coords_2d": self._map_coords_by_encoder(coords_m),
            "coords_2d_rank_monotonic": self._map_coords_by_encoder(coords_r),
            "coords_5d": self._map_coords_by_encoder(coords_5d),
            "stress_1": shep_m["ratio_stress1"],
            "shepard_diagnostics": shep_dict,
            "minimum_spanning_tree": mst_true,
            "mst_5d_in_2d": topo_dict,
            "group_average_clusters": {
                "distance_threshold": self.cluster_threshold,
                "cluster_id_per_encoder": clusters,
            },
            "families": {
                "architecture": pair_sets.FAMILY_ARCH,
                "objective": pair_sets.FAMILY_OBJ,
                "domain": pair_sets.FAMILY_DOM,
            },
        }

    def _build_dissimilarity_matrix(self) -> np.ndarray:
        """Construct high-dimensional dissimilarity matrix."""
        pairs = self.pairwise_record["pairs"][self.measure]
        sim_mat = np.eye(self.num_encoders, dtype=np.float64)

        for i in range(self.num_encoders):
            for j in range(i + 1, self.num_encoders):
                enc_a, enc_b = self.panel_encoders[i], self.panel_encoders[j]
                val = float(
                    pairs.get(
                        f"{enc_a}__{enc_b}", pairs.get(f"{enc_b}__{enc_a}", 0.0)
                    )
                )
                sim_mat[i, j] = sim_mat[j, i] = val

        dissim = np.sqrt(np.clip(2.0 * (1.0 - sim_mat), 0.0, None))
        np.fill_diagonal(dissim, 0.0)
        return dissim

    def _fit_metric_mds(
        self,
        dissimilarity_matrix: np.ndarray,
        *,
        n_components: int = 2,
        n_init: int = 32,
    ) -> np.ndarray:
        """Fit metric multidimensional scaling using SMACOF algorithm."""
        mds = MDS(
            n_components=n_components,
            metric=True,
            dissimilarity="precomputed",
            random_state=self.seed,
            n_init=n_init,
            max_iter=1000,
            normalized_stress="auto",
        )
        return mds.fit_transform(dissimilarity_matrix)

    def _fit_rank_monotonic_mds(
        self,
        rank_dissimilarity_matrix: np.ndarray,
        reference_coordinates: np.ndarray,
    ) -> np.ndarray:
        """Fit rank-order MDS and Procrustes-orient to reference layout."""
        mds_rank = MDS(
            n_components=2,
            metric=True,
            dissimilarity="precomputed",
            random_state=self.seed,
            n_init=100,
            max_iter=1000,
            normalized_stress="auto",
        )
        coordinates_rank = mds_rank.fit_transform(rank_dissimilarity_matrix)

        ref_mean = reference_coordinates.mean(axis=0, keepdims=True)
        centered_ref = reference_coordinates - ref_mean
        rank_mean = coordinates_rank.mean(axis=0, keepdims=True)
        centered_rank = coordinates_rank - rank_mean
        u_svd, _, vt_svd = _scipy_svd(
            centered_rank.T @ centered_ref, full_matrices=False
        )
        return centered_rank @ (u_svd @ vt_svd)

    def _compute_classical_mds_variance_share(
        self, dissimilarity_matrix: np.ndarray
    ) -> float:
        """Compute the eigenvalue proportion captured in top-2 coords."""
        n = self.num_encoders
        centering = np.eye(n) - np.ones((n, n)) / n
        gram = -0.5 * centering @ (dissimilarity_matrix ** 2) @ centering
        eigenvalues = np.linalg.eigvalsh(gram)[::-1]
        positive_evals = eigenvalues[eigenvalues > 0]
        if positive_evals.sum() > 0:
            return float(positive_evals[:2].sum() / positive_evals.sum())
        return 0.0

    def _compute_permutation_nulls(
        self,
        raw_dissimilarity: np.ndarray,
        rank_dissimilarity: np.ndarray,
        original_distances: np.ndarray,
        normalized_ranks: np.ndarray,
        upper_triangle_indices: tuple[np.ndarray, np.ndarray],
        shepard_metric: dict[str, float],
        shepard_rank: dict[str, float],
    ) -> dict[str, Any]:
        """Compute null stress distributions by permuting pairwise entries."""
        rng = np.random.default_rng(self.seed + 11)
        null_raw_ratio: list[float] = []
        null_raw_interval: list[float] = []
        null_raw_monotonic: list[float] = []
        null_rank_monotonic: list[float] = []

        for draw_idx in range(self.null_draws):
            res_raw, res_rank = self._evaluate_single_permutation_draw(
                raw_dissimilarity,
                rank_dissimilarity,
                original_distances,
                normalized_ranks,
                upper_triangle_indices,
                rng,
                draw_idx,
            )
            null_raw_ratio.append(res_raw["ratio_stress1"])
            null_raw_interval.append(res_raw["interval_stress1"])
            null_raw_monotonic.append(res_raw["monotonic_stress1"])
            null_rank_monotonic.append(res_rank)

        return {
            "raw_ratio": self._summarize_null(
                shepard_metric["ratio_stress1"], null_raw_ratio
            ),
            "raw_interval": self._summarize_null(
                shepard_metric["interval_stress1"], null_raw_interval
            ),
            "raw_monotonic": self._summarize_null(
                shepard_metric["monotonic_stress1"], null_raw_monotonic
            ),
            "rank_monotonic": self._summarize_null(
                shepard_rank["monotonic_stress1"], null_rank_monotonic
            ),
        }

    def _evaluate_single_permutation_draw(
        self,
        raw_mat: np.ndarray,
        rank_mat: np.ndarray,
        orig_dist: np.ndarray,
        norm_ranks: np.ndarray,
        upper_idx: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator,
        draw_idx: int,
    ) -> tuple[dict[str, float], float]:
        """Fit MDS on a single permuted dissimilarity matrix draw."""
        perm = rng.permutation(len(orig_dist))
        perm_raw = np.zeros_like(raw_mat)
        perm_raw[upper_idx] = orig_dist[perm]
        perm_raw += perm_raw.T

        mds_raw = MDS(
            n_components=2,
            metric=True,
            dissimilarity="precomputed",
            random_state=self.seed + 100 + draw_idx,
            n_init=8,
            max_iter=400,
            normalized_stress="auto",
        )
        coords_raw = mds_raw.fit_transform(perm_raw)
        dist_raw = squareform(pdist(coords_raw, metric="euclidean"))[upper_idx]
        shep_raw = ManifoldStressDiagnostics.compute_shepard_stresses(
            perm_raw[upper_idx], dist_raw
        )

        perm_rank = np.zeros_like(rank_mat)
        perm_rank[upper_idx] = norm_ranks[perm]
        perm_rank += perm_rank.T
        mds_rank = MDS(
            n_components=2,
            metric=True,
            dissimilarity="precomputed",
            random_state=self.seed + 500 + draw_idx,
            n_init=8,
            max_iter=400,
            normalized_stress="auto",
        )
        coords_rank = mds_rank.fit_transform(perm_rank)
        dist_rank = squareform(
            pdist(coords_rank, metric="euclidean")
        )[upper_idx]
        shep_rank = ManifoldStressDiagnostics.compute_shepard_stresses(
            perm_rank[upper_idx], dist_rank
        )

        return shep_raw, shep_rank["monotonic_stress1"]

    def _summarize_null(
        self, observed_value: float, null_values: list[float]
    ) -> dict[str, float]:
        """Summarize mean, std, empirical p-value, and z-score."""
        null_arr = np.asarray(null_values, dtype=float)
        if null_arr.size == 0:
            return {
                "observed": observed_value,
                "null_mean": 0.0,
                "null_std": 0.0,
                "p": 1.0,
                "z": 0.0,
            }
        null_mean = float(null_arr.mean())
        null_std = (
            float(null_arr.std(ddof=1)) if null_arr.size > 1 else 1e-9
        )
        p_val = float(
            (np.sum(null_arr <= observed_value) + 1) / (null_arr.size + 1)
        )
        z_score = float((observed_value - null_mean) / max(null_std, 1e-9))
        return {
            "observed": observed_value,
            "null_mean": null_mean,
            "null_std": null_std,
            "p": p_val,
            "z": z_score,
        }

    def _extract_minimum_spanning_tree(
        self,
        distance_matrix: np.ndarray,
    ) -> list[tuple[int, int, float]]:
        """Compute the minimum spanning tree over a symmetric matrix."""
        from scipy.sparse.csgraph import minimum_spanning_tree
        tree_adjacency = minimum_spanning_tree(distance_matrix).toarray()
        edge_list: list[tuple[int, int, float]] = []
        for i in range(self.num_encoders):
            for j in range(self.num_encoders):
                if tree_adjacency[i, j] > 0:
                    u, v = min(i, j), max(i, j)
                    edge_list.append((u, v, float(distance_matrix[u, v])))
        return sorted(edge_list)

    def _find_2d_crossings(
        self,
        edge_list: list[tuple[int, int, float]],
        coordinates_2d: np.ndarray,
    ) -> list[dict[str, str]]:
        """Identify crossings when 5D MST edges are projected onto 2D."""
        def ccw(a, b, c):
            return bool(
                (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
            )

        crossings: list[dict[str, str]] = []
        for i in range(len(edge_list)):
            u1, v1, _ = edge_list[i]
            for j in range(i + 1, len(edge_list)):
                u2, v2, _ = edge_list[j]
                if len({u1, v1, u2, v2}) < 4:
                    continue
                p1, p2 = coordinates_2d[u1], coordinates_2d[v1]
                p3, p4 = coordinates_2d[u2], coordinates_2d[v2]
                cond1 = ccw(p1, p3, p4) != ccw(p2, p3, p4)
                cond2 = ccw(p1, p2, p3) != ccw(p1, p2, p4)
                if cond1 and cond2:
                    name_a = (
                        f"{self.panel_encoders[u1]}--{self.panel_encoders[v1]}"
                    )
                    name_b = (
                        f"{self.panel_encoders[u2]}--{self.panel_encoders[v2]}"
                    )
                    crossings.append({"edge_a": name_a, "edge_b": name_b})
        return crossings

    def _compute_clustering_and_cophenetic(
        self,
        raw_dissimilarity: np.ndarray,
        distance_matrix_5d: np.ndarray,
        distance_matrix_2d: np.ndarray,
        original_distances: np.ndarray,
        upper_triangle_indices: tuple[np.ndarray, np.ndarray],
    ) -> tuple[dict[str, float], dict[str, int]]:
        """Compute cophenetic correlation and average-linkage clusters."""
        linkage_true = linkage(
            squareform(raw_dissimilarity, checks=False), method="average"
        )
        cophenetic_true, _ = cophenet(linkage_true, original_distances)

        up_5d = distance_matrix_5d[upper_triangle_indices]
        linkage_5d = linkage(up_5d, method="average")
        cophenetic_5d, _ = cophenet(linkage_5d, up_5d)

        up_2d = distance_matrix_2d[upper_triangle_indices]
        linkage_2d = linkage(up_2d, method="average")
        cophenetic_2d, _ = cophenet(linkage_2d, up_2d)

        cluster_labels = fcluster(
            linkage_true, t=self.cluster_threshold, criterion="distance"
        )
        cluster_assignment = {
            self.panel_encoders[i]: int(cluster_labels[i])
            for i in range(self.num_encoders)
        }

        cophenetic_dict = {
            "true_16d": float(cophenetic_true),
            "mds_5d": float(cophenetic_5d),
            "mds_2d": float(cophenetic_2d),
        }
        return cophenetic_dict, cluster_assignment
