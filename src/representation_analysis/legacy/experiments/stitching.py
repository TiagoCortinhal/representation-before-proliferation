# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Model stitching, and what survives it: labels, or geometry.

Stitching asks whether two encoders are the same representation up to a linear change of
coordinates (Bansal, Nakkiran and Barak, NeurIPS 2021). Fit a ridge map from the source's features
to the target's, push the source through it, and read the result with the target's OWN plane probe,
which has never seen the source. If accuracy holds at the target's own level, everything that probe
needs is present in the source and reachable by a linear map.

Retention is **target-normalised** throughout: the stitched accuracy divided by the target's own
accuracy. That is the convention the Methods define and the one the reported 0.875 uses. The two
normalisations give materially different answers to the directional question -- 0.95/0.80 by target
against 0.88/0.85 by source -- so mixing them inside one claim is how a printed pair ends up
describing neither.

Three references make a retention number readable, and all three are computed here: the target's
own accuracy (the ceiling), a stitch from a row-permuted source (the floor, which keeps the
dimensionality and the ridge while destroying the correspondence), and the majority baseline.

``StitchGeometry`` is the second question. A map can carry everything a label probe needs while
moving every image somewhere else, so agreement on labels is weaker than agreement on geometry.
It compares the mapped source against the target's own features on held-out patients only -- a map
fitted and tested on the same rows matches the target by construction.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ..encoders import registry
from ..probing import PLANE_CHANCE, balanced_accuracy, corrected

SEED = 0
ALPHAS = (0.1, 1.0, 10.0, 100.0)
"""The ridge grid. Selected per fold and per pair, and the choice is recorded, not assumed."""

FOLDS = 5
WIDTH = 150
NEIGHBOURS = 10
CHUNK = 512


# --------------------------------------------------------------------------------------------- #
# the shared space
# --------------------------------------------------------------------------------------------- #


def whitened(features: np.ndarray, width: int = WIDTH, seed: int = SEED) -> np.ndarray:
    """One encoder's features standardised then whitened to ``width`` components.

    Whitening is what makes a ridge map between two encoders well posed: without it the map is
    dominated by whichever encoder has the larger raw scale. It also changes what a geometry
    measure reports, which is why every number here states the space it was computed in.
    """
    return _reduced(features, width, seed, whiten=True)


def unwhitened(features: np.ndarray, width: int = WIDTH, seed: int = SEED) -> np.ndarray:
    """The same 150 principal components WITHOUT scaling each to unit variance.

    Asked for because CKA and mutual k-NN on whitened components give every direction equal weight,
    which flatters a local measure: the components a model barely uses are stretched to the same
    scale as the ones carrying its signal. Reported beside the whitened values rather than instead
    of them -- this project has already recorded that whitening is not neutral and that a geometry
    number must state its space.
    """
    return _reduced(features, width, seed, whiten=False)


def _reduced(features: np.ndarray, width: int, seed: int, whiten: bool) -> np.ndarray:
    scaled = StandardScaler().fit_transform(features.astype(np.float64))
    if width <= 0 or width >= scaled.shape[1]:
        return scaled
    return PCA(min(width, *scaled.shape), whiten=whiten, random_state=seed).fit_transform(scaled)


def prepare(features: np.ndarray, components: int = WIDTH, seed: int = 0) -> np.ndarray:
    """Standardise then whiten to a fixed width, the space the transfer measures are read in.

    The width is capped at what the data can support, so a narrow encoder is reduced to its own
    rank rather than raising. Every cached encoder here is wider than the default.

    **Not interchangeable with ``whitened``, despite computing the same thing on every cache in
    this audit.** ``whitened`` returns the standardised features *unrotated* when the requested
    width is at least the number of columns; this always applies the PCA. Embedding widths here
    run from 256 to 2048 against a default of 150 components, so that branch is never taken on real
    features and the two agree — but they diverge on anything narrower, which is every unit test
    and any future encoder below 150 dimensions. Swapping one for the other would therefore pass
    the audit and change the meaning of the measure elsewhere, so both exist and both say so.
    """
    scaled = StandardScaler().fit_transform(features.astype(np.float64))
    width = min(components, *scaled.shape)
    return PCA(width, whiten=True, random_state=seed).fit_transform(scaled)


@dataclass(frozen=True)
class Fold:
    """One patient-grouped split. Train and test share no patient."""

    index: int
    train: np.ndarray
    test: np.ndarray


def patient_folds(labels: np.ndarray, patient: np.ndarray, count: int = FOLDS) -> list[Fold]:
    splitter = GroupKFold(count)
    return [
        Fold(i, train, test)
        for i, (train, test) in enumerate(
            splitter.split(labels.reshape(-1, 1), labels, groups=patient)
        )
    ]


# --------------------------------------------------------------------------------------------- #
# the map
# --------------------------------------------------------------------------------------------- #


@dataclass
class RidgeMap:
    """A linear map from one whitened space to another, fitted without labels."""

    alpha: float
    _model: RidgeCV

    @classmethod
    def fit(
        cls, source: np.ndarray, target: np.ndarray, alphas: Sequence[float] = ALPHAS
    ) -> RidgeMap:
        model = RidgeCV(alphas=list(alphas)).fit(source, target)
        return cls(float(model.alpha_), model)

    def apply(self, source: np.ndarray) -> np.ndarray:
        return self._model.predict(source)

    def reconstruction(self, source: np.ndarray, target: np.ndarray) -> float:
        """R² of the map on rows it was not fitted on: S1-c."""
        predicted = self.apply(source)
        residual = ((target - predicted) ** 2).sum()
        total = ((target - target.mean(axis=0)) ** 2).sum()
        return float(1.0 - residual / total) if total > 0 else float("nan")


def plane_probe(rows: np.ndarray, plane: np.ndarray) -> LogisticRegression:
    """The target's own probe. C and the iteration cap match the stitching convention."""
    return LogisticRegression(max_iter=300, C=0.1).fit(rows, plane)


def retention(
    source: np.ndarray, targets: dict[str, np.ndarray], plane: np.ndarray, folds: list[Fold]
) -> dict[str, dict[str, float]]:
    """Target-normalised retention of a ridge map from one source into each target, and back.

    The measurement behind the paper's random-network reference, and behind the crop repeat of it.
    It was defined in ``run_random_weights.py``, which does not ship, and imported from there by
    ``run_crop_retention.py``, which does -- so the shipped script could not run from the archive.

    Both directions are returned because they answer different questions and are not symmetric:
    ``random_into_trained`` asks whether the target's probe can read a map OUT of the source, and
    ``trained_into_random`` whether the source's probe can read a map out of the target. Each
    carries the probe's own accuracy on the same held-out rows, since a ratio near one means
    nothing without knowing what it is a ratio of.
    """
    out = {}
    for name, target in targets.items():
        forward, backward, own, source_own = [], [], [], []
        for fold in folds:
            probe_t = plane_probe(target[fold.train], plane[fold.train])
            mapped = RidgeMap.fit(source[fold.train], target[fold.train]).apply(source[fold.test])
            forward.append(float(balanced_accuracy(plane[fold.test], probe_t.predict(mapped))))
            own.append(
                float(balanced_accuracy(plane[fold.test], probe_t.predict(target[fold.test])))
            )
            probe_s = plane_probe(source[fold.train], plane[fold.train])
            back = RidgeMap.fit(target[fold.train], source[fold.train]).apply(target[fold.test])
            backward.append(float(balanced_accuracy(plane[fold.test], probe_s.predict(back))))
            source_own.append(
                float(balanced_accuracy(plane[fold.test], probe_s.predict(source[fold.test])))
            )
        f, o = float(np.mean(forward)), float(np.mean(own))
        b, s = float(np.mean(backward)), float(np.mean(source_own))
        out[name] = {
            "random_into_trained": f / o if o > 0 else float("nan"),
            "random_into_trained_corrected": (
                corrected(f, PLANE_CHANCE) / corrected(o, PLANE_CHANCE)
            ),
            "trained_into_random": b / s if s > 0 else float("nan"),
            "target_own": o,
            "source_own": s,
        }
    return out


# --------------------------------------------------------------------------------------------- #
# the retention matrix
# --------------------------------------------------------------------------------------------- #


@dataclass
class StitchMatrix:
    """Out-of-fold stitched plane accuracy for every ordered pair, with its two references."""

    encoders: list[str]
    stitched: dict[str, dict[str, float]]
    self_accuracy: dict[str, float]
    permuted_floor: dict[str, float]
    alphas: dict[str, dict[str, float]]
    n: int
    width: int
    classes: int
    majority: float

    def retention(self, source: str, target: str) -> float:
        """Target-normalised: the stitched accuracy over the TARGET's own accuracy."""
        own = self.self_accuracy[target]
        return float(self.stitched[source][target] / own) if own > 0 else float("nan")

    def ordered_pairs(self) -> list[tuple[str, str]]:
        return [(a, b) for a in self.encoders for b in self.encoders if a != b]

    def retentions(self) -> dict[tuple[str, str], float]:
        return {pair: self.retention(*pair) for pair in self.ordered_pairs()}

    def rank_by_own_accuracy(self) -> list[str]:
        """Models ordered by their own plane accuracy, best first. Panel (a)'s row order."""
        return sorted(self.encoders, key=lambda name: -self.self_accuracy[name])

    def directional_means(self) -> dict[str, float]:
        """Retention into a less accurate target, and into a more accurate one.

        'More accurate into less accurate' is a statement about the PAIR, so it is read off the two
        own-accuracies, not off a global median.
        """
        downward, upward = [], []
        for (source, target), value in self.retentions().items():
            if np.isnan(value):
                continue
            bucket = downward if self.self_accuracy[source] > self.self_accuracy[target] else upward
            bucket.append(value)
        return {
            "more_into_less_accurate": float(np.mean(downward)),
            "less_into_more_accurate": float(np.mean(upward)),
            "n_more_into_less": len(downward),
            "n_less_into_more": len(upward),
        }

    def above_one(self) -> dict[str, float]:
        """Pairs where the stitch beats the target's own probe, and the largest."""
        values = [v for v in self.retentions().values() if not np.isnan(v)]
        return {
            "pairs_above_one": int(sum(1 for v in values if v > 1.0)),
            "max_retention": float(max(values)),
            "min_retention": float(min(values)),
        }

    def summary(self) -> dict:
        values = [v for v in self.retentions().values() if not np.isnan(v)]
        offdiagonal = [self.stitched[a][b] for a, b in self.ordered_pairs()]
        out = {
            "mean_self": float(np.mean(list(self.self_accuracy.values()))),
            "mean_stitched_offdiagonal": float(np.mean(offdiagonal)),
            "min_stitched_offdiagonal": float(np.min(offdiagonal)),
            "mean_permuted_floor": float(np.mean(list(self.permuted_floor.values()))),
            "mean_retention": float(np.mean(values)),
            "retention_normalisation": "target: stitched / target's own accuracy",
            "pairs_within_0.05_of_target_self": int(
                sum(
                    1
                    for a, b in self.ordered_pairs()
                    if self.self_accuracy[b] - self.stitched[a][b] <= 0.05
                )
            ),
            "n_offdiagonal_pairs": len(offdiagonal),
        }
        out.update(self.directional_means())
        out.update(self.above_one())
        return out

    def as_json(self) -> dict:
        return {
            "design": __doc__,
            "encoders": self.encoders,
            "n": self.n,
            "pca_dim": self.width,
            "metric": "balanced accuracy of the plane, source in rows, target in columns",
            "majority_baseline": self.majority,
            "chance_balanced": 1.0 / self.classes,
            "stitched": self.stitched,
            "self": self.self_accuracy,
            "permuted_floor": self.permuted_floor,
            "ridge_alpha_selected": self.alphas,
            "rank_by_own_plane_accuracy": self.rank_by_own_accuracy(),
            "summary": self.summary(),
        }


class MatrixBuilder:
    """Fills a ``StitchMatrix`` fold by fold, holding one fold's maps at a time."""

    def __init__(
        self,
        spaces: dict[str, np.ndarray],
        plane: np.ndarray,
        patient: np.ndarray,
        seed: int = SEED,
    ) -> None:
        self.spaces = spaces
        self.encoders = list(spaces)
        self.plane = plane
        self.patient = patient
        self.rng = np.random.default_rng(seed)

    def _blank(self) -> dict[str, dict[str, np.ndarray]]:
        size = len(self.plane)
        return {a: {b: np.full(size, -1) for b in self.encoders} for a in self.encoders}

    def run(self, report=print) -> StitchMatrix:
        predicted = self._blank()
        permuted = {b: np.full(len(self.plane), -1) for b in self.encoders}
        alphas = {a: {b: [] for b in self.encoders} for a in self.encoders}
        folds = patient_folds(self.plane, self.patient)

        for fold in folds:
            probes = {
                b: plane_probe(self.spaces[b][fold.train], self.plane[fold.train])
                for b in self.encoders
            }
            shuffle = self.rng.permutation(len(fold.train))
            for source in self.encoders:
                self._one_source(source, fold, probes, predicted, permuted, alphas, shuffle)
            report("fold %d/%d done" % (fold.index + 1, len(folds)))

        return self._collect(predicted, permuted, alphas)

    def _one_source(self, source, fold, probes, predicted, permuted, alphas, shuffle) -> None:
        rows = self.spaces[source]
        for target in self.encoders:
            mapping = RidgeMap.fit(rows[fold.train], self.spaces[target][fold.train])
            predicted[source][target][fold.test] = probes[target].predict(
                mapping.apply(rows[fold.test])
            )
            alphas[source][target].append(mapping.alpha)
        floor = RidgeMap.fit(rows[fold.train][shuffle], rows[fold.train])
        permuted[source][fold.test] = probes[source].predict(floor.apply(rows[fold.test]))

    def _collect(self, predicted, permuted, alphas) -> StitchMatrix:
        stitched = {
            a: {b: balanced_accuracy(self.plane, predicted[a][b]) for b in self.encoders}
            for a in self.encoders
        }
        return StitchMatrix(
            encoders=self.encoders,
            stitched=stitched,
            self_accuracy={b: stitched[b][b] for b in self.encoders},
            permuted_floor={b: balanced_accuracy(self.plane, permuted[b]) for b in self.encoders},
            alphas={
                a: {b: float(np.median(alphas[a][b])) for b in self.encoders} for a in self.encoders
            },
            n=len(self.plane),
            width=self.spaces[self.encoders[0]].shape[1],
            classes=int(len(np.unique(self.plane))),
            majority=float(np.bincount(self.plane.astype(int)).max() / len(self.plane)),
        )


# --------------------------------------------------------------------------------------------- #
# groupings: is retention similar within and across families?
# --------------------------------------------------------------------------------------------- #

GROUPED_BY = ("architecture", "objective", "domain")
"""The three ways the paper splits the pairs. Each names a field on the model record."""


def grouping(field: str, names: Iterable[str] | None = None) -> dict[str, str]:
    """model -> its value for ``field``, read from the registry rather than a table here.

    The three dicts this replaced -- ARCHITECTURE, OBJECTIVE, DOMAIN -- described each model a
    second time, keyed by name, and nothing checked them against the registry. MOFO was labelled
    self-distillation in OBJECTIVE while its authors describe a segmentation model, and the
    mislabel survived because the only place it could be contradicted was a dict nobody read
    beside the model card. One record per model now, so there is nothing to disagree with.

    Models whose field is UNRECORDED are omitted rather than grouped under a placeholder: a
    grouping over "unrecorded" would report a within-group mean for models that share only our
    ignorance.
    """
    chosen = registry.PAPER_AUDIT if names is None else names
    out = {}
    for name in chosen:
        value = getattr(registry.get(name), field)
        if value != registry.UNRECORDED:
            out[name] = value
    return out


@dataclass(frozen=True)
class GroupedRetention:
    """Mean retention for pairs inside one group and for pairs that cross groups."""

    grouping: str
    assignment: dict[str, str]
    within: float
    across: float
    n_within: int
    n_across: int
    per_group_within: dict[str, float]

    def as_json(self) -> dict:
        return {
            "assignment": self.assignment,
            "mean_within_group": self.within,
            "mean_across_group": self.across,
            "difference_within_minus_across": self.within - self.across,
            "n_within": self.n_within,
            "n_across": self.n_across,
            "mean_within_each_group": self.per_group_within,
        }


def group_retention(
    matrix: StitchMatrix, grouping: str, assignment: dict[str, str]
) -> GroupedRetention:
    """Split the 240 pairs by whether source and target share a group."""
    within, across = [], []
    per_group: dict[str, list[float]] = {}
    for (source, target), value in matrix.retentions().items():
        if np.isnan(value):
            continue
        if assignment[source] == assignment[target]:
            within.append(value)
            per_group.setdefault(assignment[source], []).append(value)
        else:
            across.append(value)
    return GroupedRetention(
        grouping=grouping,
        assignment={name: assignment[name] for name in matrix.encoders},
        within=float(np.mean(within)) if within else float("nan"),
        across=float(np.mean(across)) if across else float("nan"),
        n_within=len(within),
        n_across=len(across),
        per_group_within={key: float(np.mean(values)) for key, values in sorted(per_group.items())},
    )


def all_groupings(matrix: StitchMatrix) -> dict[str, dict]:
    return {
        field: group_retention(matrix, field, grouping(field, matrix.encoders)).as_json()
        for field in GROUPED_BY
    }


# --------------------------------------------------------------------------------------------- #
# S1: geometry after the map
# --------------------------------------------------------------------------------------------- #


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    """Linear CKA between two centred feature matrices on the same rows.

    Computed through the feature-space Gram products rather than n x n kernels: identical value,
    and it does not allocate a 12,058-square matrix per pair.
    """
    a = np.atleast_2d(left) - np.atleast_2d(left).mean(axis=0)
    b = np.atleast_2d(right) - np.atleast_2d(right).mean(axis=0)
    cross = float(np.sum((a.T @ b) ** 2))
    norm_a = float(np.sum((a.T @ a) ** 2))
    norm_b = float(np.sum((b.T @ b) ** 2))
    if norm_a <= 0 or norm_b <= 0:
        return float("nan")
    return cross / np.sqrt(norm_a * norm_b)


def neighbours_outside_group(
    rows: np.ndarray, group: np.ndarray, k: int = NEIGHBOURS
) -> np.ndarray:
    """Each row's k nearest neighbours that belong to a different group.

    The same definition the neighbourhood analysis uses: other patients only, so a neighbour can
    never be another frame of the same scan. Chunked, because the full distance matrix is 1.2 GB
    per model at the cohort's size and only the k smallest entries of each row are wanted.
    """
    count = len(rows)
    out = np.full((count, k), -1, dtype=np.int64)
    squared = (rows**2).sum(axis=1)
    for start in range(0, count, CHUNK):
        stop = min(start + CHUNK, count)
        block = squared[start:stop, None] + squared[None, :] - 2.0 * (rows[start:stop] @ rows.T)
        for offset in range(stop - start):
            index = start + offset
            eligible = group != group[index]
            eligible[index] = False
            masked = np.where(eligible, block[offset], np.inf)
            take = np.argpartition(masked, min(k, len(masked) - 1))[:k]
            out[index] = take[np.argsort(masked[take])]
    return out


def mutual_overlap(left: np.ndarray, right: np.ndarray) -> float:
    """Mean share of each row's neighbour set shared by the two spaces."""
    k = left.shape[1]
    return float(np.mean([len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(left, right)]))


def permuted_overlap(left: np.ndarray, right: np.ndarray, seed: int = SEED) -> float:
    """The floor: each row's neighbourhood compared with a RANDOM other row's.

    Both spaces keep their own geometry intact and only the correspondence between them is
    destroyed, which is the same construction the stitching matrix's permuted floor uses. A null
    that instead re-ran the neighbour search on shuffled features would also destroy the geometry,
    and would answer a different question.
    """
    rng = np.random.default_rng(seed)
    return mutual_overlap(left, right[rng.permutation(len(right))])


def split_half_ceiling(
    rows: np.ndarray, group: np.ndarray, k: int = NEIGHBOURS, seed: int = SEED
) -> dict[str, float]:
    """How far one encoder's own neighbourhoods survive a split of its dimensions.

    Intended as the ceiling a cross-model overlap is read against: two encoders cannot agree about
    images more than one agrees with itself. Computed under the S1 conventions -- other-patient
    neighbours, the same k -- because the package's older ``self_reliability`` allows a neighbour
    from the query's own patient and sits at a different level.

    **It is not usable as a denominator, and the returned ``half_vs_full`` is why.** Each half has
    HALF the width, and halving the width destroys neighbourhood structure on its own: a half
    reproduces only about 0.42-0.59 of its own full space's neighbours. So ``half_vs_half``
    measures the agreement of two degraded representations, while the cross-model comparison it
    would normalise uses full width on both sides. Dividing one by the other mixes reproducibility
    with capacity and can put the ratio above 1, which is a broken reference rather than a result.

    Both numbers are returned so the caveat travels with the figure instead of being recalled.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(rows.shape[1])
    half, other = order[: rows.shape[1] // 2], order[rows.shape[1] // 2 :]
    found_half = neighbours_outside_group(rows[:, half], group, k)
    found_other = neighbours_outside_group(rows[:, other], group, k)
    found_full = neighbours_outside_group(rows, group, k)
    return {
        "half_vs_half": mutual_overlap(found_half, found_other),
        "half_vs_full": 0.5
        * (mutual_overlap(found_full, found_half) + mutual_overlap(found_full, found_other)),
    }


def permuted_cka(left: np.ndarray, right: np.ndarray, seed: int = SEED) -> float:
    """CKA's floor: the same two spaces with their row correspondence destroyed."""
    rng = np.random.default_rng(seed)
    return linear_cka(left[rng.permutation(len(left))], right)


def within_cell_overlap(left: np.ndarray, right: np.ndarray, order: np.ndarray) -> float:
    """Mutual k-NN against a correspondence shuffled only inside scanner-plane cells."""
    return mutual_overlap(left, right[order])


def within_cell_cka(left: np.ndarray, right: np.ndarray, order: np.ndarray) -> float:
    """CKA against a correspondence shuffled only inside scanner-plane cells."""
    return linear_cka(left[order], right)


def shared_neighbour_factors(
    left: np.ndarray, right: np.ndarray, factors: dict[str, np.ndarray]
) -> dict[str, float]:
    """Of the neighbours the two spaces agree on, the share also sharing the query's factor.

    This is what separates 'the map carries anatomy' from 'the map carries the scanner': if the
    agreed neighbours share the query's machine far more often than chance, the geometry that
    survives the map is acquisition structure.
    """
    out: dict[str, list[float]] = {name: [] for name in factors}
    for index, (a, b) in enumerate(zip(left, right)):
        shared = sorted(set(a.tolist()) & set(b.tolist()))
        if not shared:
            continue
        for name, values in factors.items():
            out[name].append(float((values[shared] == values[index]).mean()))
    return {
        name: (float(np.mean(values)) if values else float("nan")) for name, values in out.items()
    }


def chance_factor_rates(factors: dict[str, np.ndarray], group: np.ndarray) -> dict[str, float]:
    """What a random other-group row would share, averaged over queries."""
    out = {}
    for name, values in factors.items():
        shares = []
        for index in range(len(values)):
            eligible = group != group[index]
            if eligible.any():
                shares.append(float((values[eligible] == values[index]).mean()))
        out[name] = float(np.mean(shares))
    return out


def purity(found: np.ndarray, values: np.ndarray, chance: float) -> dict[str, float]:
    """Share of neighbours sharing the query's value, raw and chance-corrected."""
    raw = float(np.mean([(values[row] == values[index]).mean() for index, row in enumerate(found)]))
    corrected = (raw - chance) / (1.0 - chance) if chance < 1.0 else float("nan")
    return {"raw": raw, "corrected": float(corrected)}


@dataclass
class PairGeometry:
    """S1-a to S1-d for one ordered pair, pooled over the held-out rows of every fold."""

    source: str
    target: str
    mutual_knn_mapped: float
    mutual_knn_raw: float
    cka_mapped: float
    cka_raw: float
    reconstruction_r2: float
    purity_mapped: dict[str, dict[str, float]]
    purity_target: dict[str, dict[str, float]]
    shared_factors: dict[str, float]
    alpha: float

    def as_json(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "S1a_mutual_knn_after_map": self.mutual_knn_mapped,
            "S1a_mutual_knn_raw": self.mutual_knn_raw,
            "S1b_cka_after_map": self.cka_mapped,
            "S1b_cka_raw": self.cka_raw,
            "S1c_reconstruction_r2_heldout": self.reconstruction_r2,
            "S1d_purity_mapped": self.purity_mapped,
            "S1d_purity_target": self.purity_target,
            "S1a_shared_neighbour_factor_share": self.shared_factors,
            "ridge_alpha": self.alpha,
        }
