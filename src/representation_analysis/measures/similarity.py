# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""What two encoders share: kernel alignment, category distances, and the nulls each is read against.

Three measurements live here because they answer one question at three grains. Kernel alignment
asks whether two encoders place the same images near each other; the representational distances ask
whether they place the same scanner-plane categories near each other; the partial version asks what
is left of that agreement once the agreement with the raw pixels is taken out. A single number from
any of them is uninterpretable on its own, so every method returns its null or its ceiling beside
its value.

**A methods obligation the paper must carry, recorded here because no notes file ships.**
The published CKNNA numbers were computed with Huh et al.'s reference ``metrics.py``, which is
vendored in the WORKING repository and is deliberately not in this release: the release is CC BY
4.0 and carries this implementation instead. The two are not merely similar -- they agree to
**5.6e-17** -- and that measurement is the evidence that the substitution is sound. The methods
section must therefore state plainly that the numbers were produced with the reference
implementation while the released code reimplements it, and cite that agreement. Stating it is not
optional: a reader who runs this code and reproduces the table would otherwise have no way to know
the table did not come from this code.

**The CKA estimator is the debiased one, and that is forced rather than preferred.** The standard
estimator is inflated when the dimension is large relative to the number of images, which is the
regime here: 150 components against folds of a few hundred to a few thousand rows. On the check's
500-row subset the biased alignment of one pair reads 0.434 and the debiased value of the same pair
reads 0.175, so the biased form is not a slightly optimistic version of the debiased one and the
two cannot be quoted in the same column.

**Two release implementations of the same unbiased HSIC exist, and they are kept apart on purpose.**
``experiments/similarity.py`` builds its Gram from mean-centred features in float64 and evaluates
the estimator through ``trace(K L)``, which costs n^3; ``experiments/cknna.py`` builds its Gram with
no centring in **float32** and factorises every term of the estimator through row and column totals,
which costs n^2. Algebraically they are one estimator, and measured on real whitened components they
agree to 8e-17 once both Grams are built at the same precision. The float32 cast is worth 8e-10,
which is larger than the 1e-10 the equivalence checks hold floats to. So a port that quietly
promoted ``cknna``'s Gram to float64, which looks like removing a wart, would move every published
unbiased-CKA and CKNNA value by about a part in a billion and the check would report the move as a
failure of something else. :meth:`Similarity.debiased_cka` and :meth:`Similarity.unbiased_cka` are
therefore both present, each faithful to the file it came from, and the choice between them is a
choice of which published column a new number joins.

**A null here destroys the correspondence between two spaces and nothing else.** Permuting the rows
of one encoder's matrix leaves both geometries exactly as they were and breaks only which row of one
is paired with which row of the other. The tempting alternative, shuffling the features and
recomputing, destroys the geometry as well and answers a question nobody asked. The permuted floor
is a low bar on this cohort because a brain frame and a femur frame share almost nothing whatever
the encoder, which is why the within-cell null is the one that decides anything: it permutes only
inside a scanner-plane cell, so two encoders have to agree more than two arbitrary frames of the
same plane on the same machine already do.

**The folds of the alignment arm are sklearn's ``GroupKFold``, not the interleave in ``Probes``.**
Every probe number in this project comes from ``Probes.fold_assignment``, the deterministic
``unique[i::5]`` slice. The released geometry scripts do not use it: they call ``GroupKFold``, which
packs patients into folds by frame count and therefore produces different held-out sets. Both are
patient-grouped and both are defensible, and swapping one for the other here would change every
published CKA and mutual k-NN value for a reason that has nothing to do with the encoders. The fold
count is still the configured one.

**The cross-validated category distances are read, not recomputed, and the file is pinned by its
full md5.** Three files are called ``cv_distances.json`` and two of them carry different numbers;
``config.PINNED_INPUTS`` holds the one every published RSA number came from and
:func:`~representation_analysis.config.check_pinned` raises on anything else. The distance it
stores is the cross-validated inner product ``(mu_i^A - mu_j^A) . (mu_i^B - mu_j^B)`` over a
patient-disjoint halving, which is signed: a pair whose true distance is near zero comes out
negative about half the time, and that is the estimator working rather than failing. It is never
square-rooted, because the square root of an unbiased squared distance is biased again and does not
exist on the negative entries.

**The Spearman-Brown correction is applied per model and then averaged.** Correcting the average
instead gives 0.98304 where the published value is 0.98297. The gap is small and the published
number is the one the file carries, and the two are not the same quantity: ``2r / (1 + r)`` is
concave, so the mean of the corrected reliabilities and the correction of the mean reliability
differ by Jensen's inequality rather than by rounding.

**One number in the pinned file is easy to misquote, and this module reports both readings.** The
headline disjoint-patient agreement, 0.7763, is a mean over all 253 pairs of all 23 spaces, which
includes the six untrained networks and the downsampled images. The mean over the 120 pretrained
pairs alone is 0.8352. ``scratch_midl/d0_rsa_variants.py`` records 0.776 as quoted for the
pretrained pairs and unlocated; it is located, and it is a different pair set.
:meth:`Similarity.disjoint_patient_rsa` returns both so the pretrained reading cannot be taken off
the headline by accident.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Config, check_pinned
from .resampling import Interval, Resampler

RBF_SCALE = 0.2
"""Kernel bandwidth as a fraction of a set's own median pairwise distance, following Ciernik et al.

Each set's own median, not a cohort-wide one, so a set whose features are globally more spread does
not get a narrower effective kernel and a small subset is not compared through a different kernel
than a large one.
"""

CEILING_SPLITS = 20
"""Patient halvings averaged into a split-half ceiling.

Twenty, and it is a coincidence that ``Probes.jackknife_groups`` is also twenty: one is the number
of random halvings a reliability is averaged over and the other is the number of blocks a deletion
estimator removes one at a time. Reading this off the config would tie two unrelated quantities
together and the next change to either would move the other.
"""

NULL_DRAWS = 1000
"""Permutations behind a rank-correlation null. The released ``rsa_split`` value."""

CANONICAL_DISTANCES = "cv_distances.json"
DISTANCE_KINDS = ("cv", "plain_squared", "plain_euclidean")
"""The three distances the pinned file stores per model, by its own key names.

``cv`` is the cross-validated inner product and the only one of the three without the ``1/n_i +
1/n_j`` size bias; the two plain forms are kept because the printed 0.88 and 0.893 are on them.
"""

PIXEL_BASELINE = "downsampled_images"
UNTRAINED_PREFIX = "random_"
"""How the pinned file names the two baselines, which the group construction reads off the names."""

ALIGNMENT_MEASURES = ("linear_cka", "unbiased_cka", "debiased_cka")
"""The alignment arms run by default. ``rbf_cka`` is available and is not one of them, because the
bandwidth sweep that would justify a kernel choice was published and retracted by this project."""


@dataclass(frozen=True)
class Categories:
    """The scanner-plane categories kept, and which kind of distance each pair of them is.

    The split into S, P and B is the whole design of the R1 reading and it is unequal by
    construction: of the 136 distances between the paper's 17 categories, 16 hold the plane fixed
    and change the scanner, 40 hold the scanner fixed and change the plane, and 80 change both. A
    rank correlation over 16 entries is noisier than one over 40 whether or not the agreement
    differs, so a raw S value must never be put beside a raw P value without each being divided by
    its own reliability first.
    """

    names: tuple
    scanner: np.ndarray
    plane: np.ndarray
    code: np.ndarray
    keep: np.ndarray
    counts: tuple
    dropped: tuple
    catch_all_plane: int | None = None

    @property
    def order(self) -> np.ndarray:
        """The category codes in the order every distance vector is built in."""
        return np.unique(self.code[self.keep])

    @property
    def groups(self) -> dict:
        """Indices into the upper triangle, by what the pair's two categories differ in.

        The catch-all plane stays inside S. Dropping it would take S from sixteen distances to
        thirteen and the decision rule was fixed on the sixteen, so it is reported separately
        instead: a reader can see whether a verdict rests on the three distances between categories
        of a non-anatomical plane.
        """
        rows, columns = np.triu_indices(len(self.names), k=1)
        same_plane = self.plane[rows] == self.plane[columns]
        same_scanner = self.scanner[rows] == self.scanner[columns]
        catch_all = (self.plane == self.catch_all_plane if self.catch_all_plane is not None
                     else np.zeros(len(self.plane), dtype=bool))
        neither = ~catch_all[rows] & ~catch_all[columns]
        return {"S": np.flatnonzero(same_plane & ~same_scanner),
                "P": np.flatnonzero(same_scanner & ~same_plane),
                "B": np.flatnonzero(~same_plane & ~same_scanner),
                "S_excluding_the_catch_all_plane":
                    np.flatnonzero(same_plane & ~same_scanner & neither),
                "all": np.arange(len(rows))}


@dataclass(frozen=True)
class CategoryDistances:
    """One cohort's block of the pinned cross-validated distance file.

    Carries the full-sample distance vector per space, the twenty delete-a-group replicates of the
    same vectors, and each space's own split-half reliability. The replicates are what make an
    interval on any of these numbers possible without the embeddings: a statistic over the vectors
    is recomputed inside each deletion rather than differenced from finished intervals.
    """

    cohort: str
    path: str
    md5: str
    kind: str
    n_splits: int
    seed: int
    n_frames: int
    categories: tuple
    pretrained: tuple
    baselines: tuple
    rdm: dict
    replicates: tuple
    reliability: dict
    raw: dict

    @property
    def names(self) -> list:
        """Every space the file scored, pretrained and baseline, in one sorted order."""
        return sorted(self.rdm)

    @property
    def n_entries(self) -> int:
        return int(len(next(iter(self.rdm.values()))))

    def describe(self) -> dict:
        """What a result computed from this file has to record to be traceable back to it."""
        return {"canonical_input": self.path, "md5": self.md5, "distance": self.kind,
                "n_splits": self.n_splits, "seed": self.seed, "cohort": self.cohort,
                "n_frames": self.n_frames, "n_categories": len(self.categories),
                "n_entries": self.n_entries, "n_spaces": len(self.rdm),
                "n_replicates": len(self.replicates)}


class Similarity:
    """Kernel alignment with its nulls, category distances with their ceiling, and the partial RSA."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.probes = self.config.probes
        self.resampler = Resampler(groups=self.probes.jackknife_groups, seed=self.probes.seed,
                                   half_samples=self.probes.half_samples)

    # ---- Gram matrices ---------------------------------------------------------------------------

    @staticmethod
    def centre(gram: np.ndarray) -> np.ndarray:
        """Double-centre a Gram matrix."""
        means = gram.mean(axis=0, keepdims=True)
        return gram - means - means.T + gram.mean()

    @staticmethod
    def linear_gram(features: np.ndarray) -> np.ndarray:
        """The inner-product kernel of mean-centred features, in whatever dtype arrived."""
        centred = features - features.mean(axis=0)
        return centred @ centred.T

    @staticmethod
    def inner_product_gram(rows: np.ndarray) -> np.ndarray:
        """The kernel as ``experiments/cknna.py`` builds it: no centring, and float32.

        Neither is an oversight to tidy. The centring lives inside the unbiased estimator, which
        zeroes the diagonal and subtracts the row and column totals, so centring the features first
        is redundant rather than wrong. The float32 is the reference implementation's and is worth
        about 8e-10 on a CKA value, which is above the tolerance the equivalence checks use, so it
        is the one difference between this and :meth:`linear_gram` that can be measured.
        """
        features = np.asarray(rows, dtype=np.float32)
        return features @ features.T

    @staticmethod
    def rbf_gram(features: np.ndarray, scale: float = RBF_SCALE) -> np.ndarray:
        """A Gaussian kernel whose bandwidth comes from this set's own median squared distance.

        A degenerate set, one whose median distance is zero or not finite, returns the identity:
        every row is then its own only neighbour, which is the honest reading of a set with no
        spread rather than a division that would propagate a nan into every pair the set appears in.
        """
        squared = np.sum(features ** 2, axis=1)
        distances = np.maximum(squared[:, None] + squared[None, :] - 2 * features @ features.T, 0.0)
        median = np.median(distances[np.triu_indices_from(distances, k=1)])
        if not np.isfinite(median) or median <= 0:
            return np.eye(len(features))
        sigma = scale * np.sqrt(median)
        return np.exp(-distances / (2 * sigma ** 2))

    # ---- the two HSIC estimators -----------------------------------------------------------------

    @staticmethod
    def debiased_hsic(first: np.ndarray, second: np.ndarray) -> float:
        """Song et al.'s estimator as ``experiments/similarity.py`` writes it, through the trace.

        Returns nan below four rows rather than raising, because the sample-size check that uses it
        sweeps set sizes down to a handful and a nan propagates into a pair-vector that
        :meth:`consistency` already knows how to drop. The cost is n^3 and the form is kept because
        the shipped values were computed with it.
        """
        count = first.shape[0]
        if count < 4:
            return float("nan")
        left, right = first.copy(), second.copy()
        np.fill_diagonal(left, 0.0)
        np.fill_diagonal(right, 0.0)
        total_left, total_right = left.sum(), right.sum()
        return float((np.trace(left @ right)
                      + total_left * total_right / ((count - 1) * (count - 2))
                      - 2 * (left.sum(axis=0) @ right.sum(axis=0)) / (count - 2))
                     / (count * (count - 3)))

    @staticmethod
    def unbiased_hsic(left: np.ndarray, right: np.ndarray) -> float:
        """The same estimator as ``experiments/cknna.py`` writes it, factorised to n^2.

        Every term is a sum over all entries and such a sum factors through the row and column
        totals, ``sum_ij (K L)_ij = colsum(K) . rowsum(L)``, which removes the matrix product. No
        symmetry is assumed: the row and column totals are taken from opposite axes and the
        elementwise term transposes one argument, so the function is still correct on the
        non-symmetric masked kernels CKNNA builds. It raises below four rows because the estimator
        divides by ``m - 3`` and a caller handing it three rows has a bug rather than a small set.
        """
        count = left.shape[0]
        if count < 4:
            raise ValueError("the unbiased estimator divides by m - 3, so it needs at least 4 rows")
        a = np.array(left, dtype=np.float64, copy=True)
        b = np.array(right, dtype=np.float64, copy=True)
        np.fill_diagonal(a, 0.0)
        np.fill_diagonal(b, 0.0)
        elementwise = float(np.sum(a * b.T))
        totals = float(a.sum()) * float(b.sum()) / ((count - 1) * (count - 2))
        through = 2.0 * float(a.sum(axis=0) @ b.sum(axis=1)) / (count - 2)
        return (elementwise + totals - through) / (count * (count - 3))

    # ---- the alignment measures -------------------------------------------------------------------

    @staticmethod
    def unbiased_hsic_linear(X: np.ndarray, Y: np.ndarray) -> float:
        """HSIC_1 for linear kernels, computed directly from features in O(n d^2)."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        n = X.shape[0]
        if Y.shape[0] != n:
            raise ValueError(f"row mismatch: {n} against {Y.shape[0]}")
        if n < 4:
            return float("nan")
        cross = X.T @ Y
        kx = np.einsum("ij,ij->i", X, X)
        ky = np.einsum("ij,ij->i", Y, Y)
        ux = X.sum(axis=0)
        uy = Y.sum(axis=0)
        trace = float((cross ** 2).sum() - float(kx @ ky))
        sum_k = float(ux @ ux - kx.sum())
        sum_l = float(uy @ uy - ky.sum())
        row_k = X @ ux - kx
        row_l = Y @ uy - ky
        cross_rows = float(row_k @ row_l)
        return float((trace + (sum_k * sum_l) / ((n - 1) * (n - 2))
                      - (2.0 / (n - 2)) * cross_rows) / (n * (n - 3)))

    @staticmethod
    def debiased_cka_features(X: np.ndarray, Y: np.ndarray) -> float:
        """Debiased linear CKA evaluated from features in O(n d^2). Exact to 1e-16 with Gram-based CKA."""
        numerator = Similarity.unbiased_hsic_linear(X, Y)
        left = Similarity.unbiased_hsic_linear(X, X)
        right = Similarity.unbiased_hsic_linear(Y, Y)
        scale = np.sqrt(left * right)
        if not np.isfinite(scale) or scale <= 0:
            return float("nan")
        return float(numerator / scale)

    @staticmethod
    def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
        """Biased linear CKA, through the feature-space Gram products rather than n x n kernels.

        Identical value to the kernel form and it does not allocate a 12,058-square matrix per
        pair, which at sixteen encoders is the difference between a run and a swap. Reported because
        the published geometry row is on it, and read beside :meth:`debiased_cka` rather than
        instead of it: at 150 components against a few hundred rows the two are far apart.
        """
        a = np.atleast_2d(left) - np.atleast_2d(left).mean(axis=0)
        b = np.atleast_2d(right) - np.atleast_2d(right).mean(axis=0)
        cross = float(np.sum((a.T @ b) ** 2))
        norm_a = float(np.sum((a.T @ a) ** 2))
        norm_b = float(np.sum((b.T @ b) ** 2))
        if norm_a <= 0 or norm_b <= 0:
            return float("nan")
        return cross / np.sqrt(norm_a * norm_b)

    def _ratio(self, numerator: float, left_self: float, right_self: float) -> float:
        scale = np.sqrt(left_self * right_self)
        return float(numerator / scale) if np.isfinite(scale) and scale > 0 else float("nan")

    def debiased_cka(self, left: np.ndarray, right: np.ndarray, use_fast: bool = True) -> float:
        """Debiased linear CKA.

        If ``use_fast=True`` and inputs are feature matrices (cols << rows), computes through
        the exact O(n d^2) feature-space evaluation (Song et al. HSIC_1), matching the O(n^3)
        Gram-based calculation to 1e-16 relative precision while avoiding large Gram matrix allocations.
        Validated 5 Nov 2026.
        """
        if use_fast and left.ndim == 2 and right.ndim == 2 and left.shape[1] < left.shape[0]:
            return debiased_cka_features(left, right)
        first, second = self.linear_gram(left), self.linear_gram(right)
        return self._ratio(self.debiased_hsic(first, second),
                           self.debiased_hsic(first, first), self.debiased_hsic(second, second))

    def rbf_cka(self, left: np.ndarray, right: np.ndarray, scale: float = RBF_SCALE) -> float:
        """Debiased CKA on Gaussian kernels at each set's own bandwidth."""
        first, second = self.rbf_gram(left, scale), self.rbf_gram(right, scale)
        return self._ratio(self.debiased_hsic(first, second),
                           self.debiased_hsic(first, first), self.debiased_hsic(second, second))

    def unbiased_cka(self, left: np.ndarray, right: np.ndarray) -> float:
        """Unbiased CKA on uncentred float32 Grams, which is CKNNA's ``k = n-1`` limit.

        This is the arm a CKNNA value must be read against, and that is the reason it exists
        separately from :meth:`debiased_cka`: at the widest neighbourhood CKNNA is exactly this
        number, so a CKNNA sweep runs between two already published endpoints and a monotone curve
        across it is not evidence of anything.
        """
        first, second = self.inner_product_gram(left), self.inner_product_gram(right)
        return float(self.unbiased_hsic(first, second)
                     / np.sqrt(self.unbiased_hsic(first, first)
                               * self.unbiased_hsic(second, second)))

    def measure(self, name: str) -> Callable[[np.ndarray, np.ndarray], float]:
        table = {"linear_cka": self.linear_cka, "unbiased_cka": self.unbiased_cka,
                 "debiased_cka": self.debiased_cka, "rbf_cka": self.rbf_cka}
        if name not in table:
            raise KeyError("%r is not an alignment measure; one of %s" % (name, sorted(table)))
        return table[name]

    # ---- the splits and the two nulls --------------------------------------------------------------

    def patient_folds(self, patient: np.ndarray) -> list:
        """Held-out row indices per fold, from sklearn's ``GroupKFold`` over patients.

        Not ``Probes.fold_assignment``. The released geometry scripts hand ``GroupKFold`` a label
        array as well as the groups, and ``GroupKFold`` ignores it entirely: the split depends only
        on the patient labels and the fold count. Passing the labels was therefore never doing
        anything, which is why this takes only the patients, and the folds are unchanged.
        """
        from sklearn.model_selection import GroupKFold

        patient = np.asarray(patient)
        splitter = GroupKFold(self.probes.folds)
        blank = np.zeros((len(patient), 1))
        return [test for _, test in splitter.split(blank, groups=patient)]

    @staticmethod
    def within_cell_permutation(cell: np.ndarray, seed: int) -> np.ndarray:
        """A permutation that only ever swaps rows sharing a scanner-plane cell.

        The null that costs something. A global shuffle asks whether two encoders agree more than
        two unrelated images would, which is a low bar because a brain frame and a femur frame share
        almost nothing whatever the encoder. Restricting the swap to one cell asks whether they
        agree more than two arbitrary frames of the same plane on the same machine, which already
        share a layout, a depth setting and a field of view.

        A cell of size one cannot be permuted and keeps its own row, so a null measured on a subset
        full of singleton cells is partly no null at all; :meth:`unpermutable_share` is what makes
        that visible instead of silent.
        """
        rng = np.random.default_rng(seed)
        order = np.arange(len(cell))
        for value in np.unique(cell):
            rows = np.flatnonzero(cell == value)
            if len(rows) > 1:
                order[rows] = rows[rng.permutation(len(rows))]
        return order

    @staticmethod
    def unpermutable_share(cell: np.ndarray) -> float:
        """Share of rows alone in their cell, which the within-cell null cannot move."""
        _, counts = np.unique(cell, return_counts=True)
        singles = int(counts[counts == 1].sum())
        return float(singles / len(cell)) if len(cell) else float("nan")

    def encoder_alignment(self, spaces: dict, patient: np.ndarray, cell: np.ndarray,
                          measures: tuple = ALIGNMENT_MEASURES, folds: int | None = None,
                          seed: int | None = None) -> dict:
        """Every unordered pair's alignment and its two nulls, pooled over patient-grouped folds.

        Measured on held-out patients fold by fold rather than once on the whole cohort, because an
        n x n kernel at 12,058 rows is a gigabyte per encoder and because the folds are what the
        published values are pooled over. The permutation is drawn once per fold from a single
        generator seeded here, so the floors of two different measures within a fold share one
        permutation and the comparison between them is on the same destroyed correspondence; the
        within-cell order is rebuilt per fold from the same seed, since it is a property of that
        fold's cells rather than of the draw order.

        The nulls are applied to the LEFT matrix and the right is left alone, which matters only
        because CKNNA is not symmetric; for everything here it is, and keeping the released
        argument order means a later CKNNA arm slots in without re-deriving which side moved.
        """
        seed = self.probes.seed if seed is None else int(seed)
        patient, cell = np.asarray(patient), np.asarray(cell)
        names = sorted(spaces)
        pairs = list(itertools.combinations(names, 2))
        blocks = self.patient_folds(patient)
        if folds:
            blocks = blocks[:folds]

        collected: dict = {}
        shares = []
        rng = np.random.default_rng(seed)
        for rows in blocks:
            order = rng.permutation(len(rows))
            cell_order = self.within_cell_permutation(cell[rows], seed)
            shares.append(self.unpermutable_share(cell[rows]))
            for left, right in pairs:
                a, b = spaces[left][rows], spaces[right][rows]
                for name in measures:
                    call = self.measure(name)
                    for suffix, value in (("", call(a, b)),
                                          ("_permuted_floor", call(a[order], b)),
                                          ("_within_cell", call(a[cell_order], b))):
                        key = name + suffix
                        collected.setdefault(key, {}).setdefault((left, right), []).append(value)

        pooled = {key: {pair: float(np.mean(values)) for pair, values in table.items()}
                  for key, table in collected.items()}
        return {"folds": len(blocks), "n_pairs": len(pairs), "seed": seed,
                "encoders": names,
                "rows_alone_in_their_cell": float(np.mean(shares)) if shares else float("nan"),
                "means": {key: float(np.mean(list(table.values())))
                          for key, table in pooled.items()},
                "per_pair": {key: {"|".join(pair): value for pair, value in table.items()}
                             for key, table in pooled.items()}}

    @staticmethod
    def consistency(first: np.ndarray, second: np.ndarray) -> dict:
        """How far two pair-vectors agree, which is what "the pattern is preserved" means.

        Both correlations, because they answer different questions: Pearson is sensitive to the
        spacing of the similarities and Spearman only to their order, and a set can preserve the
        ranking of the pairs while compressing their range to nothing.
        """
        from scipy.stats import pearsonr, spearmanr

        usable = np.isfinite(first) & np.isfinite(second)
        if (usable.sum() < 5 or np.std(first[usable]) < 1e-12
                or np.std(second[usable]) < 1e-12):
            return {"n": int(usable.sum()), "pearson": float("nan"), "spearman": float("nan")}
        return {"n": int(usable.sum()),
                "pearson": float(pearsonr(first[usable], second[usable])[0]),
                "spearman": float(spearmanr(first[usable], second[usable])[0])}

    # ---- rank correlation ---------------------------------------------------------------------------

    @staticmethod
    def ranks(values: np.ndarray) -> np.ndarray:
        """Average-tied ranks, so a tie cannot be resolved by the order the array happens to be in."""
        values = np.asarray(values, dtype=np.float64)
        order = np.argsort(values, kind="stable")
        out = np.empty(len(values), dtype=np.float64)
        out[order] = np.arange(len(values), dtype=np.float64)
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        if (counts > 1).any():
            for position, count in enumerate(counts):
                if count > 1:
                    where = inverse == position
                    out[where] = out[where].mean()
        return out

    @staticmethod
    def pearson(first: np.ndarray, second: np.ndarray) -> float:
        a = np.asarray(first, dtype=np.float64)
        b = np.asarray(second, dtype=np.float64)
        a, b = a - a.mean(), b - b.mean()
        denominator = np.sqrt(float(a @ a) * float(b @ b))
        return float(a @ b / denominator) if denominator > 0 else float("nan")

    def spearman(self, first: np.ndarray, second: np.ndarray) -> float:
        """Spearman as a Pearson correlation of average-tied ranks, which is exact.

        Written out rather than taken from scipy because the permutation null reuses the ranks: a
        permutation of values permutes their ranks identically, so ranking once and permuting is the
        same number as re-ranking each draw, and re-ranking a thousand draws per group is the only
        expensive part of a measurement that is otherwise free.
        """
        if len(first) < 3:
            return float("nan")
        return self.pearson(self.ranks(first), self.ranks(second))

    def permutation_null(self, first: np.ndarray, second: np.ndarray, draws: int = NULL_DRAWS,
                         seed: int | None = None) -> dict:
        """Spearman after permuting one side's entries within the group being scored.

        Both models keep their own distances and only the pairing between them is destroyed, which
        is the same construction as the alignment floor. The 95th percentile rather than the mean is
        what a raw value has to clear, because the mean of a null is near zero by construction and
        says nothing about how far a correlation over sixteen entries can stray by chance.
        """
        seed = self.probes.seed if seed is None else int(seed)
        if len(first) < 3:
            return {"mean": float("nan"), "p95": float("nan"), "draws": 0}
        rng = np.random.default_rng(seed)
        a, b = self.ranks(first), self.ranks(second)
        values = np.empty(draws, dtype=np.float64)
        for draw in range(draws):
            values[draw] = self.pearson(a, b[rng.permutation(len(b))])
        return {"mean": float(values.mean()), "p95": float(np.percentile(values, 95)),
                "draws": int(draws)}

    # ---- categories and distances between them -------------------------------------------------------

    def category_cells(self, machine: np.ndarray, plane: np.ndarray, machine_names: list,
                       plane_names: list, min_cell: int | None = None,
                       catch_all_plane: str = "Other") -> Categories:
        """The scanner-plane categories with at least ``min_cell`` images, and the rows in them.

        The minimum is recorded rather than assumed because the ladder's RSA applied none and used
        eighteen categories including one of thirty-three images, where the paper's seventeen drop
        it. The two numbers are close and they are not the same measurement, so a result that does
        not state its minimum cannot be compared with either.
        """
        min_cell = self.probes.min_cell if min_cell is None else int(min_cell)
        code = np.asarray(machine).astype(np.int64) * 10 + np.asarray(plane).astype(np.int64)
        present, counts = np.unique(code, return_counts=True)
        kept = present[counts >= min_cell]
        label = (lambda value: "%s|%s" % (machine_names[value // 10], plane_names[value % 10]))
        return Categories(
            names=tuple(label(value) for value in kept),
            scanner=np.asarray([value // 10 for value in kept]),
            plane=np.asarray([value % 10 for value in kept]),
            code=code,
            keep=np.isin(code, kept),
            counts=tuple(int(count) for value, count in zip(present, counts)
                         if count >= min_cell),
            dropped=tuple((label(value), int(count)) for value, count in zip(present, counts)
                          if count < min_cell),
            catch_all_plane=(plane_names.index(catch_all_plane)
                             if catch_all_plane in plane_names else None))

    @staticmethod
    def centroid_distances(features: np.ndarray, code: np.ndarray,
                           order: np.ndarray) -> np.ndarray:
        """Upper triangle of the Euclidean distance matrix between category centroids.

        The construction behind the printed 0.88. It carries a positive bias of order ``1/n_i +
        1/n_j``: each centroid is noisy and the distance between two noisy means exceeds the
        distance between the true means. With categories running from 74 to 3,067 images that bias
        is a gradient rather than an offset and it lands hardest on the smallest cells, which is why
        the cross-validated distances in the pinned file exist at all.
        """
        points = np.stack([features[code == value].mean(axis=0) for value in order])
        difference = points[:, None, :] - points[None, :, :]
        distances = np.linalg.norm(difference, axis=2)
        rows, columns = np.triu_indices(len(points), k=1)
        return distances[rows, columns]

    @staticmethod
    def category_centroids(features: np.ndarray, cells: np.ndarray, categories: list,
                           rows: np.ndarray | None = None) -> np.ndarray:
        """Category means in the order ``categories`` gives, over ``rows`` only.

        Takes the categories as a list rather than reading them off the data, so a deletion that
        empties a category produces a nan in a known position instead of silently shortening the
        distance vector and making two replicates different lengths.
        """
        cells = np.asarray(cells)
        rows = np.arange(len(cells)) if rows is None else np.asarray(rows)
        return np.stack([features[rows[cells[rows] == name]].mean(0) for name in categories])

    @staticmethod
    def rdm_upper(centroids: np.ndarray) -> np.ndarray:
        """Upper triangle of the one-minus-cosine matrix between mean-centred centroids.

        The distance behind the 0.904 variant, and it is not a rounding of the 0.88: that one is
        Euclidean with a Spearman correlation and this is cosine after re-centring with a Pearson
        correlation, so the two differ in both of the three choices an RSA number is made of.
        Centring the centroids first is what makes the cosine a correlation between categories
        rather than an angle from an arbitrary origin.
        """
        centred = np.asarray(centroids, dtype=np.float64)
        centred = centred - centred.mean(0, keepdims=True)
        unit = centred / np.clip(np.linalg.norm(centred, axis=1, keepdims=True), 1e-9, None)
        return (1.0 - unit @ unit.T)[np.triu_indices(len(centroids), k=1)]

    # ---- the split-half ceiling -----------------------------------------------------------------------

    @staticmethod
    def patient_halves(code: np.ndarray, patient: np.ndarray, order: np.ndarray,
                       rng: np.random.Generator) -> tuple:
        """Two disjoint halves of the patients of every category, split independently per category.

        Per category rather than one global patient split. The quantity wanted is the sampling noise
        of each centroid, and a global split can leave a small category empty on one side, at which
        point every distance involving it disappears from the vector rather than becoming noisy.
        That turns a reliability into an average over a different set of distances per draw.
        """
        left = np.zeros(len(code), dtype=bool)
        right = np.zeros(len(code), dtype=bool)
        for value in order:
            inside = code == value
            people = rng.permutation(np.unique(patient[inside]))
            chosen = inside & np.isin(patient, people[: max(1, len(people) // 2)])
            left |= chosen
            right |= inside & ~chosen
        return left, right

    @staticmethod
    def spearman_brown(reliability: float) -> float:
        """A half-data reliability extrapolated to the full sample, ``2r / (1 + r)``.

        Applied per model and only then averaged. The function is concave, so the mean of the
        corrected values and the correction of the mean are different numbers: on the pinned file
        they are 0.98297 and 0.98304, and the first is the published one.
        """
        reliability = float(reliability)
        if not np.isfinite(reliability) or reliability <= -1.0:
            return float("nan")
        return 2.0 * reliability / (1.0 + reliability)

    def split_half_ceiling(self, features: np.ndarray, code: np.ndarray, patient: np.ndarray,
                           order: np.ndarray, groups: dict, splits: int = CEILING_SPLITS,
                           seed: int | None = None) -> dict:
        """How far one model reproduces its own distances from a different half of its patients.

        The ceiling a raw agreement is read against: two models cannot agree about the scanner
        distances more than one model agrees with itself, and a group of sixteen entries is
        reproduced less reliably than one of forty for reasons that have nothing to do with the
        encoders. Both scales are returned per group, the measured half-data reliability and its
        Spearman-Brown extrapolation, because an agreement computed on all the patients belongs over
        the extrapolated one while a half-sample agreement belongs over the measured one, and
        dividing by the wrong one of the two moves a share by a couple of points.
        """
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
                collected[name].append(self.spearman(first[index], second[index]))
        half = {name: float(np.nanmean(values)) if values else float("nan")
                for name, values in collected.items()}
        return {"splits": int(splits), "seed": int(seed), "half_data": half,
                "spearman_brown": {name: self.spearman_brown(value)
                                   for name, value in half.items()}}

    # ---- the pinned cross-validated distances -----------------------------------------------------------

    def load_category_distances(self, path: Path | str | None = None,
                                cohort: str = "fetal_planes",
                                kind: str = "cv") -> CategoryDistances:
        """Read one cohort's distance vectors out of the pinned canonical file.

        The md5 is checked on the whole file before anything is read. Three files carry this name
        and two of them hold different numbers, so a prefix match would be a statement about eight
        characters where the point of pinning an input is that it is exactly the file the published
        numbers came from.
        """
        if kind not in DISTANCE_KINDS:
            raise ValueError("distance must be one of %s, not %r" % (list(DISTANCE_KINDS), kind))
        if path is not None:
            resolved_path = Path(path)
        else:
            candidates = [
                self.config.paths.data / "metadata" / "derived" / CANONICAL_DISTANCES,
                self.config.paths.data / "metadata" / "canonical" / CANONICAL_DISTANCES,
                self.config.paths.data / "canonical" / CANONICAL_DISTANCES,
                self.config.paths.data / "derived" / CANONICAL_DISTANCES,
            ]
            resolved_path = next((c for c in candidates if c.exists()), candidates[0])
        path = resolved_path
        digest = check_pinned(path)
        payload = json.loads(Path(path).read_text())
        if cohort not in payload["cohorts"]:
            raise KeyError("%s holds %s, not %r"
                           % (path, sorted(payload["cohorts"]), cohort))
        block = payload["cohorts"][cohort]
        vector = (lambda table: {name: np.asarray(values, dtype=np.float64)
                                 for name, values in table.items()})
        return CategoryDistances(
            cohort=cohort, path=str(path), md5=digest, kind=kind,
            n_splits=int(payload["n_splits"]), seed=int(payload["seed"]),
            n_frames=int(block["n_frames"]),
            categories=tuple(block["categories"]),
            pretrained=tuple(sorted(block["pretrained"])),
            baselines=tuple(sorted(block["baselines"])),
            rdm=vector(block["distances"][kind]),
            replicates=tuple(vector(group[kind]) for group in block["jackknife"]["groups"]),
            reliability={name: float(cell["half_data_reliability"])
                         for name, cell in block.get("ceiling", {}).items()},
            raw=block)

    # ---- agreement between distance vectors ---------------------------------------------------------------

    def rdm_agreement(self, rdm: dict, pairs: list, correlation: str = "pearson") -> dict:
        """One correlation per unordered pair of spaces, on the entries both vectors carry."""
        if correlation not in ("pearson", "spearman"):
            raise ValueError("correlation must be 'pearson' or 'spearman', not %r" % correlation)
        call = self.pearson if correlation == "pearson" else self.spearman
        return {pair: call(rdm[pair[0]], rdm[pair[1]]) for pair in pairs}

    @staticmethod
    def architecture(name: str) -> str:
        """The architecture an untrained network's name encodes, as ``random_<arch>_s<seed>``.

        Three seeds of one architecture resemble each other for reasons that have nothing to do with
        anatomy, so the same-architecture and cross-architecture pairs are never pooled into one
        floor. Read off the name because the pinned file carries no architecture field, and a
        mis-split here would raise the floor the pretrained agreement is judged against.
        """
        parts = str(name).split("_")
        return parts[1] if len(parts) >= 3 and parts[0] == UNTRAINED_PREFIX.rstrip("_") else "other"

    def pair_groups(self, distances: CategoryDistances) -> dict:
        """The named pair sets every floor and every group mean is taken over."""
        pretrained = list(distances.pretrained)
        pixels = [name for name in distances.baselines if name.startswith(PIXEL_BASELINE)]
        untrained = [name for name in distances.baselines
                     if name.startswith(UNTRAINED_PREFIX)]
        combinations = list(itertools.combinations(untrained, 2))
        return {
            "pretrained_pairs": list(itertools.combinations(pretrained, 2)),
            "pretrained_vs_downsampled": [(a, b) for a in pretrained for b in pixels],
            "pretrained_vs_random_networks": [(a, b) for a in pretrained for b in untrained],
            "among_random_networks_all_pairs": combinations,
            "among_random_networks_same_architecture":
                [(a, b) for a, b in combinations
                 if self.architecture(a) == self.architecture(b)],
            "among_random_networks_cross_architecture":
                [(a, b) for a, b in combinations
                 if self.architecture(a) != self.architecture(b)],
            "downsampled_vs_random_networks": [(a, b) for a in pixels for b in untrained],
        }

    def group_mean(self, rdm: dict, pairs: list, correlation: str = "pearson") -> float:
        """The mean agreement over one pair set, dropping the pairs whose value is not finite.

        Dropping rather than propagating a nan, because a deletion can empty a category and leave
        one model's vector with a nan entry, and a single such pair would otherwise take the whole
        group mean and every jackknife replicate built on it to nan.
        """
        values = [value for value in self.rdm_agreement(rdm, pairs, correlation).values()
                  if np.isfinite(value)]
        return float(np.mean(values)) if values else float("nan")

    def group_means(self, rdm: dict, groups: dict, correlation: str = "pearson") -> dict:
        return {name: self.group_mean(rdm, pairs, correlation)
                for name, pairs in groups.items()}

    def cross_validated_rsa(self, distances: CategoryDistances) -> dict:
        """The full-cohort agreement between the pinned distance vectors, with its floors.

        Both correlations are reported because the published values differ in which was used and in
        nothing else: 0.8635 is Pearson and 0.8646 is Spearman on the same vectors. The floors below
        are the pretrained agreement's context and the cross-architecture untrained pairs are the
        fair one of them; the same-architecture pairs sit at 0.98 because two seeds of one
        architecture share an initialisation family, and pooling them into the floor would raise it
        to something the pretrained encoders are then measured against unfairly.
        """
        groups = self.pair_groups(distances)
        pearson = self.rdm_agreement(distances.rdm, groups["pretrained_pairs"], "pearson")
        values = np.array(list(pearson.values()), dtype=np.float64)
        return {"n_pairs": len(pearson),
                "mean_pearson": float(np.mean(values)),
                "mean_spearman": self.group_means(distances.rdm, groups,
                                                  "spearman")["pretrained_pairs"],
                "min": float(values.min()), "max": float(values.max()),
                "per_pair": {"|".join(pair): value for pair, value in pearson.items()},
                "floors": self.group_means(distances.rdm, groups),
                "n_pairs_per_group": {name: len(pairs) for name, pairs in groups.items()}}

    def corrected_ceiling(self, distances: CategoryDistances,
                          names: list | None = None) -> dict:
        """The pinned per-model split-half reliabilities, measured and Spearman-Brown corrected.

        Over the pretrained encoders by default, because that is the set the published 0.9667 and
        0.9830 are means over. The mean over all 23 spaces is 0.9573, and the two are easy to
        confuse because the disjoint-patient block of the same file DOES pool all 23 for its own
        ceiling of 0.9516. Different blocks of one file average over different sets, so the set is
        named here rather than inferred from what happens to be loaded.
        """
        names = list(distances.pretrained) if names is None else list(names)
        measured = {name: distances.reliability[name] for name in names
                    if name in distances.reliability}
        corrected = {name: self.spearman_brown(value) for name, value in measured.items()}
        return {"n_models": len(measured),
                "half_data": float(np.mean(list(measured.values()))) if measured
                else float("nan"),
                "spearman_brown": float(np.mean(list(corrected.values()))) if corrected
                else float("nan"),
                "per_model_half_data": measured,
                "per_model_spearman_brown": corrected}

    def disjoint_patient_rsa(self, distances: CategoryDistances) -> dict:
        """The disjoint-patient agreement block, recomputed from the per-pair table it pools.

        The headline is a mean over every pair of every space the file scored, which on FETAL PLANES
        is 253 pairs including the untrained networks and the downsampled images, and its ceiling is
        a mean over all 23 per-model values. The pretrained-only mean is a different and much higher
        number, 0.8352 against 0.7763, and both are returned here because the lower one has already
        been quoted once as if it were the pretrained agreement.

        Recomputed from the stored tables rather than read off the stored summary, because that is
        the one error this port can actually catch: a pooled mean taken over the wrong pair set
        looks exactly like a correct number.
        """
        block = distances.raw["d4"]["disjoint_patient_agreement"]
        per_pair = block["per_pair_disjoint"]
        per_model = block["per_model_ceiling"]

        def pooled(keys: list) -> float:
            values = [per_pair[key] for key in keys if key in per_pair and
                      np.isfinite(per_pair[key])]
            return float(np.mean(values)) if values else float("nan")

        def named(pair: tuple) -> str:
            forward = "|".join(pair)
            return forward if forward in per_pair else "|".join(reversed(pair))

        pretrained_pairs = [named(pair) for pair in
                            itertools.combinations(distances.pretrained, 2)]
        cross = pooled(sorted(per_pair))
        ceiling = float(np.mean(list(per_model.values())))
        return {"n_outer_halvings": int(block["n_outer_halvings"]),
                "n_inner_splits": int(block["n_inner_splits"]),
                "n_pairs_all_spaces": len(per_pair),
                "cross_model_all_spaces": cross,
                "cross_model_pretrained_pairs": pooled(pretrained_pairs),
                "n_pairs_pretrained": len(pretrained_pairs),
                "cross_model_same_half": float(block["cross_model_same_half"]),
                "within_model_ceiling_all_spaces": ceiling,
                "within_model_ceiling_pretrained":
                    float(np.mean([per_model[name] for name in distances.pretrained
                                   if name in per_model])),
                "ratio_cross_over_within": cross / ceiling if ceiling else float("nan")}

    def over_patient_groups(self, distances: CategoryDistances,
                            statistic: Callable[[dict], float]) -> Interval:
        """A delete-a-group jackknife interval on any statistic of the distance vectors.

        The twenty replicates in the pinned file are the distance vectors recomputed with one
        patient group deleted, so a statistic over them is a genuine jackknife rather than a
        sensitivity check: everything inside the draw moves, including the normalisation and the
        regressor of the partial arm, instead of being held at its full-sample value.
        """
        full = float(statistic(distances.rdm))
        replicates = [float(statistic(replicate)) for replicate in distances.replicates]
        return self.resampler.jackknife(full, replicates)

    # ---- the partial RSA ------------------------------------------------------------------------------------

    @staticmethod
    def residualise(vector: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """What is left of one distance vector once the other is regressed out of it, with intercept.

        The intercept is not optional: without it the fit is forced through the origin and the
        residual still carries the difference in level between the two vectors, so the "partial"
        correlation would be partly a correlation of means. With it, the correlation of two
        residuals against a common regressor is exactly the partial correlation, which is what makes
        this checkable against a closed form rather than only against itself.
        """
        reference = np.asarray(reference, dtype=np.float64)
        vector = np.asarray(vector, dtype=np.float64)
        design = np.column_stack([np.ones(len(reference)), reference])
        coefficients, *_ = np.linalg.lstsq(design, vector, rcond=None)
        return vector - design @ coefficients

    def partial_rsa(self, distances: CategoryDistances, pixel: str = PIXEL_BASELINE) -> dict:
        """Agreement before and after the pixel distances are regressed out, by group.

        Removing the pixel vector removes a regressor that is itself estimated, and the untrained
        networks sit closer to the pixels than the pretrained encoders do, so the residualisation is
        not equally costly for the three groups. That is the reason to read each group against its
        own reliability rather than against the pretrained one, and the reason the raw and partial
        arms are returned together rather than the partial one alone.

        **The partial arm has no ceiling and its share is nan.** A within-model ceiling is the
        correlation between two half-sample distance vectors of one model, and the pinned file stores
        that correlation rather than the two vectors it came from, so there is nothing left to
        residualise. Reporting the raw arm's ceiling as the partial arm's would overstate every
        partial share, since the residual of a noisy vector is noisier than the vector.
        """
        if pixel not in distances.rdm:
            raise KeyError("%r is not in %s; the partial arm needs the pixel distances"
                           % (pixel, distances.path))
        groups = self.pair_groups(distances)
        wanted = ("pretrained_pairs", "among_random_networks_cross_architecture",
                  "among_random_networks_same_architecture")
        members = {"pretrained_pairs": list(distances.pretrained),
                   "among_random_networks_cross_architecture":
                       [name for name in distances.baselines
                        if name.startswith(UNTRAINED_PREFIX)],
                   "among_random_networks_same_architecture":
                       [name for name in distances.baselines
                        if name.startswith(UNTRAINED_PREFIX)]}

        def arm(rdm: dict, with_ceiling: bool) -> dict:
            out = {}
            for key in wanted:
                values = [value for value in
                          self.rdm_agreement(rdm, groups[key]).values() if np.isfinite(value)]
                agreement = float(np.mean(values)) if values else float("nan")
                ceiling = float("nan")
                if with_ceiling:
                    ceiling = self.corrected_ceiling(distances, members[key])["half_data"]
                out[key] = {"agreement": agreement, "own_ceiling": ceiling,
                            "share_of_own_ceiling": (agreement / ceiling
                                                     if np.isfinite(ceiling) and ceiling
                                                     else float("nan")),
                            "n_pairs": len(groups[key]),
                            "n_models_in_ceiling": len(members[key])}
            for other in wanted[1:]:
                out["pretrained_minus_%s" % other] = (out["pretrained_pairs"]["agreement"]
                                                      - out[other]["agreement"])
                out["pretrained_minus_%s_share" % other] = (
                    out["pretrained_pairs"]["share_of_own_ceiling"]
                    - out[other]["share_of_own_ceiling"])
            return out

        def residual_of(rdm: dict) -> dict:
            reference = rdm[pixel]
            return {name: self.residualise(vector, reference) for name, vector in rdm.items()}

        intervals = {}
        for key in wanted:
            for scale, which in (("raw", False), ("partial", True)):
                def statistic(rdm: dict, key=key, which=which) -> float:
                    table = residual_of(rdm) if which else rdm
                    values = [value for value in
                              self.rdm_agreement(table, groups[key]).values()
                              if np.isfinite(value)]
                    return float(np.mean(values)) if values else float("nan")

                intervals["%s|%s|agreement" % (scale, key)] = self.over_patient_groups(
                    distances, statistic).as_dict()

        return {"pixel_regressor": pixel,
                "raw": arm(distances.rdm, True),
                "partial": arm(residual_of(distances.rdm), False),
                "partial_ceiling_unavailable":
                    "the pinned file stores each model's split-half reliability, not the two "
                    "half-sample vectors it was computed from, so the residualised ceiling cannot "
                    "be formed and every partial share is nan",
                "intervals": intervals}


debiased_cka_features = Similarity.debiased_cka_features
unbiased_hsic_linear = Similarity.unbiased_hsic_linear

