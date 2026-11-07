# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Model stitching, and what survives it: labels, or geometry.

Stitching asks whether two encoders hold the same representation up to a linear change of
coordinates (Bansal, Nakkiran and Barak, NeurIPS 2021). Fit a ridge map from the source's space
into the target's, push the source through it, and read the result with the target's OWN probe,
which has never seen the source. If the accuracy holds at the target's own level, everything that
probe needs is present in the source and a linear map reaches it.

Three measurements live here and they answer three different questions, so they are kept apart
even though they share the map:

:meth:`Stitching.matrix`     every ordered pair's stitched plane accuracy, with its references
:meth:`Stitching.score_pair` the same map read by a plane, scanner and operator probe in turn
:meth:`Stitching.geometry`   whether the mapped rows land near the target's rows, not just in
                             the right class

**Retention is target-normalised throughout.** Stitched accuracy over the TARGET's own accuracy.
The two normalisations disagree about the size of the directional asymmetry, 0.95/0.80 by target
against 0.88/0.85 by source, so a claim that mixes them describes neither convention. The
convention is written into the output rather than left to the reader.

**The plain retention and the chance-corrected retention are different numbers and the paper
prints both.** 0.88 is the plain mean ratio over the ordered pairs; 0.85 is the chance-corrected
one. :class:`PairScore` exposes them as two properties for that reason and
:meth:`Stitching.summarise` reports them under two keys. Reading the printed 0.88 off the
corrected field is a mistake that has been made here before, and it is quiet: 0.85 also rounds to
a plausible-looking two-digit number and nothing downstream complains.

**The mean is over pairs, not a ratio of means.** ``mean(stitched) / mean(own)`` gives 0.956 and
0.951 for the scanner and the plane and matches nothing the paper prints. Every retention here is
the mean of the per-pair ratios.

**Intervals are delete-one-model jackknives, not bootstraps over pairs.** Sixteen models make 240
ordered pairs and each model sits in 30 of them, so resampling pairs treats dependent observations
as independent and reports a spread about a third too narrow. The released
``property_stitch.bootstrap_mean`` did resample pairs; this module routes the interval through
:class:`~representation_analysis.resampling.Resampler` over deleted models instead, which is the
estimator the printed interval comes from.

**Why the space is built here and not by** ``ReleaseSpace``. The released stitching space is
``StandardScaler`` followed by ``PCA(whiten=True, random_state=0)`` at sklearn's default solver,
and at every shape in this audit that default is the RANDOMIZED solver. ``ReleaseSpace`` takes an
exact ``numpy.linalg.svd``. The two agree to 1e-13 on the leading components and diverge by order
one on the trailing ones: on a 500-frame, 512-dimension block the 149th whitened component differs
by 2.65 between the two routes, because its eigenvalue is 2e-4 and four power iterations do not
resolve it. ``ReleaseSpace.whitened`` also carries ``sqrt(n)`` where sklearn carries
``sqrt(n - 1)``, and neither a ridge at a fixed alpha nor a logistic probe at a fixed C is
invariant to that rescaling. So a space from the frozen base would not reproduce a single
published retention, and :meth:`Stitching.reduced` reproduces the release instead. Adding the
randomized path to ``ReleaseSpace`` is a base change and belongs to the lead.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ...config import Config, Probes
from ...measures import Interval, Resampler


ALPHAS = (0.1, 1.0, 10.0, 100.0)
"""The ridge grid for the matrix and the geometry, selected per fold and per pair.

Recorded in the output rather than assumed, because a map that lands on the edge of the grid is a
map whose regularisation was chosen by the grid rather than by the data.
"""

MAP_ALPHA = 1.0
"""The property stitch's ridge, FIXED rather than selected.

The four properties have to be read off one map to be comparable, and a selected alpha would be
chosen against one of them. The matrix and the geometry select from :data:`ALPHAS` because they
score a single readout and nothing is privileged by the choice.
"""

PROBE_MAX_ITER = 300
"""The stitching plane probe's iteration cap.

Deliberately not ``Config.probes.max_iter``, which is 2000. The released stitching probe stops at
300 and a probe that stops elsewhere is a different probe: the retention matrix and the geometry
row were computed at this cap, while the property stitch uses the configured 2000 through the
grouped probe. Raising this to match the configuration would move all 240 pairs.
"""

TEST_FRACTION = 0.3
"""The property stitch's held-out share of PATIENTS, not of frames."""

NEIGHBOURS = 10
CHUNK = 512
"""Queries per distance block. The full matrix is 1.2 GB per model at the cohort's size and only
the k smallest entries of each row are wanted, so the distances are built a block at a time."""

GROUPED_BY = ("architecture", "objective", "domain")
"""The three ways the paper splits the pairs. Each names a field on the encoder record."""


# --------------------------------------------------------------------------------------------- #
# the pieces a map is made of
# --------------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Fold:
    """One patient-grouped split. Train and test share no patient."""

    index: int
    train: np.ndarray
    test: np.ndarray


@dataclass
class RidgeMap:
    """A linear map from one whitened space into another, fitted without ever seeing a label."""

    alpha: float
    model: object

    @classmethod
    def fit(cls, source: np.ndarray, target: np.ndarray,
            alphas: Sequence[float] = ALPHAS) -> RidgeMap:
        from sklearn.linear_model import RidgeCV

        model = RidgeCV(alphas=list(alphas)).fit(source, target)
        return cls(float(model.alpha_), model)

    @classmethod
    def at(cls, source: np.ndarray, target: np.ndarray, alpha: float = MAP_ALPHA) -> RidgeMap:
        """A map at a stated alpha, for the readouts that must share one map."""
        from sklearn.linear_model import Ridge

        return cls(float(alpha), Ridge(alpha=alpha).fit(source, target))

    def apply(self, source: np.ndarray) -> np.ndarray:
        return self.model.predict(source)

    def reconstruction(self, source: np.ndarray, target: np.ndarray) -> float:
        """R-squared of the map on rows it was not fitted on.

        Against the held-out target's own mean, not the training mean: the question is how much of
        what the target does on these rows the map accounts for, and centring on the training mean
        would charge the map for the shift between the two folds.
        """
        predicted = self.apply(source)
        residual = ((target - predicted) ** 2).sum()
        total = ((target - target.mean(axis=0)) ** 2).sum()
        return float(1.0 - residual / total) if total > 0 else float("nan")


@dataclass(frozen=True)
class Property:
    """One readout: its labels, the rows it exists on, and what chance means for it.

    ``valid`` is not a convenience. The sub-plane exists only for brain frames and the operator is
    only an operator for the three named ones, the fourth level being an unlabelled bucket that
    spans every machine. Scoring a property where it is undefined measures the undefined rows and
    reads as a weak result rather than as a mistake.
    """

    name: str
    labels: np.ndarray
    valid: np.ndarray

    @property
    def levels(self) -> int:
        return int(len(np.unique(self.labels[self.valid])))

    @property
    def balanced_chance(self) -> float:
        return 1.0 / self.levels

    @property
    def majority(self) -> float:
        counts = np.bincount(self.labels[self.valid].astype(int))
        return float(counts.max() / counts.sum())

    def describe(self) -> dict:
        return {"levels": self.levels, "n_rows": int(self.valid.sum()),
                "balanced_chance": self.balanced_chance, "majority": self.majority}


WIDTH = Probes().width
"""The shared-space width, at module level as well as on :class:`~config.Probes`.

Seven scripts read ``stitching.WIDTH`` as an argparse default: ``run_rsa``, ``run_cka``,
``run_pixel_convergence``, ``run_crop_retention``, ``run_stitch_matrix`` and friends. The port
moved the constant onto ``Probes`` and dropped the module-level name, so all seven died at
ARGUMENT PARSING, before their first line of work, with an AttributeError on a module. Five of
them are Part 1 experiments that the work order lists as done.

It is defined from ``Probes().width`` rather than restated as ``150``, so the two cannot drift.
A second literal would be a second thing to keep in step."""


def prepare(features, width: int | None = None):
    """Standardise and reduce, at module level, for the scripts that call it that way.

    ``run_rsa_pixels`` and ``run_property_stitch`` import ``prepare`` from this module. The port
    made it a method of :class:`Stitching`, which needs an instance, so both failed at IMPORT.
    This delegates rather than reimplementing: the method is the definition and this is the name
    the scripts use for it.
    """
    return Stitching().prepare(features, width)


@dataclass(frozen=True)
class PairScore:
    """One directed map, read for one property, with both normalisations kept apart."""

    giver: str
    receiver: str
    prop: str
    n_eval: int
    own: float
    stitched: float
    permuted_floor: float
    chance: float

    @property
    def retention(self) -> float:
        """The PLAIN ratio. The paper's 0.88 for the plane is the mean of this over the pairs."""
        return self.stitched / self.own if self.own else float("nan")

    @property
    def corrected_retention(self) -> float:
        """``(stitched - chance) / (own - chance)``: the floor and the headroom removed together.

        A different quantity from :attr:`retention`, not a tidier spelling of it. The plane's mean
        is 0.85 here against 0.88 plain, and the scanner's is 0.95, so the two normalisations are
        what make the scanner and the plane comparable at all: the scanner's majority baseline is
        0.486 against the plane's 0.340 and a raw 0.6 does not mean the same thing for each.
        """
        headroom = self.own - self.chance
        return (self.stitched - self.chance) / headroom if headroom > 1e-9 else float("nan")

    def as_dict(self) -> dict:
        return {"giver": self.giver, "receiver": self.receiver, "property": self.prop,
                "n_eval": self.n_eval, "own": self.own, "stitched": self.stitched,
                "permuted_floor": self.permuted_floor, "chance": self.chance,
                "retention": self.retention, "corrected_retention": self.corrected_retention}


@dataclass
class StitchMatrix:
    """Out-of-fold stitched plane accuracy for every ordered pair, with its references."""

    encoders: list
    stitched: dict
    self_accuracy: dict
    permuted_floor: dict
    alphas: dict
    n: int
    width: int
    classes: int
    majority: float

    def retention(self, source: str, target: str) -> float:
        own = self.self_accuracy[target]
        return float(self.stitched[source][target] / own) if own > 0 else float("nan")

    def ordered_pairs(self) -> list:
        return [(a, b) for a in self.encoders for b in self.encoders if a != b]

    def retentions(self) -> dict:
        return {pair: self.retention(*pair) for pair in self.ordered_pairs()}

    def rank_by_own_accuracy(self) -> list:
        """Models by their own plane accuracy, best first, which is panel (a)'s row order."""
        return sorted(self.encoders, key=lambda name: -self.self_accuracy[name])

    def directional_means(self) -> dict:
        """Retention into a less accurate target, and into a more accurate one.

        Which direction a pair is in is a statement about THAT pair, so it is decided by the two
        own-accuracies rather than by splitting the models at a global median. The two numbers are
        0.94 and 0.83, and under the source normalisation they would be 0.88 and 0.85, which is
        why the convention travels with them.
        """
        downward, upward = [], []
        for (source, target), value in self.retentions().items():
            if np.isnan(value):
                continue
            bucket = downward if self.self_accuracy[source] > self.self_accuracy[target] else upward
            bucket.append(value)
        return {"more_into_less_accurate": float(np.mean(downward)),
                "less_into_more_accurate": float(np.mean(upward)),
                "n_more_into_less": len(downward), "n_less_into_more": len(upward)}

    def above_one(self) -> dict:
        """Pairs where the stitch beats the target's own probe, and the extremes."""
        values = [v for v in self.retentions().values() if not np.isnan(v)]
        return {"pairs_above_one": int(sum(1 for v in values if v > 1.0)),
                "max_retention": float(max(values)), "min_retention": float(min(values))}

    def summary(self) -> dict:
        values = [v for v in self.retentions().values() if not np.isnan(v)]
        offdiagonal = [self.stitched[a][b] for a, b in self.ordered_pairs()]
        out = {"mean_self": float(np.mean(list(self.self_accuracy.values()))),
               "mean_stitched_offdiagonal": float(np.mean(offdiagonal)),
               "min_stitched_offdiagonal": float(np.min(offdiagonal)),
               "mean_permuted_floor": float(np.mean(list(self.permuted_floor.values()))),
               "mean_retention": float(np.mean(values)),
               "retention_normalisation": "target: stitched / target's own accuracy",
               "pairs_within_0.05_of_target_self": int(sum(
                   1 for a, b in self.ordered_pairs()
                   if self.self_accuracy[b] - self.stitched[a][b] <= 0.05)),
               "n_offdiagonal_pairs": len(offdiagonal)}
        out.update(self.directional_means())
        out.update(self.above_one())
        return out

    def as_json(self) -> dict:
        return {"encoders": self.encoders, "n": self.n, "pca_dim": self.width,
                "metric": "balanced accuracy of the plane, source in rows, target in columns",
                "majority_baseline": self.majority, "chance_balanced": 1.0 / self.classes,
                "stitched": self.stitched, "self": self.self_accuracy,
                "permuted_floor": self.permuted_floor, "ridge_alpha_selected": self.alphas,
                "rank_by_own_plane_accuracy": self.rank_by_own_accuracy(),
                "summary": self.summary()}


# --------------------------------------------------------------------------------------------- #
# the stage
# --------------------------------------------------------------------------------------------- #


class Stitching:
    """The retention matrix, the per-property stitch and the geometry after the map."""

    def __init__(self, config: Config | None = None, width: int | None = None):
        self.config = config or Config()
        self.probes = self.config.probes
        self.width = self.probes.width if width is None else width

    # ---- the shared space ------------------------------------------------------------------------

    def load_spaces(self, cache, encoders: Iterable[str], keep: np.ndarray,
                    width: int | None = None, whiten: bool = True,
                    announce: bool = True) -> dict:
        """Each encoder's kept rows, reduced to ``width`` components in THIS module's space.

        Here rather than on :class:`~representation_analysis.data.FrameSource` or
        :class:`~representation_analysis.space.ReleaseSpace` because the space is the thing that
        has to be right, and the two are not interchangeable: ``ReleaseSpace`` takes an exact
        ``numpy.linalg.svd`` while every published retention came from sklearn's default, which is
        the randomized solver at every shape in this audit. The divergence is order one on the
        trailing components and the whitening differs by ``sqrt(n)`` against ``sqrt(n - 1)``, so a
        caller that wanted the published numbers and reached for ``ReleaseSpace`` would get a
        plausible table that matches nothing in the paper. Keeping the loader next to
        :meth:`reduced` means the choice of space is not something a caller can get wrong by
        picking the wrong helper.

        ``keep`` is in the cache's coordinates, which is the one array that is; it is applied here
        so the returned rows and a label array from the same load are aligned by construction.
        """
        import numpy as _np

        from pathlib import Path as _Path

        cache = _Path(cache)
        spaces = {}
        for name in encoders:
            rows = _np.load(cache / ("E_%s.npy" % name))
            if keep is not None and len(rows) == len(keep):
                rows = rows[keep]
            spaces[name] = self.reduced(rows, whiten=whiten, width=width)
            if announce:
                print("  %-14s %s" % (name, spaces[name].shape), flush=True)
        return spaces

    def reduced(self, features: np.ndarray, whiten: bool = True,
                width: int | None = None) -> np.ndarray:
        """Standardise, then reduce to ``width`` components, whitening unless told not to.

        Whitening is what makes a ridge map between two encoders well posed. Without it the map is
        dominated by whichever encoder has the larger raw scale, and the audit's embedding widths
        run from 256 to 2048, so a wider encoder would look more similar to everything.

        Unwhitened is kept because CKA and mutual k-NN on whitened components give every direction
        equal weight, which flatters a local measure: the components a model barely uses are
        stretched to the scale of the ones carrying its signal. Reported beside the whitened values
        and never instead of them, because a geometry number has to state its space.

        **The width branch below is why this and** :meth:`prepare` **both exist.** This one returns
        the standardised features unrotated when the requested width is at least the native
        dimension; :meth:`prepare` always applies the decomposition. Every cached encoder here is
        wider than the 150-component default, so the branch is never taken on real features and the
        two agree. They diverge on anything narrower, which is every synthetic case and any future
        encoder below 150 dimensions, so collapsing them would pass this audit and change the
        meaning of the measure somewhere else.
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        width = self.width if width is None else width
        scaled = StandardScaler().fit_transform(np.asarray(features, dtype=np.float64))
        if width <= 0 or width >= scaled.shape[1]:
            return scaled
        return PCA(min(width, *scaled.shape), whiten=whiten,
                   random_state=self.probes.seed).fit_transform(scaled)

    def prepare(self, features: np.ndarray, width: int | None = None) -> np.ndarray:
        """Standardise then whiten to a fixed width, always applying the decomposition.

        The width is capped at what the data can support, so a narrow encoder is reduced to its own
        rank rather than raising.
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        width = self.width if width is None else width
        scaled = StandardScaler().fit_transform(np.asarray(features, dtype=np.float64))
        return PCA(min(width, *scaled.shape), whiten=True,
                   random_state=self.probes.seed).fit_transform(scaled)

    def load_spaces_for_features(self, features: dict, encoders: list, width: int | None = None) -> dict:
        """Build the shared space from already-loaded features, not from cache.

        Used by analysis classes that already have the feature matrices in memory.
        Each encoder's features are standardised and reduced to ``width`` components
        using this module's randomized-PCA path, which is the one the published
        retention numbers come from.
        """
        spaces = {}
        for name in encoders:
            if name not in features:
                raise KeyError(f"encoder {name} not in provided features")
            spaces[name] = self.reduced(features[name], whiten=True, width=width)
            print("  %-14s %s" % (name, spaces[name].shape), flush=True)
        return spaces

    def standardised(self, features: np.ndarray) -> np.ndarray:
        """No reduction at all, which is the configuration the paper's probe results use.

        Offered because the property stitch takes its width as ``150`` or ``full`` and the two are
        different experiments rather than two settings of one: at full width a retention reads as a
        variance-weighted blend, and at a fixed whitened width it reads as a count of shared
        directions.
        """
        from sklearn.preprocessing import StandardScaler

        return StandardScaler().fit_transform(np.asarray(features, dtype=np.float64))

    def spaces(self, source, cohort, names: Iterable[str], cache=None,
               rows: np.ndarray | None = None, report=None) -> dict:
        """Each named encoder's kept frames in the shared space, keyed by encoder.

        Takes a :class:`~representation_analysis.data.FrameSource` rather than a directory so the
        rows a space is built on are the rows the labels were restricted to. Joining a space and a
        label array by anything other than one ``keep`` mask is how a silent misalignment enters,
        and a misaligned stitch reads as a weak result.
        """
        built = {}
        for name in names:
            block = source.embedding(name, cohort, cache=cache, rows=rows)
            built[name] = self.reduced(block)
            if report is not None:
                report("  %-14s %s" % (name, built[name].shape))
        return built

    # ---- the split and the probes ----------------------------------------------------------------

    def folds(self, plane: np.ndarray, patient: np.ndarray, count: int | None = None) -> list:
        """Patient-grouped folds from ``GroupKFold``, which is NOT the configured interleave.

        ``Probes.fold_assignment`` slices the sorted unique patients as ``unique[i::5]`` and every
        probe in the paper uses it. The released stitching code uses ``GroupKFold`` instead, which
        packs patients into folds of roughly equal FRAME count. Both hold whole patients out, so
        neither leaks, and they assign different patients to different folds: swapping one for the
        other changes every map, every fold's probe and all 240 retentions. The released numbers
        were computed with ``GroupKFold``, so that is what this returns, and the difference is
        recorded here rather than discovered when a retention moves in the third decimal.
        """
        from sklearn.model_selection import GroupKFold

        count = self.probes.folds if count is None else count
        plane = np.asarray(plane)
        splitter = GroupKFold(count)
        return [Fold(index, train, test) for index, (train, test)
                in enumerate(splitter.split(plane.reshape(-1, 1), plane, groups=patient))]

    def plane_probe(self, rows: np.ndarray, plane: np.ndarray):
        """The target's own probe, read on mapped features it has never seen.

        No scaler, because the space is already whitened and a scaler fitted on the target's own
        rows and applied to mapped rows would rescale the map's error along with its signal.
        """
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=PROBE_MAX_ITER, C=self.probes.logistic_c).fit(
            rows, plane)

    def grouped_probe(self, rows: np.ndarray, labels: np.ndarray):
        """The configured multinomial probe at full dimension, for the per-property readouts.

        Standardised inside the fit because the property stitch is run at ``full`` width as well as
        at 150, and at full width the two encoders' raw scales differ by an order of magnitude.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.probes.logistic_c, max_iter=self.probes.max_iter)).fit(rows, labels)

    @staticmethod
    def balanced_accuracy(truth: np.ndarray, prediction: np.ndarray) -> float:
        """Mean per-class recall, so an imbalanced plane distribution cannot flatter a probe."""
        truth, prediction = np.asarray(truth), np.asarray(prediction)
        classes = np.unique(truth)
        recalls = [float((prediction[truth == c] == c).mean()) for c in classes if (truth == c).any()]
        return float(np.mean(recalls)) if recalls else float("nan")

    @staticmethod
    def top_one(truth: np.ndarray, prediction: np.ndarray) -> float:
        """Plain accuracy, the convention a dominant class inflates."""
        return float((np.asarray(truth) == np.asarray(prediction)).mean())

    def metric(self, name: str):
        """One of the two scoring conventions, by name.

        They diverge exactly where one class dominates: a probe driven to the majority class scores
        its prevalence under top-1 and ``1/k`` balanced. The sub-plane is 0.55 trans-thalamic, so
        its permuted floor is about 0.55 under top-1 and about 0.333 balanced, and a retention
        measured against the wrong floor is not comparable with the plane's.
        """
        if name == "balanced":
            return self.balanced_accuracy
        if name == "top1":
            return self.top_one
        raise ValueError("metric must be 'balanced' or 'top1', not %r" % name)

    # ---- (a) the retention matrix ----------------------------------------------------------------

    def matrix(self, spaces: dict, plane: np.ndarray, patient: np.ndarray, report=None
               ) -> StitchMatrix:
        """Every ordered pair's out-of-fold stitched plane accuracy, with its two floors.

        One fold's maps are held at a time rather than all of them, because sixteen encoders make
        256 maps per fold and keeping five folds' worth resident is gigabytes for no gain.

        **The diagonal is a stitch, not a raw probe reading.** ``self_accuracy[b]`` is the target
        read through a ridge map from its own space into itself, which is a regularised near
        identity rather than the identity. Using the probe's accuracy on the untouched features
        instead would put a slightly higher number in the denominator of every retention in that
        column, and every retention would come out low for a reason that has nothing to do with
        the map between two models.

        The permuted floor keeps the dimensionality and the ridge and destroys only the
        correspondence: the source's own rows are shuffled before the map is fitted, so a map of
        the same rank is fitted to noise and read by the source's own probe. One shuffle is drawn
        per fold and shared by every source in that fold, so the floor is the same perturbation for
        all of them and the comparison between two sources' floors is not a comparison of two
        random draws.
        """
        encoders = list(spaces)
        plane = np.asarray(plane)
        size = len(plane)
        predicted = {a: {b: np.full(size, -1) for b in encoders} for a in encoders}
        permuted = {b: np.full(size, -1) for b in encoders}
        alphas = {a: {b: [] for b in encoders} for a in encoders}
        folds = self.folds(plane, patient)
        rng = np.random.default_rng(self.probes.seed)

        for fold in folds:
            probes = {b: self.plane_probe(spaces[b][fold.train], plane[fold.train])
                      for b in encoders}
            shuffle = rng.permutation(len(fold.train))
            for source in encoders:
                rows = spaces[source]
                for target in encoders:
                    mapping = RidgeMap.fit(rows[fold.train], spaces[target][fold.train])
                    predicted[source][target][fold.test] = probes[target].predict(
                        mapping.apply(rows[fold.test]))
                    alphas[source][target].append(mapping.alpha)
                floor = RidgeMap.fit(rows[fold.train][shuffle], rows[fold.train])
                permuted[source][fold.test] = probes[source].predict(floor.apply(rows[fold.test]))
            if report is not None:
                report("fold %d/%d done" % (fold.index + 1, len(folds)))

        stitched = {a: {b: self.balanced_accuracy(plane, predicted[a][b]) for b in encoders}
                    for a in encoders}
        return StitchMatrix(
            encoders=encoders, stitched=stitched,
            self_accuracy={b: stitched[b][b] for b in encoders},
            permuted_floor={b: self.balanced_accuracy(plane, permuted[b]) for b in encoders},
            alphas={a: {b: float(np.median(alphas[a][b])) for b in encoders} for a in encoders},
            n=size, width=int(spaces[encoders[0]].shape[1]),
            classes=int(len(np.unique(plane))),
            majority=float(np.bincount(plane.astype(int)).max() / size))

    @staticmethod
    def grouping(field: str, names: Iterable[str]) -> dict:
        """``encoder -> its value for ``field```, read from the registry and from nowhere else.

        The three dicts this replaced described every model a second time, keyed by name, and
        nothing checked them against the registry. MOFO was labelled self-distillation in one of
        them while its authors describe a segmentation model, and the mislabel survived because the
        only place it could be contradicted was a table nobody read beside the model card.

        Encoders whose field is unrecorded are left out rather than grouped under a placeholder: a
        within-group mean over "unrecorded" describes models that share only our ignorance.
        """
        from ...encoders import registry

        out = {}
        for name in names:
            value = getattr(registry.get(name), field)
            if value != registry.UNRECORDED:
                out[name] = value
        return out

    def groupings(self, matrix: StitchMatrix, fields: Iterable[str] = GROUPED_BY) -> dict:
        """Retention within a group against retention across groups, under each grouping.

        The sentence this serves is that retention is similar within and across architectures,
        objectives and pretraining domains. Two of the three differences are negative and small and
        the domain one is positive, so a report on absolute differences would agree with a sentence
        claiming the opposite direction. The signed difference is what is stored.
        """
        out = {}
        for field in fields:
            assignment = self.grouping(field, matrix.encoders)
            within, across, per_group = [], [], {}
            for (source, target), value in matrix.retentions().items():
                if np.isnan(value) or source not in assignment or target not in assignment:
                    continue
                if assignment[source] == assignment[target]:
                    within.append(value)
                    per_group.setdefault(assignment[source], []).append(value)
                else:
                    across.append(value)
            mean_within = float(np.mean(within)) if within else float("nan")
            mean_across = float(np.mean(across)) if across else float("nan")
            out[field] = {"assignment": assignment, "mean_within_group": mean_within,
                          "mean_across_group": mean_across,
                          "difference_within_minus_across": mean_within - mean_across,
                          "n_within": len(within), "n_across": len(across),
                          "mean_within_each_group": {key: float(np.mean(values))
                                                     for key, values in sorted(per_group.items())}}
        return out

    # ---- (b) the property stitch -----------------------------------------------------------------

    def properties(self, cohort, sub_plane: np.ndarray | None = None) -> list:
        """The readouts the one map is read with, each on the rows where it is defined.

        The operator keeps only the three named operators. The fourth level is an unlabelled bucket
        of 803 patients spanning every machine, so a probe for it measures the bucket rather than
        an operator, and its frames would sit in the training fold of every held-out split.

        ``sub_plane`` is taken as an argument because :class:`~representation_analysis.data.Cohort`
        does not carry the brain sub-plane and the frozen base cannot be extended on this branch.
        Loading the label file a second time here would give a caller two label arrays restricted
        by two different masks, which is exactly the misalignment ``Cohort`` exists to prevent, so
        the fourth readout is absent until the base carries it. Everything the paper prints from
        this experiment, the plane's 0.88 and 0.85 and the scanner's 0.95, is on the three readouts
        below.
        """
        from ...config import CATCH_ALL

        kept = np.ones(cohort.n_frames, dtype=bool)
        named = (
            cohort.operator.astype(int) != cohort.operator_names.index(CATCH_ALL)
            if cohort.operator_names and CATCH_ALL in cohort.operator_names
            else kept
        )
        found = [Property("plane", cohort.plane.astype(int), kept),
                 Property("scanner", cohort.machine.astype(int), kept),
                 Property("operator", cohort.operator.astype(int), kept & named)]
        if sub_plane is not None:
            # The cache marks a non-brain frame with -1, which is a sentinel rather than a class.
            code = np.asarray(sub_plane).astype(int)
            found.insert(1, Property("sub-plane", np.where(code < 0, 0, code),
                                     kept & (code >= 0)))
        return found

    def grouped_split(self, groups: np.ndarray, test_fraction: float = TEST_FRACTION) -> tuple:
        """A patient-disjoint split, so no scan appears on both sides of the map.

        One split rather than folds, because the four properties have to be read off the SAME map
        and a per-fold map would let the map differ between them. The price is that the property
        retentions are measured on less data than the matrix's and are not interchangeable with it;
        the matrix's independent 0.8821 for the plane against this file's 0.8803 is that price,
        and both round to the printed 0.88.
        """
        rng = np.random.default_rng(self.probes.seed)
        patients = np.unique(groups)
        held = rng.choice(patients, max(1, int(len(patients) * test_fraction)), replace=False)
        test = np.isin(groups, held)
        return ~test, test

    def score_pair(self, giver_name: str, giver: np.ndarray, receiver_name: str,
                   receiver: np.ndarray, properties: Iterable[Property], groups: np.ndarray,
                   metric: str = "balanced") -> list:
        """Fit one map, then read it with every property's own probe.

        The receiver's probe is never refitted on mapped features. The question is whether the
        giver's features land where the receiver's probe already looks, not whether some probe can
        be found that reads them, and refitting would answer the second question while appearing to
        answer the first.

        The permuted floor shuffles the RECEIVER's training rows against the giver's, so the map is
        fitted at the same rank and with the same ridge to a destroyed correspondence. The same
        shuffle is drawn for every pair, from a fresh generator at the configured seed, so two
        pairs' floors differ because the pairs differ and not because the draw did.
        """
        score = self.metric(metric)
        train, test = self.grouped_split(groups)

        mapped_test = RidgeMap.at(giver[train], receiver[train]).apply(giver[test])
        shuffled = np.random.default_rng(self.probes.seed).permutation(np.flatnonzero(train))
        permuted_test = RidgeMap.at(giver[train], receiver[shuffled]).apply(giver[test])

        scores = []
        for prop in properties:
            fit_rows = train & prop.valid
            eval_rows = test & prop.valid
            # A property with one class in the training half cannot be fitted, and a handful of
            # evaluation rows gives a retention whose noise exceeds the effect being measured.
            if len(np.unique(prop.labels[fit_rows])) < 2 or eval_rows.sum() < 25:
                continue
            own_probe = self.grouped_probe(receiver[fit_rows], prop.labels[fit_rows])
            truth = prop.labels[eval_rows]
            within = prop.valid[test]
            scores.append(PairScore(
                giver=giver_name, receiver=receiver_name, prop=prop.name,
                n_eval=int(eval_rows.sum()),
                own=score(truth, own_probe.predict(receiver[eval_rows])),
                stitched=score(truth, own_probe.predict(mapped_test[within])),
                permuted_floor=score(truth, own_probe.predict(permuted_test[within])),
                chance=prop.balanced_chance if metric == "balanced" else prop.majority))
        return scores

    def score_all(self, spaces: dict, properties: Iterable[Property], groups: np.ndarray,
                  givers: Iterable[str] | None = None, metric: str = "balanced",
                  report=None) -> list:
        """Every ordered pair, each map read by every property's own probe."""
        properties = list(properties)
        scores = []
        for giver in (list(spaces) if givers is None else list(givers)):
            for receiver in spaces:
                if giver == receiver:
                    continue
                scores.extend(self.score_pair(giver, spaces[giver], receiver, spaces[receiver],
                                              properties, groups, metric))
            if report is not None:
                report("  %-14s done (%d scores so far)" % (giver, len(scores)))
        return scores

    def over_models(self, values: dict) -> Interval:
        """A delete-one-MODEL jackknife over a series keyed by ordered pair.

        This is where the released ``bootstrap_mean`` is replaced rather than ported. Sixteen
        models make 240 ordered pairs and each model appears in 30 of them, so resampling pairs
        treats dependent observations as independent: the bootstrap gives 0.87 to 0.89 for the
        plane's retention where this gives 0.85 to 0.91, and the wider one is the honest one
        because the unit that actually varies is the model. The paper prints the jackknife.
        """
        models = sorted({name for pair in values for name in pair})
        overall = float(np.mean(list(values.values())))
        replicates = [float(np.mean([v for pair, v in values.items() if model not in pair]))
                      for model in models
                      if any(model not in pair for pair in values)]
        return Resampler(groups=len(models), seed=self.probes.seed).jackknife(overall, replicates)

    def _mean_over_pairs(self, rows: Iterable[PairScore], field: str) -> dict:
        """The mean of a per-pair quantity and its delete-one-model interval.

        The mean of the ratios, never the ratio of the means. ``mean(stitched) / mean(own)`` gives
        0.956 for the scanner and 0.951 for the plane and matches nothing the paper prints, and the
        two agree closely enough that substituting one for the other would not look wrong.
        """
        series = {(row.giver, row.receiver): float(getattr(row, field)) for row in rows
                  if np.isfinite(getattr(row, field))}
        if not series:
            return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0,
                    "estimator": "jackknife"}
        interval = self.over_models(series)
        low, high = (interval.ci95 if interval.ci95 is not None
                     else (float("nan"), float("nan")))
        return {"mean": interval.point, "low": float(low), "high": float(high),
                "n": len(series), "estimator": "jackknife",
                "interval": interval.as_dict()}

    def summarise(self, scores: Iterable[PairScore]) -> dict:
        """Per property, the numbers the section needs, over every ordered pair.

        ``retention`` is the PLAIN ratio and ``corrected_retention`` removes the chance floor, and
        the paper prints one of each: 0.88 plain for the plane, 0.85 corrected for the plane, 0.95
        corrected for the scanner. They are stored under two keys and the printed 0.88 must be read
        from ``retention``. Reading it from ``corrected_retention`` yields 0.85, which is also a
        number the paper contains, so nothing downstream would flag the substitution.
        """
        scores = list(scores)
        out = {}
        for name in dict.fromkeys(score.prop for score in scores):
            rows = [score for score in scores if score.prop == name]
            out[name] = {
                "n_pairs": len(rows), "n_eval": rows[0].n_eval, "chance": rows[0].chance,
                "mean_own": float(np.mean([r.own for r in rows])),
                "mean_stitched": float(np.mean([r.stitched for r in rows])),
                "mean_permuted_floor": float(np.mean([r.permuted_floor for r in rows])),
                "retention": self._mean_over_pairs(rows, "retention"),
                "corrected_retention": self._mean_over_pairs(rows, "corrected_retention"),
                "pairs_above_permuted_floor": int(sum(r.stitched > r.permuted_floor
                                                      for r in rows))}
        return out

    # ---- (c) the geometry after the map ----------------------------------------------------------

    @staticmethod
    def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
        """Linear CKA between two centred feature matrices on the same rows.

        Through the feature-space Gram products rather than the ``n`` by ``n`` kernels: the same
        value, and it does not allocate a 12,058-square matrix for every pair.
        """
        a = np.atleast_2d(left) - np.atleast_2d(left).mean(axis=0)
        b = np.atleast_2d(right) - np.atleast_2d(right).mean(axis=0)
        cross = float(np.sum((a.T @ b) ** 2))
        norm_a = float(np.sum((a.T @ a) ** 2))
        norm_b = float(np.sum((b.T @ b) ** 2))
        if norm_a <= 0 or norm_b <= 0:
            return float("nan")
        return cross / np.sqrt(norm_a * norm_b)

    @staticmethod
    def neighbours_outside_group(rows: np.ndarray, group: np.ndarray,
                                 k: int = NEIGHBOURS) -> np.ndarray:
        """Each row's ``k`` nearest neighbours that belong to a different group.

        Other patients only, so a neighbour can never be another frame of the same scan. Without
        that restriction the nearest neighbours of an ultrasound frame are the frames either side
        of it in the same sweep and every encoder scores near one.
        """
        count = len(rows)
        out = np.full((count, k), -1, dtype=np.int64)
        squared = (rows ** 2).sum(axis=1)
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

    @staticmethod
    def mutual_overlap(left: np.ndarray, right: np.ndarray) -> float:
        """Mean share of each row's neighbour set that the two spaces agree on."""
        k = left.shape[1]
        return float(np.mean([len(set(a.tolist()) & set(b.tolist())) / k
                              for a, b in zip(left, right)]))

    def permuted_overlap(self, left: np.ndarray, right: np.ndarray) -> float:
        """The floor: each row's neighbourhood compared with a random other row's.

        Both spaces keep their own geometry and only the correspondence between them is destroyed,
        which is the construction the matrix's permuted floor uses too. A null that instead re-ran
        the neighbour search on shuffled features would destroy the geometry as well and would
        answer a different question.
        """
        rng = np.random.default_rng(self.probes.seed)
        return self.mutual_overlap(left, right[rng.permutation(len(right))])

    @staticmethod
    def within_cell_overlap(left: np.ndarray, right: np.ndarray, order: np.ndarray) -> float:
        """Mutual k-NN against a correspondence shuffled only inside scanner-plane cells.

        The null that costs something. The global floor above asks whether two encoders agree more
        than two unrelated images would, which is a low bar: a brain frame and a femur frame share
        almost nothing whatever the encoder. Restricting the swap to one cell asks whether they
        agree more than two arbitrary frames of the SAME plane on the SAME machine, which already
        share a layout, a depth setting and a field of view.

        ``order`` comes from :meth:`Similarity.within_cell_permutation` and is passed in rather
        than built here, because the same permutation must be used for this and for
        :meth:`within_cell_cka` on the same rows; drawing one per measure would compare two
        measures against two different nulls.

        A cell of size one cannot be permuted and keeps its own row, so a subset full of singleton
        cells is partly no null at all -- ``Similarity.unpermutable_share`` is what makes that
        visible rather than silent.
        """
        return Stitching.mutual_overlap(left, right[order])

    @staticmethod
    def within_cell_cka(left: np.ndarray, right: np.ndarray, order: np.ndarray) -> float:
        """Linear CKA against a correspondence shuffled only inside scanner-plane cells.

        The CKA counterpart of :meth:`within_cell_overlap`, and note that the permutation is
        applied to the LEFT side here and to the right side there. That asymmetry is carried over
        from the retired module deliberately: CKA is symmetric in its two arguments so the choice
        does not change the value, while the mutual-k-NN overlap is computed from one side's
        neighbour list against the other's and is not. Flipping either to match the other would be
        tidier and would move the overlap.
        """
        return Stitching.linear_cka(left[order], right)

    def permuted_cka(self, left: np.ndarray, right: np.ndarray) -> float:
        """CKA's floor: the same two spaces with their row correspondence destroyed."""
        rng = np.random.default_rng(self.probes.seed)
        return self.linear_cka(left[rng.permutation(len(left))], right)

    def split_half_ceiling(self, rows: np.ndarray, group: np.ndarray,
                           k: int = NEIGHBOURS) -> dict:
        """How far one encoder's own neighbourhoods survive a split of its dimensions.

        Intended as the ceiling a cross-model overlap is read against, on the ground that two
        encoders cannot agree about images more than one agrees with itself.

        **It is not usable as a denominator, and** ``half_vs_full`` **is why.** Each half has HALF
        the width, and halving the width destroys neighbourhood structure on its own: a half
        reproduces only about 0.42 to 0.59 of its own full space's neighbours. So ``half_vs_half``
        is the agreement of two degraded representations while the cross-model value it would
        normalise uses full width on both sides, and the ratio exceeds one for that reason rather
        than because the geometry transfers completely. Both numbers are returned so that the
        caveat travels with the figure instead of having to be remembered.
        """
        rng = np.random.default_rng(self.probes.seed)
        order = rng.permutation(rows.shape[1])
        half, other = order[:rows.shape[1] // 2], order[rows.shape[1] // 2:]
        found_half = self.neighbours_outside_group(rows[:, half], group, k)
        found_other = self.neighbours_outside_group(rows[:, other], group, k)
        found_full = self.neighbours_outside_group(rows, group, k)
        return {"half_vs_half": self.mutual_overlap(found_half, found_other),
                "half_vs_full": 0.5 * (self.mutual_overlap(found_full, found_half)
                                       + self.mutual_overlap(found_full, found_other))}

    @staticmethod
    def shared_neighbour_factors(left: np.ndarray, right: np.ndarray, factors: dict) -> dict:
        """Of the neighbours the two spaces agree on, the share also sharing the query's factor.

        This is what separates "the map carries the anatomy" from "the map carries the scanner". If
        the agreed neighbours share the query's machine far more often than chance, the geometry
        that survives the map is acquisition structure, and the stitching result would then be
        evidence for the paper's claim rather than against it.
        """
        out = {name: [] for name in factors}
        for index, (a, b) in enumerate(zip(left, right)):
            shared = sorted(set(a.tolist()) & set(b.tolist()))
            if not shared:
                continue
            for name, values in factors.items():
                out[name].append(float((values[shared] == values[index]).mean()))
        return {name: (float(np.mean(values)) if values else float("nan"))
                for name, values in out.items()}

    @staticmethod
    def chance_factor_rates(factors: dict, group: np.ndarray) -> dict:
        """What a random other-group row would share, averaged over every query.

        Every query rather than a subsample. The neighbourhood work in ``probes.py`` subsamples
        here because the published purities were corrected with that estimate, but the geometry row
        was computed on the full rate and the two differ by a few per cent of the chance level.
        """
        out = {}
        for name, values in factors.items():
            shares = []
            for index in range(len(values)):
                eligible = group != group[index]
                if eligible.any():
                    shares.append(float((values[eligible] == values[index]).mean()))
            out[name] = float(np.mean(shares))
        return out

    @staticmethod
    def purity(found: np.ndarray, values: np.ndarray, chance: float) -> dict:
        """Share of neighbours sharing the query's value, raw and chance-corrected."""
        raw = float(np.mean([(values[row] == values[index]).mean()
                             for index, row in enumerate(found)]))
        corrected = (raw - chance) / (1.0 - chance) if chance < 1.0 else float("nan")
        return {"raw": raw, "corrected": float(corrected)}

    def pair_geometry(self, spaces: dict, source: str, target: str, fold: Fold,
                      group: np.ndarray, factors: dict, chance: dict, own: dict,
                      k: int = NEIGHBOURS) -> dict:
        """One ordered pair's measures on one fold's held-out rows.

        **Held-out rows only, and this is not a convenience.** A map fitted and evaluated on the
        same rows matches its target by construction, so without the patient-grouped split the
        whole measurement is circular and would report near-perfect geometry for any pair.

        ``own`` carries the fold's unmapped neighbour sets, computed once by the caller, because
        every pair sharing a target reuses the target's set and every pair sharing a source reuses
        the source's. Recomputing them per pair is 240 neighbour searches where 16 suffice.
        """
        train, test = fold.train, fold.test
        mapping = RidgeMap.fit(spaces[source][train], spaces[target][train])
        mapped = mapping.apply(spaces[source][test])
        own_target = spaces[target][test]
        raw_source = spaces[source][test]

        found_mapped = self.neighbours_outside_group(mapped, group, k)
        return {
            "mutual_knn_mapped": self.mutual_overlap(found_mapped, own[target]),
            "mutual_knn_raw": self.mutual_overlap(own[source], own[target]),
            "mutual_knn_null": self.permuted_overlap(found_mapped, own[target]),
            "mutual_knn_raw_null": self.permuted_overlap(own[source], own[target]),
            "cka_mapped": self.linear_cka(mapped, own_target),
            "cka_raw": self.linear_cka(raw_source, own_target),
            "cka_null": self.permuted_cka(mapped, own_target),
            "cka_raw_null": self.permuted_cka(raw_source, own_target),
            "reconstruction_r2": mapping.reconstruction(raw_source, own_target),
            "purity_mapped": {name: self.purity(found_mapped, values, chance[name])
                              for name, values in factors.items()},
            "shared_factors": self.shared_neighbour_factors(found_mapped, own[target], factors),
            "alpha": mapping.alpha,
            "n_rows": int(len(test))}

    @staticmethod
    def pool(values: Iterable[float], weights: Iterable[int]) -> float:
        """Row-weighted mean over folds, because the folds are not the same size."""
        values, weights = np.asarray(list(values)), np.asarray(list(weights))
        total = float(np.sum(weights))
        return float(np.sum(values * weights) / total) if total else float("nan")

    @classmethod
    def pool_nested(cls, blocks: list, weights: Iterable[int]) -> dict:
        """Pool a per-fold dict of dicts of floats, weighting each fold by its rows."""
        weights = list(weights)
        out = {}
        for key in blocks[0]:
            if isinstance(blocks[0][key], dict):
                out[key] = cls.pool_nested([block[key] for block in blocks], weights)
            else:
                out[key] = cls.pool([block[key] for block in blocks], weights)
        return out

    @staticmethod
    def sign_test(greater: int, total: int) -> float:
        """Exact two-sided sign test. Ties are excluded by the caller, not counted as either side.

        Exact rather than normal-approximate because the counts here are 16 and 240 and the
        approximation's tail is wrong at the smaller one, which is the one a caption quotes.
        """
        if total == 0:
            return float("nan")
        from math import comb

        tail = sum(comb(total, i) for i in range(min(greater, total - greater) + 1))
        return float(min(1.0, 2.0 * tail / (2 ** total)))

    def geometry(self, spaces: dict, plane: np.ndarray, patient: np.ndarray, factors: dict,
                 k: int = NEIGHBOURS, folds: int | None = None, report=None) -> dict:
        """The stitch geometry row: do two encoders agree on images, or only on labels?

        Stitching shows that a target's plane probe reads a mapped source at 0.88 of its own
        accuracy. A map can do that while moving every image somewhere else, so label agreement is
        the weaker claim and this measures the stronger one on the same maps: mutual k-NN and
        linear CKA between the mapped source and the target's own features, the variance the map
        reconstructs, and whether the mapped rows keep the target's neighbourhood structure.

        Each measure carries the reference that makes it readable. The raw value between the two
        unmapped spaces says how much agreement the map added rather than inherited, and the
        permutation null says what two spaces of this shape would score with no correspondence at
        all. CKA after the map is 0.34, which is the number to compare against.

        **The within-cell nulls are not here.** The released row also reports the two measures
        against a correspondence shuffled only inside scanner-plane cells, which is the harder null
        and the one that asks whether two encoders agree more than two arbitrary frames of the same
        plane on the same machine. It needs ``concepts.within_cell_permutation``, which belongs to
        another module, and inventing a second copy of a permutation is how two modules end up
        disagreeing about a null.
        """
        encoders = list(spaces)
        plane = np.asarray(plane)
        patient = np.asarray(patient)
        splits = self.folds(plane, patient)
        if folds is not None and folds > 0:
            splits = splits[:folds]

        per_fold, target_purity, ceilings, weights, chances = {}, {}, {}, [], []
        for fold in splits:
            group = patient[fold.test]
            held = {name: np.asarray(values)[fold.test] for name, values in factors.items()}
            chance = self.chance_factor_rates(held, group)
            own = {name: self.neighbours_outside_group(spaces[name][fold.test], group, k)
                   for name in encoders}
            weights.append(len(fold.test))
            chances.append(chance)
            for name in encoders:
                target_purity.setdefault(name, []).append(
                    {factor: self.purity(own[name], values, chance[factor])
                     for factor, values in held.items()})
                ceilings.setdefault(name, []).append(
                    self.split_half_ceiling(spaces[name][fold.test], group, k))
            for source in encoders:
                for target in encoders:
                    if source == target:
                        continue
                    per_fold.setdefault((source, target), []).append(
                        self.pair_geometry(spaces, source, target, fold, group, held, chance,
                                           own, k))
            if report is not None:
                report("fold %d/%d done" % (fold.index + 1, len(splits)))

        pooled_target = {name: self.pool_nested(blocks, weights)
                         for name, blocks in target_purity.items()}
        pooled_ceiling = {name: self.pool_nested(blocks, weights)
                          for name, blocks in ceilings.items()}
        pooled_chance = {name: self.pool([c[name] for c in chances], weights) for name in factors}

        pairs = []
        for (source, target), blocks in per_fold.items():
            # n_rows is the pooling weight, so it must not be pooled with the measures.
            entry = self.pool_nested(
                [{key: value for key, value in block.items() if key != "n_rows"}
                 for block in blocks], [block["n_rows"] for block in blocks])
            entry.update({"source": source, "target": target,
                          "purity_target": pooled_target[target],
                          "ceiling_target": pooled_ceiling[target],
                          "chance": pooled_chance})
            pairs.append(entry)

        return {"encoders": encoders, "n_frames": int(len(plane)), "width": self.width, "k": k,
                "folds": len(splits), "chance_factor_rates": pooled_chance,
                "ridge_alphas": list(ALPHAS), "n_pairs": len(pairs),
                "per_pair": pairs, "summary": self.geometry_summary(pairs)}

    def geometry_summary(self, pairs: list) -> dict:
        """Mean, interval, sign test against the raw reference, for each geometry measure.

        The sign test is against each pair's OWN raw value rather than against the mean raw value,
        because the pairs differ by more than the map does: a pair of two ViTs starts higher than a
        pair crossing architectures, and a test against the pooled mean would report that spread
        instead of the map's effect.
        """
        out = {}
        for label, after, before in (("S1a_mutual_knn", "mutual_knn_mapped", "mutual_knn_raw"),
                                     ("S1b_cka", "cka_mapped", "cka_raw")):
            deltas = [pair[after] - pair[before] for pair in pairs]
            greater = int(sum(1 for value in deltas if value > 0))
            ties = int(sum(1 for value in deltas if value == 0))
            interval = self.over_models({(pair["source"], pair["target"]): pair[after]
                                         for pair in pairs})
            out[label] = {
                "mean_after_map": float(np.nanmean([pair[after] for pair in pairs])),
                "ci95_over_models": interval.ci95, "estimator": "jackknife",
                "mean_raw_reference": float(np.nanmean([pair[before] for pair in pairs])),
                "mean_permutation_null": float(np.nanmean(
                    [pair[before.rsplit("_", 1)[0] + "_null"] for pair in pairs])),
                "mean_permutation_null_before_map": float(np.nanmean(
                    [pair[before + "_null"] for pair in pairs])),
                "mean_difference": float(np.nanmean(deltas)),
                "pairs_above_raw": greater, "pairs_total": len(pairs), "ties": ties,
                "sign_test_p": self.sign_test(greater, len(pairs) - ties)}
            if label == "S1a_mutual_knn":
                cost = float(np.nanmean([pair["ceiling_target"]["half_vs_full"]
                                         for pair in pairs]))
                out[label]["split_half_ceiling"] = {
                    "half_vs_half": float(np.nanmean(
                        [pair["ceiling_target"]["half_vs_half"] for pair in pairs])),
                    "half_vs_full": cost, "usable_as_a_denominator": False,
                    "why_not": ("each half has half the width and a half reproduces only %.2f of "
                                "its own full space's neighbours, so half_vs_half is the agreement "
                                "of two DEGRADED representations while the cross-model value it "
                                "would normalise uses full width on both sides" % cost)}

        r2 = [pair["reconstruction_r2"] for pair in pairs]
        out["S1c_reconstruction_r2"] = {
            "mean": float(np.nanmean(r2)), "min": float(np.nanmin(r2)),
            "max": float(np.nanmax(r2)), "estimator": "jackknife",
            "ci95_over_models": self.over_models(
                {(pair["source"], pair["target"]): pair["reconstruction_r2"]
                 for pair in pairs}).ci95}

        out["S1d_purity"] = {}
        for factor in pairs[0]["purity_mapped"]:
            mapped = [pair["purity_mapped"][factor]["corrected"] for pair in pairs]
            target = [pair["purity_target"][factor]["corrected"] for pair in pairs]
            deltas = [a - b for a, b in zip(mapped, target)]
            greater = int(sum(1 for value in deltas if value > 0))
            out["S1d_purity"][factor] = {
                "mean_mapped_corrected": float(np.nanmean(mapped)),
                "mean_target_own_corrected": float(np.nanmean(target)),
                "mean_difference": float(np.nanmean(deltas)),
                "pairs_above_target": greater, "pairs_total": len(pairs),
                "sign_test_p": self.sign_test(greater, len(pairs))}

        out["S1a_shared_neighbour_factors"] = {}
        for factor in pairs[0]["shared_factors"]:
            shares = [pair["shared_factors"][factor] for pair in pairs]
            chances = [pair["chance"][factor] for pair in pairs]
            out["S1a_shared_neighbour_factors"][factor] = {
                "mean_share_of_shared_neighbours": float(np.nanmean(shares)),
                "mean_chance": float(np.nanmean(chances)),
                "excess_over_chance": float(np.nanmean(shares) - np.nanmean(chances))}
        return out


# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.measures import ProbeSuite
from representation_analysis.experiments.agreement.stitching import Stitching

@analyses.register()
class StitchingAnalysis(Analysis):
    """All-pairs stitching retention matrix for plane classification."""
    name = "stitch_matrix"
    design = "All-pairs stitching retention matrix for plane classification."
    requires = Requirements(
        columns=("plane", "patient"),
        min_encoders=2,
        description="pairwise retention matrix needs plane labels and patient grouping"
    )

    def __init__(self, config: Config | None = None, width: int = 150,
                 include_catch_all: bool = False) -> None:
        super().__init__(config)
        self.width = width
        self.include_catch_all = include_catch_all

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--cache", type=Path,
                            help="Cache directory (default: cohort's text-filled cache)")
        parser.add_argument("--labels", type=Path,
                            help="Labels file path (default: cohort's default)")
        parser.add_argument("--encoders", nargs="*",
                            help="Encoder names (default: paper audit set)")
        parser.add_argument("--width", type=int, default=150,
                            help="PCA width (default: 150)")
        parser.add_argument("--include-catch-all", action="store_true",
                            help="Keep the catch-all machine frames")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        plane = np.asarray(labels.plane).astype(int)
        patient = np.asarray(labels.patient).astype(str)

        stitching_obj = Stitching(self.config, width=self.width)
        spaces = stitching_obj.load_spaces_for_features(features, encoders, self.width)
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
    """Read the plane-stitching maps with scanner, operator and sub-plane probes."""
    name = "property_stitch"
    design = "Read the plane-stitching maps with scanner, operator and sub-plane probes."
    requires = Requirements(
        columns=("plane", "patient", "machine", "operator"),
        min_encoders=2,
        description="property stitching needs plane/patient/machine/operator columns"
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
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--cache", type=Path, default=None,
                            help="Cache directory (default: cohort's text-filled cache)")
        parser.add_argument("--labels", type=Path,
                            help="Labels file path (default: cohort's default)")
        parser.add_argument("--encoders", nargs="*",
                            help="Encoder names (default: paper audit set)")
        parser.add_argument("--width", default="150",
                            help="Whitened PCA width or 'full' (default: 150)")
        parser.add_argument("--metric", default="balanced",
                            choices=["balanced", "top1"],
                            help="Scoring metric")
        parser.add_argument("--givers", nargs="*", default=None,
                            help="Restrict giver encoders to split pairs across jobs")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        width_val = 0 if str(self.width).lower() == "full" else int(self.width)
        stitching_obj = Stitching(self.config, width=width_val if width_val > 0 else WIDTH)
        spaces = (
            {name: stitching_obj.standardised(features[name]) for name in encoders}
            if width_val <= 0
            else stitching_obj.load_spaces_for_features(features, encoders, width_val)
        )
        properties = stitching_obj.properties(labels)
        groups = labels.patient

        probe = ProbeSuite(self.config)
        scores = stitching_obj.score_all(
            spaces, properties, groups,
            givers=self.givers or encoders, metric=self.metric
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
