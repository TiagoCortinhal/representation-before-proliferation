# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Whether the category geometry is organised by the anatomical plane or by the acquisition.

The three hypotheses here are all read off one quantity: the distance between two category
centroids, where a category is a scanner crossed with a plane on FETAL PLANES and a centre crossed
with a plane on the African cohort.

**The distance is cross-validated, and that is not a refinement.** A distance between two sample
means carries a positive bias of order ``1/n_i + 1/n_j``, because each mean is noisy and the
distance between two noisy means exceeds the distance between the true ones. The categories here
run from 74 to 3,067 images, so that bias is a gradient across the matrix rather than a constant
offset, and it lands hardest on the three smallest cells, which are all Voluson S10 cells. On the
uncross-validated matrix the 136 distances correlate with the size term at Spearman 0.74, so part
of the finding "the S10 cells are far from everything" is arithmetic. Splitting the patients into
two halves and taking

    d2_ij = (mu_i^A - mu_j^A) . (mu_i^B - mu_j^B)

removes it, because the noise in one half is independent of the noise in the other. The estimator
is signed, and a pair whose true distance is near zero comes out negative about half the time.
That is the estimator working rather than failing, which is why nothing here is ever square-rooted:
the square root of an unbiased squared distance is biased again and does not exist on the negative
entries.

**H.1 and H.2** are the two mean distances: change the plane with the acquisition held fixed, and
change the acquisition with the plane held fixed. Their difference, per model, with a patient
jackknife, is the claim. The pixel baseline and the untrained networks get the same two numbers,
because "the geometry is organised by acquisition" is only a statement about pretraining if an
untrained network does not say the same thing.

**H.0 asks whether H.1 and H.2 survive balance.** Category size and the acquisition factor are
confounded in this cohort, since the small cells *are* the S10 cells, so the deletion subsets below
are a weak test and balance is the strong one. Every category contributes the same number of images,
which makes the size term exactly constant rather than merely smaller, and the whole analysis is
then repeated over draws of which images enter the balanced design.

**Two variance components, and they are not interchangeable.** The spread over balanced draws is a
subsampling interval: every draw uses the same patients, so nothing in it says what a different set
of patients would have given, and it shrinks with more draws. The patient jackknife is the component
that does not shrink. :meth:`Geometry.balanced_coefficients` therefore runs the jackknife nested
inside the draws and reports ``patient_se``, ``draw_se`` and their root sum of squares separately.
Treating the two as independent is an assumption rather than a fact: the draws share the patients,
so a positive dependence would make the combined interval slightly conservative.

**A bug worth naming, because its symptom looks like a result.** An earlier version of this analysis
applied the subset mask to the distance vector but passed the unmasked vector to the regression, so
the standardised coefficients came out identical in every subset. Flat columns across four subsets
read as a robustness finding and were nothing of the kind. Both fits are kept here:
``regression_on_subset_entries`` is the mask applied to the sample and to the fit, which is the
correct one, and ``regression_on_all_entries_for_contrast`` is the full-set fit, retained so that
the two can be put side by side. On the ``all`` subset they necessarily agree, and a port in which
they agree on any other subset has reintroduced the bug.

**A compromise the released code makes quietly.** The jackknife replicates use a quarter of the
cross-validation splits the point estimate uses, through :func:`replicate_splits`. That makes each
replicate noisier than the point value it is deleted from, which inflates the jackknife standard
error slightly rather than deflating it, so the interval errs wide. It is a cost decision, not a
statistical one, and it is recorded in every result because the alternative is a reader assuming
the two were computed at the same depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...config import CATCH_ALL, Config
from ...inputs import CohortLabels
from ...measures import Interval, Resampler
from ...measures import ReleaseSpace


NO_CATEGORY = -1
"""A row inside the cohort but outside every retained category.

33 of the 12,058 FETAL PLANES rows are in the Voluson S10 by Maternal cervix cell, which holds
fewer than ``Probes.min_cell`` images. They stay in the decomposition, so the space is the paper's
cohort, and they enter no centroid. An earlier draft of the balanced design appended them as an
eighteenth pseudo-category, which changed no coefficient but made the row count 1,291 where the
design claimed 17 times 74, so :meth:`Geometry.balanced_rows` drops them explicitly.
"""

SPLITS = 20
"""Patient-disjoint halvings averaged into one distance vector."""

BALANCED_DRAWS = 20
PER_CATEGORY = 74
"""Images per category under balance, which is the size of the smallest FETAL PLANES cell.

Chosen as the smallest rather than as a round number so that no category is upsampled. Upsampling
would put the same image in a category mean twice and reintroduce exactly the correlated noise the
cross-validated estimator exists to remove.
"""

DROPPED_ACQUISITION = ("Voluson S10",)
"""The only acquisition level that gets a deletion subset of its own.

Not every level in turn, because the question is specifically whether the effect is carried by the
scanner whose cells are the three smallest. Dropping Aloka or Voluson E6 would answer a different
question and is not what any reported row is.
"""

EXTERNAL_WIDTH = 30
EXTERNAL_MIN_CELL = 20
"""The African cohort's component count and category threshold.

450 images cannot support the 150 components FETAL PLANES is read in: the decomposition would be
describing individual frames. 30 components and a 20-image floor are the released choices.
"""

MINIMUM_KEPT_FRACTION = 0.5
"""A jackknife replicate keeping less than this share of the rows is dropped, not reported.

The same floor :meth:`Resampler.leave_one_group_out` applies by default. It matters more inside a
balanced draw than on the whole cohort: the groups are packed to equal frame counts over the whole
cohort and a draw holds a few per cent of it, so one deletion can take most of a draw, and a
replicate computed on a handful of frames widens the interval for a reason that has nothing to do
with patient variability.
"""

GROUPS = ("encoders", "pixels", "untrained")
TERMS = ("acquisition", "plane")

H0_SUBSETS = ("all", "without_Voluson_S10_and_plane_Other")
"""The two subsets H.0 is reported on. The other two are in the per-draw record but not summarised,
because the nested jackknife costs 21 evaluations per draw and the pair above is the contrast the
balance question turns on."""


def replicate_splits(n_splits: int) -> int:
    """How many halvings a jackknife replicate is averaged over. See the module docstring."""
    return max(4, n_splits // 4)


# --------------------------------------------------------------------------------------------- #
# what a distance is measured on
# --------------------------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CategorySpace:
    """One cohort's spaces, its per-row category and the patients the intervals are taken over.

    ``spaces`` holds the pretrained encoders and the baselines together, keyed by name, each
    already reduced and already restricted to the rows this object describes. They are held in one
    dictionary rather than two because every quantity below treats a baseline exactly as it treats
    an encoder, and the only place the distinction is used is when the per-model numbers are
    collected into group means. The three name lists carry that distinction instead of a prefix
    convention on the keys.
    """

    spaces: dict
    encoders: list
    pixels: list
    untrained: list
    code: np.ndarray
    patient: np.ndarray
    categories: list
    counts: np.ndarray
    acquisition: np.ndarray
    plane: np.ndarray
    acquisition_factor: str
    note: str

    @property
    def n_categories(self) -> int:
        return len(self.categories)

    @property
    def n_rows(self) -> int:
        return int(len(self.code))

    def members(self, group: str) -> list:
        return {"encoders": self.encoders, "pixels": self.pixels,
                "untrained": self.untrained}[group]

    def envelope(self) -> dict:
        """What a result file must carry for its numbers to mean anything to a later reader."""
        return {"n_rows": self.n_rows, "n_categories": self.n_categories,
                "n_patients": int(len(np.unique(self.patient))),
                "n_rows_in_no_category": int((self.code == NO_CATEGORY).sum()),
                "acquisition_factor": self.acquisition_factor,
                "categories": list(self.categories),
                "category_counts": [int(c) for c in self.counts],
                "n_encoders": len(self.encoders), "n_pixel_baselines": len(self.pixels),
                "n_untrained": len(self.untrained), "note": self.note}


@dataclass(frozen=True)
class Contrasts:
    """The upper-triangle entries each hypothesis is read on.

    An entry is a pair of categories. ``plane_change`` holds the pairs that change the plane with
    the acquisition fixed and ``acquisition_change`` the pairs that change the acquisition with the
    plane fixed, so the two are disjoint and neither contains the pairs where both differ. Those
    doubly differing pairs are the majority of the matrix and they are excluded on purpose: a pair
    that changes both factors cannot be attributed to either.

    ``different_plane`` and ``different_acquisition`` are the same information as indicators over
    every entry, which is what the regression needs. The regression and the two means therefore
    answer the same question on different footing: the means use only the clean single-factor pairs,
    the regression uses every pair and lets the doubly differing ones carry both terms.
    """

    plane_change: np.ndarray
    acquisition_change: np.ndarray
    different_plane: np.ndarray
    different_acquisition: np.ndarray
    subsets: dict

    def counts(self) -> dict:
        return {"plane_change_same_acquisition": int(self.plane_change.sum()),
                "acquisition_change_same_plane": int(self.acquisition_change.sum()),
                "both_factors_differ": int((self.different_plane.astype(bool)
                                            & self.different_acquisition.astype(bool)).sum()),
                "total": int(len(self.plane_change))}


class Geometry:
    """H.0, H.1 and H.2 on the cross-validated distances between category centroids."""

    def __init__(self, config: Config | None = None, prescale: str = "standardise"):
        self.config = config or Config()
        self.probes = self.config.probes
        self.prescale = prescale
        self.sampler = Resampler(groups=self.probes.jackknife_groups, seed=self.probes.seed,
                                 half_samples=self.probes.half_samples)

    # ---- the cohorts ---------------------------------------------------------------------------

    def _coded(self, cells: np.ndarray, categories: list) -> np.ndarray:
        index = {name: position for position, name in enumerate(categories)}
        return np.array([index.get(cell, NO_CATEGORY) for cell in cells], dtype=np.int64)

    def _reduced(self, name: str, block: np.ndarray, width: int,
                 rows: np.ndarray | None) -> np.ndarray:
        """One encoder's whitened components, decomposed on the rows the analysis will use.

        The released geometry code scales the components by ``sqrt(n - 1)`` where
        :class:`ReleaseSpace` scales by ``sqrt(n)``. The difference is one global factor on the
        whole matrix, the cross-validated distance is bilinear in it, and every vector is then
        divided by its own mean entry, so the factor cancels exactly and the base's decomposition
        is used rather than a second copy of it.
        """
        space = ReleaseSpace(self.config, width=width, prescale=self.prescale)
        return space.build(name, block, rows).matrix(whitened=True)

    def fetal_planes(self, cohort: CohortLabels, cache: Path, baselines: Path | None = None,
                     rows: np.ndarray | None = None, width: int | None = None,
                     encoders: list | None = None) -> CategorySpace:
        """The 17 scanner by plane categories, the encoders in ``cache`` and the baselines.

        ``cohort`` carries the restriction and the category list, so the catch-all scanner and the
        minimum cell size are settled before this is called and cannot be settled differently here.

        The pixel and untrained baselines are already in the cohort's kept coordinates, unlike the
        encoder caches which hold all 12,400 stored rows, so ``keep`` is passed for the one and not
        for the other. Getting that backwards misaligns a baseline against the labels by 342 rows
        and produces a plausible-looking number, which is why the two loads are written out
        separately instead of sharing a branch.

        ``encoders`` defaults to every encoder in the cache. It is a parameter because the caches
        on different machines hold different subsets of the 26 encoders, so a result that does not
        record which names it averaged over is not comparable with another.
        """
        width = self.probes.width if width is None else width
        cache = Path(cache)
        code = self._coded(cohort.cells, cohort.categories)
        patient = np.asarray(cohort.patient)
        if rows is not None:
            code, patient = code[rows], patient[rows]

        if encoders is None:
            encoders = sorted(path.name[2:-4] for path in cache.glob("E_*.npy"))
        spaces = {}
        for name in encoders:
            block = np.load(cache / ("E_%s.npy" % name))
            spaces[name] = self._reduced(name, block[cohort.keep], width, rows)

        pixels, untrained = [], []
        if baselines is not None:
            baselines = Path(baselines)
            if (baselines / "pixels32.npy").exists():
                pixels.append("downsampled_images")
                spaces["downsampled_images"] = self._reduced(
                    "downsampled_images", np.load(baselines / "pixels32.npy"), width, rows)
            for path in sorted((baselines / "rand").glob("E_*.npy")):
                name = "random_%s" % path.stem[2:]
                untrained.append(name)
                spaces[name] = self._reduced(name, np.load(path), width, rows)

        return CategorySpace(
            spaces=spaces, encoders=list(encoders), pixels=pixels, untrained=untrained,
            code=code, patient=patient, categories=list(cohort.categories),
            counts=np.array([float((code == position).sum())
                             for position in range(len(cohort.categories))]),
            acquisition=np.array([name.split("|")[0] for name in cohort.categories], dtype=object),
            plane=np.array([name.split("|")[1] for name in cohort.categories], dtype=object),
            acquisition_factor="scanner",
            note="the paper cohort: the catch-all scanner is excluded, the space is decomposed on "
                 "every kept row, and the rows whose cell is below the minimum stay in the "
                 "decomposition but enter no centroid")

    def african(self, cache: Path, width: int = EXTERNAL_WIDTH,
                min_cell: int = EXTERNAL_MIN_CELL, rows: np.ndarray | None = None,
                encoders: list | None = None) -> CategorySpace:
        """The five-country cohort, where the acquisition factor is the centre rather than a device.

        The centre is a country and nothing in the release records which machine produced an image,
        so this arm cannot separate the scanner from everything else that differs between a clinic
        in Algeria and one in Malawi. It is reported because the FETAL PLANES result would be a
        single-cohort result without it, and labelled for what it is rather than as a scanner
        contrast.

        The released loader also accepted a pixel-spacing tercile as the acquisition factor, for the
        UCL cohort, where spacing tracks fetal size because an operator zooms out for a larger
        structure. That factor partly encodes gestational age and therefore anatomy, which is the
        likeliest reason UCL inverts the ordering seen here, and it is not ported: a confounded
        acquisition factor is not the same measurement and does not belong under the same method.
        """
        cache = Path(cache)
        with np.load(cache / "frames.npz", allow_pickle=True) as stored:
            plane = np.array([str(value) for value in stored["plane"]])
            patient = np.array([str(value) for value in stored["patient"]])
            centre = np.array([str(value) for value in stored["centre"]])
        cells = np.array(["%s|%s" % (one, other) for one, other in zip(centre, plane)])
        categories = sorted(cell for cell in np.unique(cells) if (cells == cell).sum() >= min_cell)
        code = self._coded(cells, categories)
        if rows is not None:
            code, patient = code[rows], patient[rows]

        if encoders is None:
            encoders = sorted(path.name[2:-4] for path in cache.glob("E_*.npy"))
        spaces = {name: self._reduced(name, np.load(cache / ("E_%s.npy" % name)), width, rows)
                  for name in encoders}
        return CategorySpace(
            spaces=spaces, encoders=list(encoders), pixels=[], untrained=[],
            code=code, patient=patient, categories=categories,
            counts=np.array([float((code == position).sum())
                             for position in range(len(categories))]),
            acquisition=np.array([name.split("|")[0] for name in categories], dtype=object),
            plane=np.array([name.split("|")[1] for name in categories], dtype=object),
            acquisition_factor="centre",
            note="the space is decomposed on every row of the cohort; rows outside a retained "
                 "category enter no centroid. The centre is a country, not a device")

    # ---- the entries ---------------------------------------------------------------------------

    def contrasts(self, setup: CategorySpace) -> Contrasts:
        """The single-factor entries, the two indicators and the named deletion subsets."""
        left, right = np.triu_indices(setup.n_categories, k=1)
        same_acquisition = setup.acquisition[left] == setup.acquisition[right]
        same_plane = setup.plane[left] == setup.plane[right]
        return Contrasts(
            plane_change=same_acquisition & ~same_plane,
            acquisition_change=same_plane & ~same_acquisition,
            different_plane=(~same_plane).astype(float),
            different_acquisition=(~same_acquisition).astype(float),
            subsets=self._subsets(setup, left, right))

    def _subsets(self, setup: CategorySpace, left: np.ndarray, right: np.ndarray) -> dict:
        """Which entries survive each deletion, keyed by a name a result file can carry.

        A subset is a property of the categories, not of the rows, so it is built once and reused
        by every draw and every jackknife replicate. An entry survives only when BOTH of its
        categories do, which is the whole content of the ``&`` below and the one place a deletion
        subset is easy to get wrong: masking the category list rather than the entry list keeps
        pairs that straddle the deletion.
        """
        out = {"all": np.ones(len(left), dtype=bool)}
        for level in sorted(set(setup.acquisition.tolist())):
            if level not in DROPPED_ACQUISITION:
                continue
            kept = setup.acquisition != level
            out["without_%s" % level.replace(" ", "_")] = kept[left] & kept[right]
        if CATCH_ALL in set(setup.plane.tolist()):
            kept = setup.plane != CATCH_ALL
            out["without_plane_%s" % CATCH_ALL] = kept[left] & kept[right]
            for level in DROPPED_ACQUISITION:
                key = "without_%s" % level.replace(" ", "_")
                if key in out:
                    out["%s_and_plane_%s" % (key, CATCH_ALL)] = (
                        out[key] & out["without_plane_%s" % CATCH_ALL])
        return out

    # ---- the distances -------------------------------------------------------------------------

    def _halvings(self, code: np.ndarray, patient: np.ndarray, n_splits: int,
                  seed: int) -> list:
        """``n_splits`` partitions into two patient-disjoint, category-stratified parts.

        Patient-disjoint because two halves that share a patient share noise, and the estimator
        stops being unbiased the moment they do. Category-stratified because an unstratified half
        can lose a small category entirely, and a category absent from one half contributes nothing
        but a NaN row to that split's centroid matrix.
        """
        from sklearn.model_selection import StratifiedGroupKFold

        ignored = np.zeros((len(code), 1))
        out = []
        for replicate in range(n_splits):
            splitter = StratifiedGroupKFold(n_splits=2, shuffle=True,
                                            random_state=seed + replicate)
            out.append([held for _, held in splitter.split(ignored, code, groups=patient)])
        return out

    @staticmethod
    def centroids(matrix: np.ndarray, code: np.ndarray, n_categories: int,
                  rows: np.ndarray) -> np.ndarray:
        """Category means over ``rows``, NaN for a category with no row in them."""
        out = np.full((n_categories, matrix.shape[1]), np.nan, dtype=np.float64)
        picked = code[rows]
        for category in range(n_categories):
            chosen = rows[picked == category]
            if len(chosen):
                out[category] = matrix[chosen].mean(0)
        return out

    @staticmethod
    def cross_validated_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """The inner product of the two halves' difference vectors, over the upper triangle."""
        rows, cols = np.triu_indices(len(left), k=1)
        return np.einsum("ij,ij->i", left[rows] - left[cols], right[rows] - right[cols])

    @staticmethod
    def normalise(vector: np.ndarray) -> np.ndarray:
        """Divide a distance vector by its own mean entry.

        Without this the consensus over models is dominated by whichever model has the largest
        norms, and the question here is about the shape of the geometry rather than its scale. The
        guard on a near-zero mean is not decoration: the estimator is signed, so a vector whose
        entries cancel has a mean near zero and dividing by it would turn rounding into structure.
        """
        mean = float(np.nanmean(vector))
        return vector / mean if abs(mean) > 1e-12 else vector

    def deletions(self, setup: CategorySpace, groups: int, rows: np.ndarray | None = None):
        """Yield the kept row indices for each deleted patient group.

        The groups are packed over the WHOLE cohort and then intersected with ``rows``, which is
        why :meth:`Resampler.leave_one_group_out` is not used here even though it is the same loop.
        That method packs the groups over the rows it is given, which is correct on the full cohort
        and wrong inside a balanced draw: the packing is by frame count, a draw holds a different
        frame count per patient, so repacking would delete a different set of patients in every draw
        and the replicates would stop being twenty deletions of one partition. On the full cohort,
        where ``rows`` is every row, this loop and that method agree exactly.
        """
        rows = np.arange(setup.n_rows) if rows is None else np.asarray(rows)
        labels = setup.patient[rows]
        for block in self.sampler.patient_groups(setup.patient, groups=groups):
            kept = rows[~np.isin(labels, block)]
            if len(kept) >= MINIMUM_KEPT_FRACTION * len(rows):
                yield kept

    def distances(self, setup: CategorySpace, rows: np.ndarray | None, n_splits: int,
                  seed: int) -> dict:
        """One normalised distance vector per model, averaged over ``n_splits`` halvings.

        Every model is read on the same halvings, which is what makes two models comparable at all:
        a split that happens to separate a small category badly moves every model's vector the same
        way, and a per-model split would turn that shared noise into apparent disagreement.
        """
        rows = np.arange(setup.n_rows) if rows is None else np.asarray(rows)
        code, patient = setup.code[rows], setup.patient[rows]
        halvings = self._halvings(code, patient, n_splits, seed)
        out = {}
        for name, matrix in setup.spaces.items():
            restricted = matrix[rows]
            draws = [self.cross_validated_distance(
                self.centroids(restricted, code, setup.n_categories, parts[0]),
                self.centroids(restricted, code, setup.n_categories, parts[1]))
                for parts in halvings]
            out[name] = self.normalise(np.nanmean(draws, axis=0))
        return out

    # ---- the regression ------------------------------------------------------------------------

    @staticmethod
    def _standardised(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        spread = values.std()
        return (values - values.mean()) / spread if spread > 0 else values - values.mean()

    def regression(self, vector: np.ndarray, different_plane: np.ndarray,
                   different_acquisition: np.ndarray) -> dict:
        """Both standardised coefficients and the share of variance the two terms explain.

        Standardised rather than raw because the two regressors are indicators with different
        marginal frequencies, and a raw coefficient would then be partly a statement about how many
        pairs change the plane. On the standardised scale the two coefficients are directly
        comparable, which is the comparison H.1 makes.

        Non-finite entries are dropped rather than imputed. An entry is non-finite when one of its
        categories was missing from a half in every split, so the fit is over the entries that were
        actually measured and the number of them is reported beside the coefficients.
        """
        measured = np.isfinite(vector)
        target = self._standardised(np.asarray(vector, dtype=np.float64)[measured])
        design = np.column_stack([np.ones(int(measured.sum())),
                                  self._standardised(np.asarray(different_plane)[measured]),
                                  self._standardised(np.asarray(different_acquisition)[measured])])
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ beta
        total = float(((target - target.mean()) ** 2).sum())
        return {"plane": float(beta[1]), "acquisition": float(beta[2]),
                "r2": 1.0 - float((residual ** 2).sum()) / total if total > 0 else float("nan"),
                "n_entries": int(measured.sum())}

    # ---- H.1 and H.2 ---------------------------------------------------------------------------

    @staticmethod
    def _two_means(vector: np.ndarray, keep: np.ndarray, contrasts: Contrasts) -> tuple:
        return (float(np.nanmean(vector[keep & contrasts.plane_change])),
                float(np.nanmean(vector[keep & contrasts.acquisition_change])))

    def plane_against_acquisition(self, setup: CategorySpace, n_splits: int = SPLITS,
                                  seed: int | None = None, groups: int | None = None) -> dict:
        """H.1 and H.2 per model, with a patient jackknife on the difference.

        The interval is on the DIFFERENCE and is taken through :meth:`Resampler.paired`, not by
        differencing two finished intervals. Deleting a patient group moves both means together,
        and that cancellation is most of the precision; two marginal intervals subtracted would
        report an interval several times too wide and would hide a real gap.

        ``n_with_interval_excluding_zero`` counts the models whose interval excludes zero and is
        the count to read. ``n_with_acquisition_change_larger`` counts the models whose point
        difference merely has the right sign, which is the released statistic and is kept beside it
        because the published sentence is phrased that way; a sign is not a finding on its own.
        """
        seed = self.probes.seed if seed is None else int(seed)
        groups = self.sampler.groups if groups is None else int(groups)
        contrasts = self.contrasts(setup)

        full = self.distances(setup, None, n_splits, seed)
        replicates = [self.distances(setup, kept, replicate_splits(n_splits), seed)
                      for kept in self.deletions(setup, groups)]

        out = {"design": {"n_splits": n_splits, "n_replicate_splits": replicate_splits(n_splits),
                          "n_jackknife_groups": groups, "n_replicates": len(replicates),
                          "seed": seed},
               "entry_counts": contrasts.counts(), "subsets": {}}

        for name, keep in contrasts.subsets.items():
            if (keep & contrasts.plane_change).sum() < 2 or (
                    keep & contrasts.acquisition_change).sum() < 2:
                out["subsets"][name] = {"skipped": "fewer than two entries in one arm"}
                continue
            per_model = {}
            for model, vector in full.items():
                plane_mean, acquisition_mean = self._two_means(vector, keep, contrasts)
                paired = [self._two_means(replicate[model], keep, contrasts)
                          for replicate in replicates]
                interval = self.sampler.paired(acquisition_mean, plane_mean,
                                               [pair[1] for pair in paired],
                                               [pair[0] for pair in paired])
                per_model[model] = {
                    "plane_change_same_acquisition": plane_mean,
                    "acquisition_change_same_plane": acquisition_mean,
                    "acquisition_minus_plane": acquisition_mean - plane_mean,
                    "acquisition_minus_plane_interval": interval.as_dict(),
                    "interval_excludes_zero": not interval.includes_zero,
                    "regression_on_subset_entries": self.regression(
                        vector[keep], contrasts.different_plane[keep],
                        contrasts.different_acquisition[keep]),
                    "regression_on_all_entries_for_contrast": self.regression(
                        vector, contrasts.different_plane, contrasts.different_acquisition)}
            out["subsets"][name] = {"n_entries": int(keep.sum()), "per_model": per_model,
                                    "groups": self._group_means(setup, per_model)}
        return out

    @staticmethod
    def _group_means(setup: CategorySpace, per_model: dict) -> dict:
        """Collapse the per-model numbers into one row per group of models."""
        out = {}
        for group in GROUPS:
            members = [name for name in setup.members(group) if name in per_model]
            if not members:
                continue
            rows = [per_model[name] for name in members]
            differences = [row["acquisition_minus_plane"] for row in rows]
            fits = [row["regression_on_subset_entries"] for row in rows]
            out[group] = {
                "n_models": len(members),
                "n_with_acquisition_change_larger": int(sum(1 for d in differences if d > 0)),
                "n_with_interval_excluding_zero": int(sum(1 for row in rows
                                                          if row["interval_excludes_zero"])),
                "mean_acquisition_minus_plane": float(np.mean(differences)),
                "mean_plane_change": float(np.mean(
                    [row["plane_change_same_acquisition"] for row in rows])),
                "mean_acquisition_change": float(np.mean(
                    [row["acquisition_change_same_plane"] for row in rows])),
                "mean_standardised_plane": float(np.mean([fit["plane"] for fit in fits])),
                "mean_standardised_acquisition": float(np.mean(
                    [fit["acquisition"] for fit in fits])),
                "n_with_standardised_acquisition_larger": int(sum(
                    1 for fit in fits if fit["acquisition"] > fit["plane"]))}
        return out

    # ---- H.0: the balanced design ---------------------------------------------------------------

    def balanced_rows(self, setup: CategorySpace, per_category: int,
                      seed: int) -> tuple:
        """Draw ``per_category`` rows from every category, keeping patients whole where they fit.

        Within a category the patients are taken in a shuffled order and taken entire until the next
        one would overshoot the target, and only the final patient is cut. Whole patients matter
        because a patient contributes several frames of the same anatomy on the same machine, so
        drawing rows independently would put near-duplicate frames on both sides of the later
        patient-disjoint halving and the cross-validated distance would stop being cross-validated.
        The number of cut patients is returned per draw, because the final cut is the one place
        where the design still splits a patient across the kept and dropped rows.

        A category with fewer rows than the target contributes all of them and is named in
        ``categories_below_target``. The design statement is then false for that draw and the size
        term is no longer constant, which the size block reports rather than hiding.
        """
        rng = np.random.default_rng(seed)
        chosen, cut_patients, short = [], 0, {}
        for category in np.unique(setup.code[setup.code >= 0]):
            pool = np.flatnonzero(setup.code == category)
            if len(pool) < per_category:
                short[int(category)] = int(len(pool))
                chosen.append(pool)
                continue
            by_patient: dict = {}
            for row in pool:
                by_patient.setdefault(setup.patient[row], []).append(row)
            order = list(by_patient)
            rng.shuffle(order)
            taken: list = []
            for person in order:
                rows = np.asarray(by_patient[person])
                if len(taken) + len(rows) <= per_category:
                    taken.extend(rows.tolist())
                elif len(taken) < per_category:
                    taken.extend(rng.choice(rows, size=per_category - len(taken),
                                            replace=False).tolist())
                    cut_patients += 1
                if len(taken) == per_category:
                    break
            chosen.append(np.asarray(sorted(taken)))
        rows = np.concatenate(chosen)
        return rows, {"n_rows": int(len(rows)), "n_cut_patients": int(cut_patients),
                      "categories_below_target": short}

    def size_term(self, setup: CategorySpace, rows: np.ndarray, vectors: dict) -> dict:
        """What the size confound is worth on these rows.

        Under balance this is a statement about the construction rather than a measurement: the
        counts are equal, so ``1/n_i + 1/n_j`` has zero variance and a rank correlation against it
        has no defined value. Reporting ``None`` is the result. Reporting zero instead would read as
        "measured and found absent" when the truth is "removed by construction", and those are
        different claims.
        """
        left, right = np.triu_indices(setup.n_categories, k=1)
        counts = np.array([float((setup.code[rows] == position).sum())
                           for position in range(setup.n_categories)])
        term = 1.0 / counts[left] + 1.0 / counts[right]
        distinct = int(len(np.unique(np.round(term, 12))))
        out = {"counts_min": float(counts.min()), "counts_max": float(counts.max()),
               "size_term_unique_values": distinct, "size_term_variance": float(np.var(term))}
        if distinct == 1:
            out["spearman_with_size_term"] = None
            out["reading"] = ("the size term is constant at %.6f, so the confound is removed by "
                              "construction and the correlation is undefined" % float(term[0]))
        else:
            from scipy.stats import spearmanr

            out["spearman_with_size_term"] = {
                name: float(spearmanr(vector, term).statistic)
                for name, vector in vectors.items()}
            out["reading"] = ("some categories fell short of the target, so the term still varies "
                              "and the correlation is a measurement again")
        return out

    def balanced_draw(self, setup: CategorySpace, rows: np.ndarray, contrasts: Contrasts,
                      n_splits: int, seed: int, design: dict) -> dict:
        """H.1, H.2 and both regressions on one balanced draw, in every subset.

        No jackknife here. This is the quantity the jackknife is taken over, and keeping the two
        apart is what lets :meth:`balanced_coefficients` reuse it for the point value and for every
        deletion without recomputing anything twice.
        """
        vectors = self.distances(setup, rows, n_splits, seed)
        out = {"design": design, "size_term": self.size_term(setup, rows, vectors), "subsets": {}}
        for name, keep in contrasts.subsets.items():
            if (keep & contrasts.plane_change).sum() < 2 or (
                    keep & contrasts.acquisition_change).sum() < 2:
                out["subsets"][name] = {"skipped": "fewer than two entries in one arm"}
                continue
            per_model = {}
            for model, vector in vectors.items():
                plane_mean, acquisition_mean = self._two_means(vector, keep, contrasts)
                per_model[model] = {
                    "plane_change_same_acquisition": plane_mean,
                    "acquisition_change_same_plane": acquisition_mean,
                    "acquisition_minus_plane": acquisition_mean - plane_mean,
                    "regression_on_subset_entries": self.regression(
                        vector[keep], contrasts.different_plane[keep],
                        contrasts.different_acquisition[keep]),
                    "regression_on_all_entries_for_contrast": self.regression(
                        vector, contrasts.different_plane, contrasts.different_acquisition)}
            out["subsets"][name] = {"n_entries": int(keep.sum()), "per_model": per_model}
        return out

    def _coefficients(self, setup: CategorySpace, draw: dict, subsets: tuple) -> dict:
        """The group-mean coefficients and the two group differences, from one draw's result.

        The differences are what the H.0 question reduces to. "Pretraining organises the geometry by
        acquisition" is a claim about the gap between the encoders and an untrained network, not
        about the encoders' own coefficient, which an untrained convolutional stack already carries
        a good share of.
        """
        out: dict = {}
        for subset in subsets:
            block = draw["subsets"].get(subset)
            if not block or "per_model" not in block:
                continue
            here: dict = out.setdefault(subset, {})
            means: dict = {}
            for group in GROUPS:
                members = [name for name in setup.members(group) if name in block["per_model"]]
                if not members:
                    continue
                for term in TERMS:
                    means[(group, term)] = float(np.mean(
                        [block["per_model"][name]["regression_on_subset_entries"][term]
                         for name in members]))
                    here.setdefault(group, {})[term] = means[(group, term)]
            for term in TERMS:
                for other in ("untrained", "pixels"):
                    if ("encoders", term) in means and (other, term) in means:
                        here.setdefault("encoders_minus_%s" % other, {})[term] = (
                            means[("encoders", term)] - means[(other, term)])
        return out

    @staticmethod
    def combine(point: float, patient_errors: list, over_draws: list) -> dict:
        """One row: the point value, the two variance components, and the combined interval.

        ``patient_se`` is the mean over draws of the within-draw jackknife standard error and does
        not shrink with more draws; ``draw_se`` is the standard error of the mean over draws and
        does. Adding them in quadrature assumes they are independent, which they are not exactly,
        because every draw is taken from the same patients. The dependence is positive, so the
        combined interval is conservative rather than optimistic, and saying so here is worth more
        than a correction nobody could check.
        """
        within = [value for value in patient_errors
                  if value is not None and np.isfinite(value)]
        across = np.asarray([value for value in over_draws if np.isfinite(value)], dtype=float)
        patient_se = float(np.mean(within)) if within else float("nan")
        draw_se = (float(across.std(ddof=1) / np.sqrt(len(across))) if len(across) > 1 else 0.0)
        combined = float(np.sqrt(np.nansum([patient_se ** 2, draw_se ** 2])))
        return {"point": float(point), "patient_se": patient_se, "draw_se": draw_se,
                "combined_se": combined,
                "ci95": [float(point - 1.96 * combined), float(point + 1.96 * combined)],
                "excludes_zero": bool(abs(point) > 1.96 * combined),
                "n_draws": int(len(across))}

    def balanced_coefficients(self, setup: CategorySpace, draws: int = BALANCED_DRAWS,
                              per_category: int = PER_CATEGORY, n_splits: int = SPLITS,
                              seed: int | None = None, groups: int | None = None,
                              subsets: tuple = H0_SUBSETS, progress=None) -> dict:
        """H.0: the balanced coefficients with the patient jackknife nested inside the draws.

        ``draws`` times ``1 + groups`` evaluations of the whole balanced analysis, which is the cost
        of having both variance components rather than one.

        The patient groups are packed once, over the whole cohort, and then intersected with each
        draw. Repacking them inside each draw would be the obvious thing and would be wrong: the
        packing is by frame count, a draw holds a different frame count per patient, so every draw
        would delete a different set of patients and the twenty replicates would no longer be twenty
        deletions of the same partition. The patient component would then mix patient variability
        with variability in how the partition came out.
        """
        seed = self.probes.seed if seed is None else int(seed)
        groups = self.sampler.groups if groups is None else int(groups)
        contrasts = self.contrasts(setup)

        design: list = []
        per_draw: list = []
        patient_errors: list = []
        for index in range(draws):
            rows, drawn = self.balanced_rows(setup, per_category, seed + index)
            point = self._coefficients(
                setup, self.balanced_draw(setup, rows, contrasts, n_splits, seed + index, drawn),
                subsets)
            replicates = []
            for kept in self.deletions(setup, groups, rows):
                replicates.append(self._coefficients(
                    setup,
                    self.balanced_draw(setup, kept, contrasts, n_splits, seed + index,
                                       {"n_rows": int(len(kept)), "n_cut_patients": None,
                                        "categories_below_target": {}}),
                    subsets))
            errors = {}
            for subset, per_group in point.items():
                for group, terms in per_group.items():
                    for term, value in terms.items():
                        series = [replicate[subset][group][term] for replicate in replicates
                                  if subset in replicate and group in replicate[subset]]
                        errors.setdefault(subset, {}).setdefault(group, {})[term] = (
                            Resampler.jackknife(value, series).standard_error)
            drawn["n_jackknife_replicates"] = len(replicates)
            design.append(drawn)
            per_draw.append(point)
            patient_errors.append(errors)
            if progress is not None:
                progress(index, drawn)

        out = {"design": {"per_category": per_category, "n_draws": draws, "n_splits": n_splits,
                          "n_jackknife_groups": groups, "seed": seed,
                          "subsets_summarised": list(subsets), "per_draw": design},
               "entry_counts": contrasts.counts(), "subsets": {}}
        for subset in per_draw[0]:
            for group in per_draw[0][subset]:
                for term in per_draw[0][subset][group]:
                    over_draws = [draw[subset][group][term] for draw in per_draw]
                    within = [draw[subset][group][term] for draw in patient_errors]
                    out["subsets"].setdefault(subset, {}).setdefault(group, {})[term] = (
                        self.combine(float(np.mean(over_draws)), within, over_draws))
        return out

    # ---- the African arm -----------------------------------------------------------------------

    def external_difference(self, setup: CategorySpace, n_splits: int = SPLITS,
                            seed: int | None = None, groups: int | None = None) -> dict:
        """The H.2 group means on a cohort with nothing subsampled, with a plain patient jackknife.

        Nothing is balanced here, so there is no draw component and no nesting: the only variance
        component is the patient one. Reusing :meth:`balanced_coefficients` with a single draw would
        report a ``draw_se`` of zero and invite a reader to treat the two cohorts' intervals as the
        same construction, which they are not.
        """
        seed = self.probes.seed if seed is None else int(seed)
        groups = self.sampler.groups if groups is None else int(groups)
        contrasts = self.contrasts(setup)

        def group_means(rows: np.ndarray | None, splits: int) -> dict:
            vectors = self.distances(setup, rows, splits, seed)
            keep = contrasts.subsets["all"]
            out = {}
            for group in GROUPS:
                members = [name for name in setup.members(group) if name in vectors]
                if not members:
                    continue
                differences = []
                for name in members:
                    plane_mean, acquisition_mean = self._two_means(vectors[name], keep, contrasts)
                    differences.append(acquisition_mean - plane_mean)
                out[group] = float(np.mean(differences))
            for other in ("untrained", "pixels"):
                if "encoders" in out and other in out:
                    out["encoders_minus_%s" % other] = out["encoders"] - out[other]
            return out

        point = group_means(None, n_splits)
        replicates = [group_means(kept, replicate_splits(n_splits))
                      for kept in self.deletions(setup, groups)]
        return {"design": {"n_splits": n_splits,
                           "n_replicate_splits": replicate_splits(n_splits),
                           "n_jackknife_groups": groups, "n_replicates": len(replicates),
                           "seed": seed},
                "entry_counts": contrasts.counts(),
                "acquisition_minus_plane": {
                    group: self._interval(value, [replicate[group] for replicate in replicates
                                                  if group in replicate])
                    for group, value in point.items()}}

    @staticmethod
    def _interval(point: float, replicates: list) -> dict:
        got: Interval = Resampler.jackknife(point, replicates)
        record = got.as_dict()
        record["excludes_zero"] = not got.includes_zero
        return record

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class GeometryAnalysis(Analysis):
    """Whether the category geometry is organised by the anatomical plane or by the acquisition."""
    name = "geometry"
    design = "Whether the category geometry is organised by the anatomical plane or by the acquisition."
    requires = Requirements(
        columns=("plane", "machine", "patient"),
        min_encoders=2,
        description="geometry needs plane/machine/patient for category centroid distances"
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
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--balanced", action="store_true",
                            help="Use balanced category design (default: True)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": self.cohort,
            "balanced": self.balanced,
            "note": "Category geometry - anatomical vs acquisition organisation",
            "hypotheses": ["H.1: plane change with acquisition fixed", 
                          "H.2: acquisition change with plane fixed",
                          "H.0: balanced design"],
        }
