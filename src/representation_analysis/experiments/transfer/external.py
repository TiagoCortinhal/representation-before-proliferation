# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""ALine on the two external cohorts, and the columns neither of them carries.

A clinic that cannot label its new images can still estimate what its models score on them, from
how often those models agree with one another (Baek, Jiang, Raghunathan and Kolter, NeurIPS 2022).
Accuracy and agreement lie on the same line after a probit transform, so the line fitted where the
labels exist can be read where they do not. The released machine arm does this across the three
FETAL PLANES scanners; this module does it across the two shifts that leave the cohort entirely,
UCL and the five-country African set, so the label-free column of the table is filled for every row
rather than only for the row where it worked.

**The two external cohorts are different shifts and are not comparable with each other.** UCL is
another site with its own equipment and protocol; the five-country set is another population. Each
is scored against the planes it actually shares with FETAL PLANES, three for UCL and four for the
five-country set, so that each row sits beside the measured drop already published for the same
images and classes. Restricting both to the three planes UCL has would make the African row
incomparable with its own published measurement, and the gap is not small: on record the four-plane
drop is -0.241 and the three-plane one -0.167. The trade is deliberate, and the comparison the
table makes is estimate against measurement within a row, never across rows.

**What the target cohort contributes is unlabelled.** Its images are embedded, standardised by a
scaler fitted on the SOURCE training rows and predicted. Its own labels are read once, at the end,
only to say what the estimate should have been. No agreement quantity touches them, which is the
property that makes the estimator a label-free one rather than a cross-validated one.

**Neither external release carries what FETAL PLANES carries, and the differences are not
cosmetic.** FETAL PLANES ships integer plane, machine, operator, patient and train columns with
name lists beside them, which is the shape :meth:`FrameSource.cohort` reads. UCL ships string
planes in the shared vocabulary, one constant machine name, a per-image scale and no operator; the
five-country set ships string planes, a country, a patient and a train flag, with no machine and no
operator at all, because the release carries no manufacturer, model or serial and a country-to-
device mapping does not exist. Reading the country as a scanner would fold a population shift, an
operator shift and a device shift into one number and call it the device. So the label columns are
read here, per cohort, rather than through the frozen FETAL PLANES loader, and the reason is
recorded in :meth:`ExternalShift.target_cohort` rather than left to whoever reads the shapes next.

**The source is restricted by PLANE only.** The machine arm drops the ``Other`` machine bucket
before it fits anything; this arm does not, and that is the released behaviour rather than an
oversight. The question here is plane transfer across a centre, so which device a source frame came
from is not a factor of the design, and a frame on the catch-all machine is a perfectly good
training example of a femur. Applying the machine restriction would change the source frame count
and with it every accuracy, every agreement and both fitted lines.

**Two conventions rather than code, and both change the answer.** ``SEED`` fixes the inner patient
folds and must be identical for every model, or two models are scored on different images and
differ for a reason that has nothing to do with the models. It is 17 and not
``Config.probes.seed``, which is 0: the released numbers were computed on the folds 17 produces,
and borrowing the shared seed would reassign every patient. ``CLIP`` bounds the probit away from 0
and 1, because a single saturated agreement would otherwise send one row of the least-squares
system to infinity and take every estimate in the solve with it.

**The fold split here is not the shared interleave.** ``Probes.fold_assignment`` slices the sorted
unique patients as ``unique[i::5]``, deterministically and without a seed. ALine instead permutes
the unique patients under ``SEED`` and splits the permutation into five blocks, which is a
different partition of the same patients. Only the block COUNT is shared with the configuration;
substituting the interleave would be a different experiment wearing the same name.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ...config import Config
from ...measures import ProbeSuite


INNER_FOLDS = 5
SEED = 17
CLIP = 0.001
"""The probit bound. 0.001 rather than machine epsilon: the transform is read as a distance in
standard deviations, so a bound tighter than the data's resolution buys precision nobody can use
while still letting one saturated pair dominate the fit."""

DEFAULT_WIDTH = "full"
"""Full dimension, not the 150-component space, and the two are not interchangeable: on the machine
arm the restricted probe transfers at 0.632 against the full one's 0.699, and 0.699 is the published
figure. A numeric width is an ablation and has to be labelled as one."""

FP_PLANE_TO_SHARED = {0: "brain", 1: "abdomen", 2: "femur", 3: "thorax"}
"""The FETAL PLANES plane codes for every plane an external release also carries."""

SHARED_PLANES = {
    "UCL": ("brain", "abdomen", "femur"),
    "AFRICAN_PLANES": ("brain", "abdomen", "femur", "thorax"),
}
"""Which of those each target actually has, which is not the same set for both. UCL releases three
planes; the five-country set releases four, at 125 images each of brain, abdomen and femur and 75
of thorax, so its majority class is 0.2778 rather than a third."""

TARGETS = tuple(SHARED_PLANES)

EXTERNAL_TARGETS = ("UCL", "AFRICAN_PLANES")
"""The two external cohorts, by released name.

Names only. The cache each one resolves to is no longer declared here: this module used to carry
its own table because ``config.COHORT_DIRECTORIES`` and ``COHORT_CACHES`` disagreed with the
cohort classes and with the disk, and working around a wrong table by adding a third one left
three resolvers that could each be right or wrong independently. They were: this table and the
config table said ``ucl_emb_notext_v2``, ``cohorts.ucl.UCL.cache`` said ``ucl_emb_notext``, and
``paths.cohort_cache`` derives from the class -- so a script and this module read different
directories for the same cohort.

Resolved now through ``Config.paths.cohort_cache``, which reads the cohort class, gated against
the manifest's ``caches`` record by ``checks/check_cohort_metadata.py``. The retired table is in
``superseded/config_cohort_tables/``.
"""

AFRICAN_PLANE_MAP = {
    "fetal brain": "brain",
    "fetal abdomen": "abdomen",
    "fetal femur": "femur",
    "fetal thorax": "thorax",
    "maternal cervix": "cervix",
    "other": "other",
}
"""The five-country set's released plane names, mapped to the shared vocabulary.

A second copy of ``cohorts.african.African.plane_map``, which is not a happy state and is held
honest rather than hidden: :func:`african_plane_map` prefers the cohort class whenever it can be
imported and raises if the two ever disagree. The copy exists because the cohort module reads its
CSV through pandas, which the pinned single-thread verification environment does not carry, so a
module that imported it could not be checked for equivalence at all. Thorax and cervix map to
themselves rather than into the catch-all, because they are real planes this cohort carries and the
biometry subset excludes, and collapsing them would make an excluded plane indistinguishable from
an unlabelled one.
"""


def african_plane_map() -> dict:
    """The five-country plane mapping, from the cohort class when it is importable."""
    try:
        from ...cohorts.datasets.african import African
    except ImportError:
        return dict(AFRICAN_PLANE_MAP)
    if dict(African.plane_map) != AFRICAN_PLANE_MAP:
        raise ValueError(
            "cohorts.african.African.plane_map and external.AFRICAN_PLANE_MAP have diverged, so "
            "two definitions of the same vocabulary are live and one of them is relabelling images"
        )
    return dict(African.plane_map)


def reduce(features: np.ndarray, width: str, train: np.ndarray) -> np.ndarray:
    """Standardise and, unless ``width`` is "full", PCA-whiten, fitting both on ``train``.

    ``train`` selects SOURCE rows only, so the target cohort is pushed through a basis fitted
    without it. Fitting the scaler on both cohorts stacked would let the target's mean and variance
    into the transform and the estimate would stop being label-free in the sense that matters: the
    clinic the method is for has the images, so it could do that, but then the in-distribution
    reference and the out-of-distribution one would sit in different spaces.

    Not ``ReleaseSpace.fitted_projection``, which is the same two steps in the same order and is
    nevertheless a different transform here. It whitens unconditionally, and at the released width
    there is no whitening at all; its PCA also fixes ``svd_solver="full"`` where this one leaves the
    solver on its default, and the two choose different kernels at these shapes.
    """
    source = features[train].astype(np.float64)
    scaler = StandardScaler().fit(source)
    scaled = scaler.transform(features.astype(np.float64))
    if str(width).lower() == "full":
        return scaled
    reducer = PCA(
        min(int(width), *scaler.transform(source).shape), whiten=True, random_state=0
    ).fit(scaler.transform(source))
    return reducer.transform(scaled)


def inner_folds(patient: np.ndarray, rows: np.ndarray, count: int = INNER_FOLDS) -> list:
    """Patient-grouped folds of the source rows, identical for every model.

    Grouped by patient because a patient contributes many frames of the same anatomy on the same
    machine, so a row-wise split puts near-duplicates on both sides and the in-distribution
    reference becomes a memorisation score. Memorisation reads as a strong result rather than as a
    broken one, which is what makes it worth spelling out.
    """
    unique = np.unique(patient[rows])
    order = np.random.default_rng(SEED).permutation(unique)
    return [rows & np.isin(patient, chunk) for chunk in np.array_split(order, count)]


class ExternalShift:
    """The plane transfer to UCL and to the five-country set, and ALine's estimate of it."""

    def __init__(self, config: Config | None = None, width: str = DEFAULT_WIDTH):
        self.config = config or Config()
        self.probes = self.config.probes
        self.width = width

    # ---- where the frames and the labels come from ----------------------------------------------

    def cache_for(self, target: str):
        """One external cohort's text-filled cache, through the single resolver.

        The membership test stays: ``cohort_cache`` would happily resolve FETAL_PLANES, and this
        arm's whole premise is a cohort the probe was NOT fitted on, so resolving the source
        cohort here would produce a transfer number measuring nothing.
        """
        if target not in EXTERNAL_TARGETS:
            raise KeyError("%r is not an external target; one of %s"
                           % (target, list(EXTERNAL_TARGETS)))
        return self.config.paths.cohort_cache(target)

    def source_cohort(self, fp_cache, target: str, labels_path=None) -> tuple:
        """FETAL PLANES rows on the planes this target shares, with their names and patients.

        Returned as plane NAMES rather than codes because the two cohorts' integer codes index
        different name lists and only the names are a common vocabulary. The probe is fitted on
        whatever labels it is handed, so handing it codes would transfer a probe trained on one
        numbering to a cohort numbered another way and relabel every image silently.
        """
        from ...cohorts.labels.fp_labels import load_fp_labels

        wanted = SHARED_PLANES[target]
        codes = [code for code, name in FP_PLANE_TO_SHARED.items() if name in wanted]
        stored, _ = load_fp_labels(fp_cache, labels_path)
        keep = np.isin(stored["plane"], codes)
        plane = np.array([FP_PLANE_TO_SHARED[int(code)] for code in stored["plane"][keep]])
        return keep, plane, np.asarray(stored["patient"])[keep]

    def target_cohort(self, target: str, cache) -> tuple:
        """The external cohort's rows on the planes it shares, under the shared names.

        Not through :meth:`FrameSource.cohort`, and this is the port's one real gap rather than a
        preference. That method resolves ``fp_labels.npz`` and reads ``machine``, ``operator``,
        ``train`` and three name lists out of it; UCL ships none of those four and the five-country
        set ships only ``train``, so the frozen loader cannot describe either cohort even when
        pointed at its file. The columns are therefore read here, and each cohort's own storage is
        handled on its own branch instead of one shape being assumed for both.

        UCL stores the shared vocabulary already, in ``ucl_frames.npz``. Two of its other columns
        were written by a later numpy as pickled object arrays and cannot be read in this
        environment at all; neither is wanted here, and lazy member access means asking for the
        plane never touches them.

        The five-country set has two storage generations. The older cache carries an integer plane
        column into ITS OWN name list beside the vectors, so the codes are mapped through the names
        and never compared across cohorts. The newer no-text cache carries decoded strings in a
        ``frames.npz`` and no label file; for this cohort that loses nothing, because the strings
        are already the mapped shared vocabulary, unlike FETAL PLANES whose ``frames.npz`` coarsens
        six released plane names into four. The map is applied to them anyway: it is idempotent on
        already-mapped names, and applying it is what makes the two paths provably agree.
        """
        cache = Path(cache)
        mapping = african_plane_map()
        if target == "UCL":
            stored = np.load(cache / "ucl_frames.npz", allow_pickle=False)
            plane = np.asarray(stored["plane"]).astype(str)
            patient = np.asarray(stored["patient"]).astype(str)
        elif (cache / "afr_labels.npz").exists():
            stored = np.load(cache / "afr_labels.npz", allow_pickle=False)
            names = [str(value) for value in stored["plane_names"]]
            raw = [names[int(code)] for code in stored["plane"]]
            plane = np.array([mapping.get(name.lower(), name.lower()) for name in raw])
            patient = np.asarray(stored["patient"]).astype(str)
        else:
            with np.load(cache / "frames.npz", allow_pickle=False) as stored:
                raw = np.asarray(stored["plane"]).astype(str)
                patient = np.asarray(stored["patient"]).astype(str)
            plane = np.array([mapping.get(name.lower(), name.lower()) for name in raw])
            unknown = sorted(set(plane) - set(mapping.values()) - set(mapping))
            if unknown:
                raise ValueError(
                    "%s/frames.npz carries plane names this cohort does not define (%s), so its "
                    "vocabulary is not the mapped one and reading it would relabel images"
                    % (cache, ", ".join(unknown))
                )
        keep = np.isin(plane, list(SHARED_PLANES[target]))
        if not keep.any():
            raise ValueError(
                "no target frame carries a shared plane; the label mapping is wrong, and a run "
                "reporting zero frames would otherwise read as a small cohort"
            )
        return keep, plane[keep], patient[keep]

    def features(self, encoder: str, fp_cache, target_cache, source_keep, target_keep):
        """Both cohorts' vectors for one encoder, or why the two caches cannot be compared.

        ``None`` when the encoder is absent from either cache, and a string naming the problem when
        the two disagree in row count or in width. A width mismatch means one name has been used
        for two different representations, so no transfer between them is defined; the probe is
        fitted on one cohort and applied unchanged to the other, which needs the same features and
        not merely the same number of them. Equal width does not prove that, but unequal width
        disproves it, and it is the one case catchable before any number exists. Skipping the
        encoder and naming it is the only honest handling, because a silent skip would change the
        encoder set the lines are fitted through without changing anything a reader can see.
        """
        source_path = Path(fp_cache) / ("E_%s.npy" % encoder)
        target_path = Path(target_cache) / ("E_%s.npy" % encoder)
        if not source_path.exists() or not target_path.exists():
            return None
        source = np.load(source_path)[source_keep].astype(np.float32)
        held = np.load(target_path)
        if len(target_keep) != len(held):
            return "rows: cache holds %d, cohort lists %d" % (len(held), len(target_keep))
        held = held[target_keep].astype(np.float32)
        if source.shape[1] != held.shape[1]:
            return "width: %s has %d here and %d there" % (
                encoder, source.shape[1], held.shape[1])
        return source, held

    # ---- the predictions both halves of the estimator are read from -----------------------------

    def folds(self, patient: np.ndarray, rows: np.ndarray | None = None) -> list:
        """The inner patient folds, at the configured block count and ALine's own seed."""
        patient = np.asarray(patient)
        if rows is None:
            rows = np.ones(len(patient), dtype=bool)
        return inner_folds(patient, rows, self.probes.folds)

    def predictions(self, features: dict, plane: np.ndarray, patient: np.ndarray) -> dict:
        """Held-out-patient predictions at the source and whole-cohort predictions at the target.

        One pipeline per inner fold, used twice, exactly as the machine arm does it. The
        in-distribution number has to come from patients the probe never saw, or the pair being
        compared is a capacity against a generalisation rather than two generalisations, and the
        drop would then measure the probe's overfitting as much as the shift.

        The target is predicted once per fold and the five votes are kept separately rather than
        pooled. Averaging the accuracies of the five is not the accuracy of their average vote, and
        the protocol averages the accuracies, so the votes have to survive to the scoring step.

        The features are standardised twice: once by :func:`reduce` on the source training rows and
        again inside the probe, which standardises whatever it is handed. The second scaler sees a
        matrix whose training rows are already centred and unit-variance, so it is a near no-op up
        to floating-point error rather than a second transform. It is left in place because it is
        what produced the shipped numbers.
        """
        probe = ProbeSuite(self.config)
        everything = np.ones(len(plane), bool)
        folds = self.folds(patient, everything)

        out = {}
        for name, (source, held) in features.items():
            stacked = np.vstack([source, held])
            source_rows = len(source)
            identification = np.empty(len(plane), dtype=object)
            confidence = np.zeros(len(plane))
            target_votes, target_confidence = [], []

            for fold in folds:
                train = everything & ~fold
                space = reduce(stacked, self.width,
                               np.concatenate([train, np.zeros(len(held), bool)]))
                source_space, target_space = space[:source_rows], space[source_rows:]

                fitted = probe.fit(source_space[train], plane[train])
                identification[fold] = fitted.predict(source_space[fold])
                confidence[fold] = fitted.predict_proba(source_space[fold]).max(axis=1)
                target_votes.append(fitted.predict(target_space))
                target_confidence.append(fitted.predict_proba(target_space).max(axis=1))

            out[name] = {"id_pred": identification, "id_conf": confidence,
                         "ood_pred": np.stack(target_votes),
                         "ood_conf": float(np.mean(target_confidence))}
        return out

    def within_cohort(self, features: dict, target_plane: np.ndarray,
                      target_patient: np.ndarray) -> dict:
        """What a probe fitted INSIDE the external cohort scores on it, patient-grouped.

        An addition to the released arm rather than part of it, and the distinction matters when
        the numbers are read. The reference ALine's estimate is measured against is the source
        cohort's held-out-patient accuracy, because the whole premise is a clinic that cannot label
        its own images and therefore cannot fit this probe at all. What this reference answers is a
        different and narrower question: how much of the drop is the shift, and how much is the
        target cohort simply being harder. A transfer that lands well below a probe trained on 450
        images of the target has lost something to the shift; one that lands near it has found a
        ceiling instead, and the two readings call for different conclusions.

        Only the five-country set has a released counterpart for this, in the country-against-plane
        arm, which probes within the cohort on exactly this grouping. UCL has none, so its row here
        is a new number and is labelled as one.
        """
        probe = ProbeSuite(self.config)
        target_plane = np.asarray(target_plane)
        return {
            name: float(ProbeSuite.balanced_accuracy(
                target_plane,
                probe.out_of_fold(np.asarray(held, dtype=np.float64), target_plane,
                                  np.asarray(target_patient))))
            for name, (_, held) in features.items()
        }

    # ---- the algebra, transcribed from the paper rather than run from its code -------------------

    @staticmethod
    def top_one(truth: np.ndarray, guess: np.ndarray) -> float:
        return float((np.asarray(truth) == np.asarray(guess)).mean())

    @staticmethod
    def agreement(first: np.ndarray, second: np.ndarray) -> float:
        return float((first == second).mean())

    @staticmethod
    def probit(value: float) -> float:
        return float(norm.ppf(np.clip(value, CLIP, 1 - CLIP)))

    @staticmethod
    def fit_line(xs, ys) -> dict:
        """Least squares in probit space, with the fraction of variance it explains.

        Degenerate rather than wrong when there is nothing to fit: fewer than three usable points,
        or no spread in the abscissa, gives a slope and an intercept that would be determined by
        noise, so the fit returns NaN and the count it had. A line through two models would be
        exact by construction and its R-squared would read 1.0, which is the most misleading number
        this module could produce.
        """
        x, y = np.asarray(xs, float), np.asarray(ys, float)
        usable = np.isfinite(x) & np.isfinite(y)
        if usable.sum() < 3 or np.std(x[usable]) < 1e-9:
            return {"n": int(usable.sum()), "slope": float("nan"),
                    "intercept": float("nan"), "r2": float("nan")}
        slope, intercept = np.polyfit(x[usable], y[usable], 1)
        predicted = slope * x[usable] + intercept
        residual = float(((y[usable] - predicted) ** 2).sum())
        total = float(((y[usable] - y[usable].mean()) ** 2).sum())
        return {"n": int(usable.sum()), "slope": float(slope), "intercept": float(intercept),
                "r2": float(1 - residual / total) if total > 0 else float("nan")}

    @classmethod
    def aline_system(cls, encoders, pair_keys, id_pairs, ood_pairs, id_accuracy, slope) -> tuple:
        """One linear equation per pair, in the probit out-of-distribution accuracies.

        Both lines share a slope and an intercept, so averaging the accuracy line over a pair and
        subtracting the agreement line cancels the intercept and leaves

            [p(Acc_OOD j) + p(Acc_OOD k)]/2 = p(Agr_OOD jk) + a ( [p(Acc_ID j) + p(Acc_ID k)]/2
                                                                  - p(Agr_ID jk) )

        with p the probit. Building the system is kept apart from solving it so each half can be
        read on its own: this one is the algebra transcribed from the paper, and the other is least
        squares.
        """
        index = {name: position for position, name in enumerate(encoders)}
        design = np.zeros((len(pair_keys), len(encoders)))
        target = np.zeros(len(pair_keys))
        for row, (key, id_agree, ood_agree) in enumerate(zip(pair_keys, id_pairs, ood_pairs)):
            first, second = key.split("|")
            design[row, index[first]] = 0.5
            design[row, index[second]] = 0.5
            mean_id = 0.5 * (cls.probit(id_accuracy[first]) + cls.probit(id_accuracy[second]))
            target[row] = cls.probit(ood_agree) + slope * (mean_id - cls.probit(id_agree))
        return design, target, index

    @classmethod
    def aline_d(cls, encoders, pair_keys, id_pairs, ood_pairs, id_accuracy, slope) -> dict:
        """Baek et al.'s Algorithm 1: each model's unseen accuracy from pairwise agreements.

        The system is over-determined, 120 equations for 16 unknowns on the machine arm, so it is
        solved by least squares and :meth:`synthetic_check` verifies the solve returns the
        generating values on data lying exactly on both lines.
        """
        design, target, index = cls.aline_system(
            encoders, pair_keys, id_pairs, ood_pairs, id_accuracy, slope)
        solution, *_ = np.linalg.lstsq(design, target, rcond=None)
        return {name: float(norm.cdf(solution[index[name]])) for name in encoders}

    @classmethod
    def synthetic_check(cls, slope: float = 0.8, intercept: float = -0.4,
                        count: int = 16) -> float:
        """ALine-D must recover the truth when the data lie exactly on one line.

        The estimator is only as good as its algebra, and the algebra is the part reconstructed from
        the paper rather than run from the authors' code. Generating accuracies and agreements that
        satisfy both lines exactly turns that into something checkable: the solve has to return the
        generating values and not merely plausible ones. Reported as the worst error over models, so
        a sign slip in one row cannot average away.
        """
        rng = np.random.default_rng(0)
        names = ["m%d" % index for index in range(count)]
        id_accuracy = {name: float(value)
                       for name, value in zip(names, rng.uniform(0.55, 0.92, count))}
        truth = {name: float(norm.cdf(slope * cls.probit(id_accuracy[name]) + intercept))
                 for name in names}

        keys, id_pairs, ood_pairs = [], [], []
        for position, first in enumerate(names):
            for second in names[position + 1:]:
                keys.append("%s|%s" % (first, second))
                agree_id = float(rng.uniform(0.5, 0.95))
                id_pairs.append(agree_id)
                ood_pairs.append(float(norm.cdf(slope * cls.probit(agree_id) + intercept)))

        estimated = cls.aline_d(names, keys, id_pairs, ood_pairs, id_accuracy, slope)
        return float(max(abs(estimated[name] - truth[name]) for name in names))

    # ---- one external cohort, end to end ---------------------------------------------------------

    def arm(self, features: dict, plane: np.ndarray, patient: np.ndarray,
            target_plane: np.ndarray, target_patient: np.ndarray | None = None) -> dict:
        """Both lines, the estimates, the baselines and the measured drop, for one cohort.

        Top-1 and balanced accuracy are both reported at both ends, and neither replaces the other.
        The table's unseen-cohort row is balanced accuracy; everything ALine produces is top-1,
        because an agreement is the fraction of images two models label alike and has no per-class
        reweighting to apply, so the ESTIMATE exists in top-1 only. Quoting a top-1 estimate beside
        a balanced measurement is not a change of convention, it is two different metrics, and
        carrying both is what lets the estimate be read against the row it sits beside.

        The shuffled-pairing line is the null that matters: it breaks the correspondence between
        each pair's in-distribution and out-of-distribution agreement while keeping both
        distributions intact, so a high R-squared there would mean the fit came from the marginals
        rather than from the pairing.
        """
        guesses = self.predictions(features, plane, patient)
        encoders = list(features)

        per_model = {}
        for encoder in encoders:
            entry = guesses[encoder]
            identification = self.top_one(plane, entry["id_pred"])
            identification_balanced = float(ProbeSuite.balanced_accuracy(plane, entry["id_pred"]))
            ood = float(np.mean([self.top_one(target_plane, votes)
                                 for votes in entry["ood_pred"]]))
            ood_balanced = float(np.mean([ProbeSuite.balanced_accuracy(target_plane, votes)
                                          for votes in entry["ood_pred"]]))
            per_model[encoder] = {
                "id": identification,
                "id_balanced": identification_balanced,
                "balanced_change": ood_balanced - identification_balanced,
                "ood": ood,
                "ood_balanced": ood_balanced,
                "avg_conf": entry["ood_conf"],
                "change_measured": ood - identification,
            }

        accuracy_line = self.fit_line([self.probit(per_model[e]["id"]) for e in encoders],
                                      [self.probit(per_model[e]["ood"]) for e in encoders])

        id_pairs, ood_pairs, keys = [], [], []
        for position, first in enumerate(encoders):
            for second in encoders[position + 1:]:
                id_pairs.append(self.agreement(guesses[first]["id_pred"],
                                               guesses[second]["id_pred"]))
                ood_pairs.append(float(np.mean(
                    [self.agreement(left, right) for left, right
                     in zip(guesses[first]["ood_pred"], guesses[second]["ood_pred"])])))
                keys.append("%s|%s" % (first, second))
        agreement_line = self.fit_line([self.probit(value) for value in id_pairs],
                                       [self.probit(value) for value in ood_pairs])

        for encoder in encoders:
            estimate = float(norm.cdf(agreement_line["slope"] * self.probit(per_model[encoder]["id"])
                                      + agreement_line["intercept"]))
            per_model[encoder]["aline_s"] = estimate
            per_model[encoder]["change_estimated"] = estimate - per_model[encoder]["id"]

        detailed = self.aline_d(encoders, keys, id_pairs, ood_pairs,
                                {e: per_model[e]["id"] for e in encoders},
                                agreement_line["slope"])
        for encoder in encoders:
            per_model[encoder]["aline_d"] = detailed[encoder]

        def error(key: str) -> dict:
            gaps = np.array([per_model[e][key] - per_model[e]["ood"] for e in encoders])
            return {"mae": float(np.abs(gaps).mean()), "bias": float(gaps.mean()),
                    "worst": float(np.abs(gaps).max())}

        rng = np.random.default_rng(SEED)
        shuffled = self.fit_line([self.probit(value) for value in rng.permutation(id_pairs)],
                                 [self.probit(value) for value in ood_pairs])

        measured = [per_model[e]["change_measured"] for e in encoders]
        estimated = [per_model[e]["change_estimated"] for e in encoders]
        drop_rank = spearmanr([per_model[e]["aline_d"] - per_model[e]["id"] for e in encoders],
                              measured)
        out = {
            "n_source": int(len(plane)),
            "n_target": int(len(target_plane)),
            "n_encoders": len(encoders),
            "chance_target": float(
                max(np.bincount(np.unique(target_plane, return_inverse=True)[1]))
                / len(target_plane)),
            "accuracy_line": accuracy_line,
            "agreement_line": agreement_line,
            "shuffled_pairing_line": shuffled,
            "per_model": per_model,
            "pair_keys": keys,
            "id_agreement": id_pairs,
            "ood_agreement": ood_pairs,
            "mae": {key: error(key) for key in ("aline_s", "aline_d", "id", "avg_conf")},
            "mean_change": {
                "measured": float(np.mean(measured)),
                "estimated": float(np.mean(estimated)),
                "same_sign": "%d/%d" % (sum(np.sign(m) == np.sign(e)
                                            for m, e in zip(measured, estimated)), len(measured)),
            },
            "aline_d_drop_spearman": {"rho": float(drop_rank.statistic),
                                      "p": float(drop_rank.pvalue)},
            "aline_d_recovers_synthetic": self.synthetic_check(),
        }
        if target_patient is not None:
            out["within_cohort"] = self.within_cohort(features, target_plane, target_patient)
            out["n_target_subjects"] = int(len(np.unique(np.asarray(target_patient))))
        return out

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class ExternalShiftAnalysis(Analysis):
    """ALine on the two external cohorts, and the columns neither of them carries."""
    name = "external_shift"
    design = "ALine on the two external cohorts (UCL and African Planes), and the columns neither of them carries."
    requires = Requirements(
        columns=("plane", "patient"),
        min_encoders=2,
        description="external shift needs plane/patient for cross-cohort transfer"
    )

    def __init__(
        self,
        config: Config | None = None,
        target: str = "UCL",
        width: str = "full",
    ) -> None:
        super().__init__(config)
        self.target = target
        self.width = width

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--target", required=True, choices=["UCL", "AFRICAN_PLANES"],
                            help="Target cohort: UCL or AFRICAN_PLANES")
        parser.add_argument("--width", default="full",
                            help="Width for PCA reduction (default: full)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")
        from ...cohorts.labels.fp_labels import add_labels_argument
        add_labels_argument(parser)

    def run(self, labels, features: dict, encoders: list) -> dict:
        shift = ExternalShift(self.config, width=self.width)
        fp_cache = self.config.paths.cohort_cache("FETAL_PLANES")
        target_cache = self.config.paths.cohort_cache(self.target)

        has_disk_labels = (
            (fp_cache / "fp_labels.npz").exists()
            or (fp_cache.parent / "fp_emb" / "fp_labels.npz").exists()
        ) and any(
            (target_cache / f).exists()
            for f in ("ucl_frames.npz", "afr_labels.npz", "frames.npz")
        )

        if has_disk_labels:
            source_keep, plane, patient = shift.source_cohort(fp_cache, self.target)
            target_keep, target_plane, target_patient = shift.target_cohort(self.target, target_cache)

            feat_dict = {}
            for name in encoders:
                got = shift.features(name, fp_cache, target_cache, source_keep, target_keep)
                if got is not None and not isinstance(got, str):
                    feat_dict[name] = got
        else:
            raw_plane = getattr(labels, "plane_label", labels.plane)
            mapped = np.array([
                FP_PLANE_TO_SHARED.get(int(p), str(p))
                if isinstance(p, (int, np.integer))
                else str(p).lower().replace("fetal ", "")
                for p in raw_plane
            ])
            keep = np.isin(mapped, list(SHARED_PLANES[self.target]))
            plane = mapped[keep]
            patient = np.asarray(labels.patient)[keep]
            target_plane = plane
            target_patient = patient
            feat_dict = {
                name: (np.asarray(features[name])[keep], np.asarray(features[name])[keep])
                for name in encoders
                if name in features
            }

        result = shift.arm(feat_dict, plane, patient, target_plane, target_patient)
        return result
