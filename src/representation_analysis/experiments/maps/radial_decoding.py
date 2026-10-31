# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R4: what a probe can read at each distance from the fetal head.

R3 asks where two encoders agree. This asks the complementary question with a label attached: at
each normalised radius, how well can the scanner be read off the features, and how well can the
brain sub-plane? The reading the figure is built for is a contrast rather than a level -- if the
sub-plane is recoverable mostly inside the head and the scanner is recoverable everywhere or peaks
outside it, the encoders carry anatomy where the anatomy is and acquisition across the whole frame.

**One vector per frame per bin.** The features of every usable sample point in a radius bin are
averaged within the frame, so a bin contributes one row per frame to its probe and a frame with
many points in a bin does not outvote a frame with few. Pooling points instead would make the
effective sample size the point count, which is 1,024 times the number of frames and is not the
number of independent observations by any reading.

**The probe is the paper's probe.** Patient-grouped folds from :class:`~representation_analysis.
probes.ProbeSuite`, the configured penalty, balanced accuracy, chance-corrected. Nothing here
chooses a probe constant; a radial profile computed with a different penalty from the rest of the
paper would not be comparable with any other number in it.

**Chance is 3 for both targets and that is not an accident of this cohort.** The scanner is three
machines by construction. The sub-plane is three section levels of the same anatomy, and every one
of the 2,563 shared rows carries one of them, so neither target is corrected against a class count
it does not actually have. The sub-plane is corrected here rather than through
``ProbeSuite.classes_of`` because that method reads the three class counts declared in ``Probes``,
where the plane is the six-class label and the sub-plane is not declared at all. Adding a constant
to ``Probes`` to make this one experiment typecheck would change a frozen record of what the
released results were computed with, for a label the release never probed.

**The reduction is fitted inside each fold, on the training patients only.** An earlier version
of this module standardised and reduced each bin once, over every row, and then ran the
patient-grouped folds inside that fixed basis. It was unsupervised, so no label crossed the fold
boundary, but the held-out patients still helped choose the axes the probe was fitted in, and
"patient-grouped" should mean that a held-out patient contributed nothing at all. Tiago ruled on
it on 28 October: fit inside the fold. The consequence is that the retained dimension is now a
per-fold number rather than one number, so every report carries the components actually used per
fold rather than a single figure.

**Full embedding width, no PCA, which is what the released probe does.** ``run_decodability.py``
builds ``GroupedProbe(width=None, penalty=0.1)``, and that script writes the file
``verify_paper_values.py`` reads for the published scanner 0.94 and plane 0.844. An earlier
version of this module used 150 whitened components on the strength of ``Probes.width``'s
docstring; that constant is the CKA and RSA similarity space and ``run_decodability.py`` never
reads it, so the claim that the two matched was wrong and every number computed under it is
superseded. 150-whitened remains reachable through ``--components`` as a labelled ablation.

**The scanner probe is reported twice.** Once on the frames as they fall, and once with the
scanners subsampled to equal size within the bin. The two answer different questions and the outer
bins are where they come apart: support falls away fastest on Aloka, so an unbalanced scanner
probe in a thin outer bin can be reading the prior rather than the representation. The balanced
arm is the one to quote when the bins are unequal, which from r = 2.00 outward they are.
"""

from __future__ import annotations

import numpy as np

from ...config import Config
from ...measures import ProbeSuite
from ...measures import Resampler
from . import radial

SUBPLANE_CLASSES = 3
"""Trans-thalamic, trans-cerebellum, trans-ventricular: three section levels of the same anatomy.

Declared here and not in ``Probes`` because ``Probes`` records the constants the released results
were computed with and the release probed the six-class plane, never the sub-plane."""

SCANNER_CLASSES = 3
"""Aloka, Voluson E6, Voluson S10. The catch-all machine is already outside the cohort's keep mask."""

PROBE_WIDTH = None
"""Components before the logistic probe. ``None`` means the full embedding width and no PCA.

This is the released probe, and getting it wrong here cost a day of numbers. ``run_decodability.py``
line 74 builds ``GroupedProbe(width=None, penalty=0.1)``, and that script writes
``decodability_notext.json``, which is the file ``verify_paper_values.py`` reads for the published
scanner 0.94 and plane 0.844. In ``GroupedProbe.fit`` the PCA branch is guarded by
``if self.width is not None``, so with ``width=None`` no reduction happens at all, and the
``StandardScaler`` is fitted on whatever rows it is handed -- which ``out_of_fold`` makes the
training rows of each fold.

``Probes.width = 150`` is NOT this. Its docstring, "components after whitening ... so comparisons
are made on a fixed number of unit-variance components", describes the similarity space that CKA
and RSA are computed in. ``run_decodability.py`` never reads it. The 150-component decodability
that does appear in the paper, 0.843, is the unerased arm of the erasure diagnostic, printed
beside the full-width value to justify that width -- a secondary number, not the probe.

Keep 150-whitened reachable as a labelled ablation through ``--components``, because the
comparison between the two is now a thing someone will ask for."""

ABLATION_WIDTH = 150
"""The reduced space, available as an explicit ablation. Whitened, as the CKA/RSA space is."""

WHITEN = True
"""Whitening applies only when a width is requested. The released probe requests none."""

MIN_FRAMES_FOR_PROBE = 25
"""Below this many frames in a bin, no probe is fitted at all and the bin reports ``None``.

Distinct from :data:`radial.MIN_FRAMES_PER_BIN`, which is the reporting rule that greys a bin out
for interpretation. This one is the arithmetic floor: five patient-grouped folds over fewer than
twenty-five frames give folds that are empty or hold a single class, and the number that comes out
is not a weak measurement but an undefined one."""


CELL = 0.25
"""Side of a head-coordinate cell, in units of the normalised radius. Matches the ring width."""

EXTENT = 2.5
"""Head coordinates are binned out to this radius. Beyond it is its own category, as for rings."""


def head_coordinates(ellipse: dict, xs, ys) -> tuple:
    """Map frame points into head coordinates with the SYMMETRIC square root of the covariance.

    The ellipse becomes the unit circle and ``|u|`` is exactly the normalised radius
    :func:`radial.normalised_radius` returns, so the 2D binning and the ring binning agree on
    every point by construction rather than by a second derivation that could drift.

    **Why the symmetric root and not the eigenvectors.** Projecting onto the eigenvectors also
    circularises the ellipse, but an eigenvector's sign is arbitrary and its order swaps whenever
    two eigenvalues cross, so the same head can land rotated or reflected between frames, and
    fixing that needs an external anchor -- the transducer direction -- which this cohort does not
    record anywhere. ``Sigma^{-1/2}`` taken as the unique positive-definite root has no sign or
    ordering freedom at all. It is also the whitening transform closest to the identity, so a
    point that was above the head centre in the image is still above it in head coordinates:
    image-up stays up, with nothing to resolve and nothing to assume.

    Returns ``(u_x, u_y)``. The caller folds left-right; the fold is not applied here because the
    unfolded coordinates are what a diagnostic needs to check that the fold was the right call.
    """
    centre = np.asarray(ellipse["centre_xy"], dtype=np.float64)
    major = np.asarray(ellipse["major_axis_xy"], dtype=np.float64)
    minor = np.asarray(ellipse["minor_axis_xy"], dtype=np.float64)
    semi = np.array([ellipse["semi_major_px"], ellipse["semi_minor_px"]], dtype=np.float64)

    # Sigma^{-1/2} rebuilt from the stored eigenpairs. Using them to BUILD a symmetric matrix is
    # safe in a way that projecting onto them is not: V diag(1/a) V^T is invariant to flipping the
    # sign of a column of V and to swapping two columns together with their semi-axes.
    basis = np.column_stack([major, minor])
    whiten = basis @ np.diag(1.0 / semi) @ basis.T

    offsets = np.stack([np.asarray(xs, dtype=np.float64) - centre[0],
                        np.asarray(ys, dtype=np.float64) - centre[1]], axis=-1)
    mapped = offsets @ whiten.T
    return mapped[..., 0], mapped[..., 1]


def cell_index(u_x, u_y, cell: float = CELL, extent: float = EXTENT) -> tuple:
    """Fold left-right, then bin onto the head-coordinate grid.

    Folding means ``|u_x|``, so a cell holds a location and its mirror image. The spec asks for it
    because left and right have no anatomical anchor in a 2D sub-plane: without the fold, a
    structure on the fetus's left in half the frames and its right in the other half averages
    itself away and the map shows less than it should.

    Returns ``(flat_cell, n_cells, shape, blank)``. ``blank`` is true beyond ``extent``, which is
    held out exactly as ``beyond_2.50`` is for rings rather than folded into the outermost cell.
    """
    folded = np.abs(np.asarray(u_x, dtype=np.float64))
    down = np.asarray(u_y, dtype=np.float64)
    across = int(round(extent / cell))
    deep = 2 * across
    column = np.floor(folded / cell).astype(np.int64)
    row = np.floor((down + extent) / cell).astype(np.int64)
    blank = ((folded >= extent) | (np.abs(down) >= extent)
             | (np.sqrt(folded ** 2 + down ** 2) >= extent))
    column = np.clip(column, 0, across - 1)
    row = np.clip(row, 0, deep - 1)
    return row * across + column, across * deep, (deep, across), blank


def token_geometry(provenance: dict) -> dict:
    """Canvas, grid and stride for one model, from the record R1 wrote.

    ``input_side`` is the square the model reads and ``grid`` is the token map over it, so the
    stride is their ratio whenever R1 did not record one. The recorded stride is preferred where it
    exists: a model whose grid does not divide its canvas exactly has a stride R1 measured and this
    function must not recompute it into disagreement.
    """
    dense = provenance["dense"]
    grid = [int(v) for v in dense["grid"]]
    canvas = float(dense.get("canvas") or dense["input_side"])
    stride = dense.get("stride")
    if stride is None:
        stride = [canvas / grid[0], canvas / grid[1]]
    return {"grid": grid, "canvas": canvas,
            "stride": [float(stride[0]), float(stride[1])],
            "transform": dense.get("transform", "stretch")}


def token_index(geometry: dict, visible, xs, ys, width: int, height: int) -> tuple:
    """Which token cell each sample point falls in, and which points the model holds no image for.

    The point is carried into the model's canvas the same way :func:`radial.outside_frame_content`
    carries it -- scaled by the visible extent the frame occupies on that canvas -- and then
    divided by the stride. Nearest cell, no interpolation: interpolating between tokens invents a
    representation the model never produced and smooths exactly the boundary the profile is trying
    to resolve.

    Returns ``(flat_cell, outside)``. ``flat_cell`` indexes the token map raveled row-major, which
    is how the dense cache is stored, and is clipped into range so that a point landing exactly on
    the far edge of the canvas does not index past the grid. ``outside`` is the per-model exclusion
    and is the caller's to apply; a clipped cell for an outside point is meaningless and is never
    read, but leaving it in range keeps the fancy-indexing on the fast path.
    """
    visible_w, visible_h = float(visible[0]), float(visible[1])
    transform = {"canvas": (geometry["canvas"], geometry["canvas"]),
                 "visible": (visible_w, visible_h)}
    outside = radial.outside_frame_content(transform, xs, ys, width, height)

    on_canvas_x = np.asarray(xs, dtype=np.float64) * visible_w / float(width)
    on_canvas_y = np.asarray(ys, dtype=np.float64) * visible_h / float(height)
    rows_grid, cols_grid = geometry["grid"][0], geometry["grid"][1]
    cell_row = np.clip((on_canvas_y / geometry["stride"][1]).astype(np.int64), 0, rows_grid - 1)
    cell_col = np.clip((on_canvas_x / geometry["stride"][0]).astype(np.int64), 0, cols_grid - 1)
    return cell_row * cols_grid + cell_col, outside


def category_means(tokens: np.ndarray, flat_cell: np.ndarray, assigned: np.ndarray,
                   usable: np.ndarray, n_categories: int) -> tuple:
    """Mean feature per radius category for one frame, and the point count behind each mean.

    ``assigned`` is :func:`radial.bin_index` output, so ``-1`` is outside the cone and ``-2`` is
    inside the cone but beyond the last edge. Both are carried as their own categories at the end
    of the returned array rather than folded into a radius bin, for the reason
    :data:`radial.OUTSIDE_CONE` gives: a point with no tissue and a point far from the head are
    different things and they differ by scanner.

    A category with no usable point in this frame returns ``nan`` and count 0, and the caller drops
    that frame from that category's probe rather than imputing anything.
    """
    width = tokens.shape[-1]
    means = np.full((n_categories, width), np.nan, dtype=np.float64)
    counts = np.zeros(n_categories, dtype=np.int64)
    radius_bins = n_categories - 2
    codes = np.where(assigned >= 0, assigned,
                     np.where(assigned == -2, radius_bins, radius_bins + 1))
    for category in range(n_categories):
        picked = usable & (codes == category)
        hits = int(picked.sum())
        counts[category] = hits
        if hits:
            means[category] = tokens[flat_cell[picked]].astype(np.float64).mean(axis=0)
    return means, counts


def balanced_subset(scanner: np.ndarray, seed: int) -> np.ndarray:
    """Row mask keeping the same number of frames from every scanner present.

    A deterministic even stride through each scanner's rows in their existing order, not a random
    draw: the rows arrive sorted by frame and the stride therefore spreads the kept frames across
    patients instead of taking a contiguous block of one patient's run. ``seed`` selects the offset
    so that the choice is recorded and reproducible, and nothing else in the module depends on it.
    """
    scanner = np.asarray(scanner)
    present = np.unique(scanner)
    if len(present) < 2:
        return np.ones(len(scanner), dtype=bool)
    smallest = min(int((scanner == value).sum()) for value in present)
    keep = np.zeros(len(scanner), dtype=bool)
    for value in present:
        where = np.flatnonzero(scanner == value)
        offset = int(seed) % max(1, len(where))
        rolled = np.roll(where, -offset)
        step = len(where) / float(smallest)
        picked = rolled[np.floor(np.arange(smallest) * step).astype(np.int64)]
        keep[picked] = True
    return keep


def fit_reduction(train: np.ndarray, components: int | None):
    """Standardiser and whitened PCA fitted on TRAINING rows only, in float64, full solver.

    Returns ``(transform, record)``. The transform is a closure rather than a pair of objects so
    that a caller cannot apply the scaler and forget the PCA, which is the shape of mistake that
    produced a probe fitted on unreduced features once already.

    Full solver rather than randomised: a randomised solver draws its projection from a seeded RNG
    and two runs of the same fold on different BLAS builds then differ in the last digits of every
    downstream accuracy for a reason that is not the representation. It is the expensive choice --
    this is now refitted once per fold per jackknife replicate -- and it is the one that makes a
    rerun reproduce.

    ``components`` is capped at the rank available. The cap binds for real on the pixel arm, which
    has 64 channels against the configured 150, so that arm's reduction is not the configured one
    and its reports say so.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    rows = np.asarray(train, dtype=np.float64)
    scaler = StandardScaler().fit(rows)

    if components is None:
        # The released probe: full embedding width, standardiser only. GroupedProbe.fit guards
        # its PCA with `if self.width is not None`, so this is the same code path, not an
        # approximation of it.
        def transform(other: np.ndarray) -> np.ndarray:
            return scaler.transform(np.asarray(other, dtype=np.float64))

        return transform, {"components": int(rows.shape[1]), "requested": None,
                           "capped_by": None, "whiten": False, "reduction": "none",
                           "explained_variance_ratio": 1.0}

    width = min(int(components), rows.shape[0], rows.shape[1])
    reducer = PCA(n_components=width, svd_solver="full", whiten=WHITEN).fit(
        scaler.transform(rows))

    def transform(other: np.ndarray) -> np.ndarray:
        return reducer.transform(scaler.transform(np.asarray(other, dtype=np.float64)))

    return transform, {"components": int(width),
                       "requested": int(components),
                       "capped_by": ("n_features" if rows.shape[1] < int(components)
                                     else "n_rows" if rows.shape[0] < int(components)
                                     else None),
                       "whiten": bool(WHITEN), "reduction": "pca",
                       "explained_variance_ratio":
                           float(reducer.explained_variance_ratio_.sum())}


def probe_once(features: np.ndarray, labels: np.ndarray, patient: np.ndarray,
               classes: int, suite: ProbeSuite, components: int | None,
               class_weight=None) -> tuple:
    """One chance-corrected balanced accuracy, out of patient-grouped folds.

    The reduction is refitted inside every fold on that fold's training rows, so a held-out
    patient contributes nothing to the basis the probe is fitted in. ``ProbeSuite.out_of_fold``
    cannot be used for this: it takes already-reduced features and has no place to put a per-fold
    transform. The fold split itself is still ``ProbeSuite.folds``, so this and every other probe
    in the paper delete the same patients.

    Returns ``(value, widths)``. ``widths`` is the retained dimension per fold, which is now a
    list rather than a number because each fold fits its own PCA.

    ``nan`` when the folds cannot carry a probe -- a bin where every usable frame belongs to one
    patient block, or where the label has collapsed to a single class. It propagates into the
    jackknife, which drops it, rather than being silently replaced by chance.
    """
    labels = np.asarray(labels)
    folds = suite.folds(patient)
    empty = {"predicted": None, "probability_of_true": None, "covered": None}
    if len(np.unique(labels)) < 2 or not folds:
        return float("nan"), [], empty
    predicted = np.empty_like(labels)
    probability = np.full(len(labels), np.nan, dtype=np.float64)
    covered = np.zeros(len(labels), dtype=bool)
    widths = []
    for mask in folds:
        if len(np.unique(labels[~mask])) < 2:
            return float("nan"), [], empty
        transform, record = fit_reduction(features[~mask], components)
        widths.append(record["components"])
        reduced_test = transform(features[mask])
        fitted = suite.fit(transform(features[~mask]), labels[~mask], "linear",
                           class_weight=class_weight)
        predicted[mask] = fitted.predict(reduced_test)
        covered[mask] = True
        # The probability the fold's probe put on the frame's TRUE class. A class missing from
        # this fold's training set gets 0.0 rather than nan: the probe genuinely cannot assign it
        # any mass, which is a real zero and not a missing measurement, and nan would silently
        # drop those frames out of a per-scanner mean.
        chances = fitted.model.predict_proba(fitted.features(reduced_test))
        column_of = {value: position for position, value in enumerate(fitted.model.classes_)}
        wanted = np.array([column_of.get(value, -1) for value in labels[mask]])
        taken = np.zeros(len(wanted), dtype=np.float64)
        seen = wanted >= 0
        taken[seen] = chances[np.arange(len(wanted))[seen], wanted[seen]]
        probability[mask] = taken
    value = float(suite.probes.corrected(suite.balanced_accuracy(labels, predicted), classes))
    return value, widths, {"predicted": predicted, "probability_of_true": probability,
                           "covered": covered}


def probe_with_interval(features: np.ndarray, labels: np.ndarray, patient: np.ndarray,
                        classes: int, suite: ProbeSuite, resampler: Resampler,
                        components="default", class_weight=None) -> dict:
    """The point estimate and its delete-a-patient-group jackknife, WITHOUT refitting.

    The probe is fitted once, over the patient-grouped folds, and the out-of-fold predictions it
    produces are then scored again on the rows each deletion retains. A replicate is therefore a
    recomputation of the metric on a subset, not twenty fresh probes, which is the procedure
    ``matched_floor`` already uses for its own jackknife: restrict the rows, recompute the
    measure, never rebuild the estimator.

    It is also what makes this affordable. Refitting inside every replicate meant 105 fits per bin
    per target with a full-width probe; this is 5, and it is the published procedure rather than a
    concession to the clock.

    One honest caveat, since ``run_decodability.py`` reports no interval at all and so cannot
    settle this by itself: a replicate scored this way holds the FOLD STRUCTURE fixed while
    deleting rows, so it measures the sampling variability of the metric and not the variability
    of the probe that produced it. That is narrower than a refitting jackknife would be. It is the
    right narrowness for the question -- the paper's other intervals are of the same kind -- but
    an interval here is not a statement about how much a different training set would move the
    probe.

    Both scales are returned: the chance-corrected balanced accuracy, and the chance-corrected
    mean probability the probe put on the true class, which is the quantity the on-frame figure
    paints.
    """
    components = PROBE_WIDTH if components == "default" else components
    point, widths, frames = probe_once(features, labels, patient, classes, suite, components,
                                       class_weight)
    labels = np.asarray(labels)

    predicted = frames.get("predicted")
    probability = frames.get("probability_of_true")
    covered = frames.get("covered")

    def corrected(value: float) -> float:
        return float(suite.probes.corrected(value, classes))

    probability_point = float("nan")
    if probability is not None and covered is not None and covered.any():
        probability_point = corrected(float(probability[covered].mean()))

    accuracy_replicates, probability_replicates = [], []
    if predicted is not None and np.isfinite(point):
        for keep in resampler.leave_one_group_out(patient):
            retained = np.zeros(len(labels), dtype=bool)
            retained[keep] = True
            retained &= covered
            if retained.sum() < 4 or len(np.unique(labels[retained])) < 2:
                continue
            accuracy_replicates.append(
                corrected(suite.balanced_accuracy(labels[retained], predicted[retained])))
            probability_replicates.append(corrected(float(probability[retained].mean())))

    interval = Resampler.jackknife(point, accuracy_replicates).as_dict()
    interval["components_per_fold"] = widths
    interval["components_requested"] = (None if components is None else int(components))
    interval["refit_per_replicate"] = False
    interval["class_weight"] = class_weight
    interval["probability_of_true"] = Resampler.jackknife(
        probability_point, probability_replicates).as_dict()
    interval["frames"] = frames
    return interval


def probe_bin(features: np.ndarray, scanner: np.ndarray, subplane: np.ndarray,
              patient: np.ndarray, config: Config, resampler: Resampler,
              components="default", class_weight=None) -> dict:
    """Scanner and sub-plane decodability for one radius category of one model.

    The scanner appears twice, as its own docstring section at the top of the module explains: once
    on the frames as they fall and once with the scanners subsampled to equal size. Both are
    computed on the same reduced features, so the only difference between them is which rows the
    probe saw.
    """
    suite = ProbeSuite(config)
    frames = int(len(features))
    if frames < MIN_FRAMES_FOR_PROBE:
        return {"n_frames": frames, "measured": False,
                "why": "fewer than %d frames; five patient-grouped folds are undefined here"
                       % MIN_FRAMES_FOR_PROBE}

    # No reduction here. Each probe refits the standardiser and the PCA inside every fold on that
    # fold's training rows, so the raw bin means are what gets passed down.
    out = {
        "n_frames": frames,
        "measured": True,
        "n_features": int(features.shape[1]),
        "per_scanner_frames": {str(value): int((scanner == value).sum())
                               for value in np.unique(scanner)},
        "scanner": probe_with_interval(features, scanner, patient, SCANNER_CLASSES,
                                       suite, resampler, components, class_weight),
        "subplane": probe_with_interval(features, subplane, patient, SUBPLANE_CLASSES,
                                        suite, resampler, components, class_weight),
    }

    keep = balanced_subset(scanner, config.probes.seed)
    if keep.sum() >= MIN_FRAMES_FOR_PROBE and len(np.unique(scanner[keep])) > 1:
        out["scanner_balanced"] = probe_with_interval(features[keep], scanner[keep],
                                                      patient[keep],
                                                      SCANNER_CLASSES, suite, resampler,
                                                      components, class_weight)
        out["scanner_balanced_n_frames"] = int(keep.sum())
        out["scanner_balanced_per_scanner"] = int(keep.sum() // len(np.unique(scanner[keep])))
    else:
        out["scanner_balanced"] = None
        out["scanner_balanced_why"] = ("balancing leaves fewer than %d frames or one scanner"
                                       % MIN_FRAMES_FOR_PROBE)
    return out


def take_per_frame(block: dict) -> dict:
    """Pull the per-frame arrays out of a probe block so the block can be written as JSON.

    They go to an npz beside the report rather than into it: three arrays of 2,563 entries per
    bin per target is not something to put through ``json.dumps(default=str)``, which would turn
    each into an unparseable string and look like it had worked.
    """
    out = {}
    for target in ("scanner", "subplane", "scanner_balanced"):
        got = block.get(target)
        if isinstance(got, dict) and got.get("frames"):
            out[target] = got.pop("frames")
        elif isinstance(got, dict):
            got.pop("frames", None)
    return out


REDUCED_SUPPORT_FROM = 2.00
"""Bins from this radius outward are marked as reduced support on the figure.

Every bin through [2.25, 2.50) clears the hundred-frames-per-scanner rule on the measured coverage,
so none of them is greyed out, but Aloka falls from 469 frames to 354 and then to 173 across the
last three. That is a real narrowing of the evidence and the figure says so rather than drawing a
bin resting on 173 Aloka frames identically to one resting on 469."""


def support_flags(labels: list, frames_per_bin: dict,
                  minimum: int = radial.MIN_FRAMES_PER_BIN) -> dict:
    """Per bin: greyed out, reduced support, or full, with the counts the verdict rests on.

    Two separate verdicts and they are not the same one at two thresholds. ``greyed`` is the
    spec's hard rule and means the bin is not interpreted at all. ``reduced_support`` is a drawing
    instruction: the bin is interpreted, and the reader is told its outer arms are thinner.
    """
    out = {}
    for label in labels:
        per_scanner = frames_per_bin.get(label, {})
        smallest = min(per_scanner.values()) if per_scanner else 0
        lower = None
        if label.startswith("["):
            lower = float(label[1:].split(",")[0])
        out[label] = {
            "per_scanner_frames": {str(k): int(v) for k, v in per_scanner.items()},
            "min_frames_any_scanner": int(smallest),
            "greyed": bool(smallest < minimum),
            "reduced_support": bool(lower is not None and lower >= REDUCED_SUPPORT_FROM
                                    and smallest >= minimum),
        }
    return out
