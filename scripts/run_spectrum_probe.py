#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Scanner and brain sub-plane from 64 ring averages of the power spectrum. CPU, no extraction.

Run on gpu-server, after sourcing ``k80env.sh`` and the commit guard::

    PYTHONPATH=$R/src python $R/scripts/run_spectrum_probe.py \\
        --frame-cache "$K80_FRAME_CACHE" --rows "$K80_ROWS" --crops "$K80_CROPS" \\
        --annotations "$K80_ANN" --conditions head_window,none \\
        --commit <40-char hash> \\
        --profiles-out "$REFACTOR_RESULTS/spectrum_profiles.npz" \\
        --out "$REFACTOR_REPORTS/spectrum_probe.json"

The question is how much of the head-only control's scanner result is already available in the
second-order statistics of the pixels. One 64-number profile per image against 16 encoders and the
pixel baseline on the same rows, the same folds and the same probe.

**The probe is the main probe.** StandardScaler then whitened PCA to 150 components, BOTH fitted
inside each training fold; the cap at ``n_features`` binds here, so a full-band arm reduces to 64
components and the low and high bands to 16. ``class_weight="balanced"``, ``C = 0.1``,
``max_iter`` from the config, the deterministic ``unique[i::5]`` patient interleave, mean per-class
recall, chance-corrected against 3 declared classes for both targets. The interval is the
delete-a-patient-group jackknife over 20 groups, recomputing the metric on the rows each deletion
retains WITHOUT refitting -- the same estimator the rest of the paper quotes, and the reason a
replicate here measures the metric's sampling variability and not the probe's.

The reduction is ``radial_decoding.fit_reduction``, called rather than reimplemented, so the
spectral arm and the R4 ring arm cannot drift apart in how they standardise and whiten. The probe
loop is local because it differs in one recorded way: ``class_weight="balanced"``, where
``radial_decoding.probe_bin`` leaves the weights alone and reports a separately SUBSAMPLED balanced
arm. Those are two different corrections for class imbalance and a number from one must not be put
in a column headed by the other.

**Two reductions are reported, not one.** ``pca_capped`` is the above. ``scaler_only`` skips the
PCA entirely, which is what a probe does when its feature count is already below the requested
width. For a 2,048-wide encoder the two coincide; at 64 features they do not, because whitening
rescales every component to unit variance and that changes what a penalty of 0.1 penalises. Which
one belongs in the joined table is whichever the encoder and pixel arms used, so both are emitted
and the reader picks the matching column instead of being handed an unmarked choice.

**Four bands.** ``full`` (64 bins), ``low`` (bins 0-15, the lowest quarter), ``high`` (bins 48-63)
as the controls asked for, and ``full_no_dc`` which drops bin 0 to show whether the full-band
result depends on the residual that removing the mean before tapering leaves at zero frequency.

**Two axes, and the second one is the point.** ``normalised`` bins cycles per PIXEL, which is the
arm as specified. ``physical`` bins cycles per MILLIMETRE on one cohort-wide edge array. They come
from the same ``fft2``; see :mod:`representation_analysis.experiments.frames.spectrum` for why the first
one alone cannot distinguish a spectral signature from a scanner-shaped array size, and
``--no-physical`` for how to skip the control and accept that.

**The geometry floor is the number to read first.** ``geometry`` probes the native width and
height and the crop's native side -- no pixel content at all -- and ``geometry_spacing`` adds the
annotators' mm/px and the physical extent. On the shared rows the analysed array's shape is
expected to separate the three machines outright, because ``head_window``'s 179-px square becomes
106 native pixels on Aloka, 179 on Voluson E6 and 212 on Voluson S10. A spectral scanner number at
or below the floor is a statement about array dimensions. The report prints the floor beside every
spectral cell for that reason.

Nothing is extracted and no image is altered: the input is the cached no-text native frame, cropped
with the same ``Crop.on`` the extraction used.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CONDITIONS = ("head_window", "none", "outside_window")
BANDS = ("full", "full_no_dc", "low", "high")
AXES = ("normalised", "normalised_matched", "physical")
"""``normalised`` is the arm as specified, 64 rings of cycles per pixel.

``physical`` is the control, rings of cycles per millimetre on one cohort-wide axis, at the bin
count the coarsest image can resolve -- about 19 for the crop arm, which is far fewer than 64.

``normalised_matched`` exists because of that: it is the specified axis re-binned at the physical
arm's OWN bin count, from the same transform. Without it, "physical is lower than normalised" has
two readings -- the geometry cue was removed, or the probe was given a third as many features --
and the comparison to make is physical against normalised_matched, with the full 64-bin normalised
arm as the headline the request asked for."""
TARGETS = ("scanner", "subplane")
REDUCTIONS = ("pca_capped", "scaler_only")
TARGET_CLASSES = 3
"""Three scanners, and three brain sub-planes. Declared, not counted: see ``Probes``."""


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame-cache", required=True,
                    help="directory of cached no-text native frames ($K80_FRAME_CACHE)")
    ap.add_argument("--rows", required=True, help="the shared row set ($K80_ROWS)")
    ap.add_argument("--crops", required=True, help="window placement npz ($K80_CROPS)")
    ap.add_argument("--annotations", default="",
                    help="Large-Scale_Fetal_Head_Biometry root ($K80_ANN); needed for the "
                         "physical axis and the spacing floor, and only for those")
    ap.add_argument("--conditions", default="head_window,none",
                    help="comma-separated subset of %s" % (CONDITIONS,))
    ap.add_argument("--components", type=int, default=150,
                    help="requested PCA width; capped at n_features, which binds on every band")
    ap.add_argument("--no-physical", action="store_true",
                    help="skip the cycles/mm control axis. Accepts that the remaining scanner "
                         "numbers cannot be separated from the array's size")
    ap.add_argument("--verify-cache", action="store_true",
                    help="md5 every cached frame before reading. Minutes, and worth it once")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: an even stride of this many frames, which spreads the "
                         "sample over all three scanners as a head of the list would not")
    ap.add_argument("--commit", default="")
    ap.add_argument("--profiles-out", default="",
                    help="npz of every profile, so a reprobe never recomputes an FFT")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def shape_table(shapes, scanner) -> dict:
    """How many frames of each scanner carry each distinct array shape.

    A plain loop rather than a comprehension over ``np.unique(..., axis=0)``: this table IS the
    geometry leak, and the one in the first draft indexed ``np.unique`` output inside a nested
    comprehension, which is unreadable and therefore unreviewable for exactly the claim it
    carries. A shape whose row lists one scanner makes that scanner decodable from the array's
    dimensions with no reference to its contents.
    """
    machines = sorted(set(np.asarray(scanner).tolist()))
    out: dict = {}
    for position, shape in enumerate(np.asarray(shapes, dtype=np.int64).tolist()):
        key = "x".join(str(int(value)) for value in shape)
        bucket = out.setdefault(key, {machine: 0 for machine in machines})
        bucket[str(scanner[position])] += 1
    return {key: {"per_scanner": value,
                  "single_scanner": sum(1 for count in value.values() if count) == 1}
            for key, value in sorted(out.items())}


def ring_count_table(counts, native, sides) -> dict:
    """The smallest ring populations, overall and for one frame of each analysed shape.

    Reported because a ring mean over four coefficients and one over four thousand are not
    measurements of the same precision, and on this cohort the coefficient count is decided by the
    scanner. The low band of a 106-px Aloka crop rests on far fewer samples than the same band of a
    959-px Voluson E6 frame, and that difference is available to the probe as a feature.
    """
    counts = np.asarray(counts)
    shapes = np.column_stack([np.asarray(native, dtype=np.int64),
                              np.asarray(sides, dtype=np.int64)])
    out = {"min_over_frames_and_rings": int(counts.min()),
           "min_in_bin_0": int(counts[:, 0].min()), "first_four_bins_by_shape": {}}
    for shape in np.unique(shapes, axis=0).tolist():
        where = np.flatnonzero((shapes == shape).all(axis=1))
        populated = where[counts[where].sum(axis=1) > 0]
        if not populated.size:
            continue
        key = "%dx%d_side_%dx%d" % tuple(int(value) for value in shape)
        out["first_four_bins_by_shape"][key] = [int(value)
                                                for value in counts[populated[0], :4]]
    return out


def probe_once(features, labels, patient, suite, resampler, reduction, components):
    """Out-of-fold balanced accuracy, chance-corrected, with its no-refit jackknife.

    The reduction is refitted inside every fold on that fold's training rows, so a held-out
    patient contributes nothing to the basis the probe is fitted in. ``reduction`` selects between
    the whitened PCA capped at the feature count and the scaler alone; see the module docstring for
    why both are reported.

    Returns ``nan`` with a stated reason rather than a number whenever the folds cannot carry a
    probe, so a degenerate cell propagates into the report instead of being filled with chance.
    """
    from representation_analysis.experiments.maps.radial_decoding import fit_reduction

    labels = np.asarray(labels)
    features = np.asarray(features, dtype=np.float64)
    folds = suite.folds(patient)
    if not folds or len(np.unique(labels)) < 2:
        return {"point": float("nan"), "measured": False,
                "why": "the folds are degenerate or the label has one class"}

    predicted = np.empty_like(labels)
    covered = np.zeros(len(labels), dtype=bool)
    widths = []
    for mask in folds:
        if len(np.unique(labels[~mask])) < 2:
            return {"point": float("nan"), "measured": False,
                    "why": "a training fold holds a single class"}
        if reduction == "pca_capped":
            transform, record = fit_reduction(features[~mask], components)
            widths.append(record["components"])
        elif reduction == "scaler_only":
            transform, record = fit_reduction(features[~mask], None)
            widths.append(record["components"])
        else:
            raise KeyError("%r is not a reduction; one of %s" % (reduction, REDUCTIONS))
        fitted = suite.fit_linear(transform(features[~mask]), labels[~mask],
                                  class_weight="balanced")
        predicted[mask] = fitted.predict(transform(features[mask]))
        covered[mask] = True

    point = float(suite.probes.corrected(
        suite.balanced_accuracy(labels, predicted), TARGET_CLASSES))

    replicates = []
    for keep in resampler.leave_one_group_out(patient):
        retained = np.zeros(len(labels), dtype=bool)
        retained[keep] = True
        retained &= covered
        if retained.sum() < 4 or len(np.unique(labels[retained])) < 2:
            continue
        replicates.append(float(suite.probes.corrected(
            suite.balanced_accuracy(labels[retained], predicted[retained]), TARGET_CLASSES)))

    from representation_analysis.resampling import Resampler

    out = Resampler.jackknife(point, replicates).as_dict()
    out["measured"] = True
    out["n_frames"] = int(len(labels))
    out["n_features"] = int(features.shape[1])
    out["components_per_fold"] = widths
    out["components_requested"] = (None if reduction == "scaler_only" else int(components))
    out["reduction"] = reduction
    out["class_weight"] = "balanced"
    out["refit_per_replicate"] = False
    out["predicted"] = predicted
    out["covered"] = covered
    return out


def main() -> None:
    args = parse()
    started = time.time()

    from representation_analysis.experiments.frames import frame_cache
    from representation_analysis.cohorts.brain_subplanes import SUBPLANES
    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.experiments.frames import block_m, head_windows, spectrum
    from representation_analysis.experiments.frames.head_masks import HeadMasks
    from representation_analysis.probes import ProbeSuite
    from representation_analysis.resampling import Resampler

    conditions = [name.strip() for name in args.conditions.split(",") if name.strip()]
    unknown = [name for name in conditions if name not in CONDITIONS]
    if unknown:
        raise SystemExit("not conditions of this control: %s; one of %s"
                         % (unknown, list(CONDITIONS)))

    config = Config()
    repository = config.require_clean_source()
    config.apply_threads()

    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    with np.load(config.paths.cohort_cache("FETAL_PLANES") / "frames.npz",
                 allow_pickle=True) as stored:
        cohort_paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    with np.load(config.paths.data / "fp_emb" / "fp_labels.npz", allow_pickle=True) as stored:
        brain_codes = np.asarray(stored["brain"])[cohort.keep]
    scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])

    rows = np.load(args.rows)
    if args.limit and args.limit < rows.size:
        step = rows.size / float(args.limit)
        rows = rows[np.floor(np.arange(args.limit) * step).astype(np.int64)]
        print("SMOKE: %d rows, even stride" % rows.size, flush=True)

    scanner = scanner_all[rows]
    patient = cohort.patient[rows]
    subplane_names = np.array(list(SUBPLANES) + ["other"])
    subplane = subplane_names[np.where(brain_codes[rows] >= 0, brain_codes[rows],
                                       len(SUBPLANES))]
    if (subplane == "other").any():
        raise SystemExit("%d rows carry no brain sub-plane, so a chance of 1/3 would be wrong "
                         "for them" % int((subplane == "other").sum()))

    paths = [str(cohort_paths[int(row)]) for row in rows.tolist()]
    frames = frame_cache.CachedFrames(args.frame_cache, paths, verify=args.verify_cache)
    crops = head_windows.load_crops(args.crops, np.load(args.rows),
                                    head_windows.CHOSEN_SIDE, (661, 959))

    # ---- geometry first, with no image read -----------------------------------------------
    # The native size comes from the cached array itself and not from the authors' *-orginal-size
    # PNG headers: the array is what the FFT sees, and a header that disagrees with it would make
    # every physical frequency wrong by that ratio. The headers are read anyway, where available,
    # and disagreements are counted rather than resolved.
    native = np.zeros((rows.size, 2), dtype=np.int64)
    for position, path in enumerate(paths):
        shape = np.asarray(frames.frame(path)).shape
        native[position] = (int(shape[1]), int(shape[0]))

    heads = None
    mm_per_px, header_sizes = {}, {}
    if args.annotations and not args.no_physical:
        heads = HeadMasks(config, args.annotations)
        mm_per_px = heads.pixel_sizes()
        header_sizes = heads.native_sizes()
    stems = [Path(path).stem for path in paths]
    header_mismatch = [stems[position] for position in range(rows.size)
                       if stems[position] in header_sizes
                       and tuple(header_sizes[stems[position]]) != tuple(native[position])]

    has_spacing = np.array([stem in mm_per_px for stem in stems])
    spacing = np.full((rows.size, 2), np.nan, dtype=np.float64)
    for position, stem in enumerate(stems):
        if has_spacing[position]:
            spacing[position] = spectrum.native_spacing(
                mm_per_px[stem], (int(native[position, 0]), int(native[position, 1])))

    want_physical = bool(not args.no_physical and has_spacing.any())
    limit = (spectrum.physical_limit(spacing[has_spacing].tolist()) if want_physical
             else float("nan"))

    # The analysed shape per condition, needed BEFORE the image pass because the physical axis's
    # bin count depends on it: a ring narrower than the coarsest image's frequency step comes back
    # empty, and dropping those rows selected 114 Voluson E6 frames against 25 Aloka in the smoke
    # run. See spectrum.resolvable_bins.
    sides = {condition: np.zeros((rows.size, 2), dtype=np.int64) for condition in conditions}
    for condition in conditions:
        for position, row in enumerate(rows.tolist()):
            if condition == "none":
                sides[condition][position] = native[position]
            else:
                crop = crops[condition][int(row)]
                left, top, right, bottom = crop.on(int(native[position, 1]),
                                                   int(native[position, 0]))
                sides[condition][position] = (right - left, bottom - top)

    physical_bins, worst_step = {}, {}
    for condition in conditions:
        if not want_physical:
            physical_bins[condition] = 0
            continue
        steps = [spectrum.frequency_step((int(sides[condition][position, 1]),
                                          int(sides[condition][position, 0])),
                                         tuple(spacing[position]))
                 for position in np.flatnonzero(has_spacing).tolist()]
        worst_step[condition] = float(max(steps))
        physical_bins[condition] = spectrum.resolvable_bins(limit, steps)
        print("physical axis, %s: 0 to %.4f cycles/mm in %d bins (coarsest step %.4f), "
              "%d of %d rows have a spacing"
              % (condition, limit, physical_bins[condition], worst_step[condition],
                 int(has_spacing.sum()), rows.size), flush=True)

    # ---- one pass over the images, every requested condition per frame ---------------------
    def width_of(condition, axis):
        """Feature count of one arm. The two cycles/mm-derived arms share a width by design."""
        return spectrum.BINS if axis == "normalised" else max(1, physical_bins[condition])

    profiles = {(condition, axis): np.full((rows.size, width_of(condition, axis)), np.nan)
                for condition in conditions for axis in AXES}
    ring_counts = {(condition, axis): np.zeros((rows.size, width_of(condition, axis)),
                                               dtype=np.int64)
                   for condition in conditions for axis in AXES}
    unplaced: dict = {condition: [] for condition in conditions}

    from PIL import Image

    for position, (row, path) in enumerate(zip(rows.tolist(), paths)):
        whole = Image.fromarray(np.asarray(frames.frame(path), dtype=np.uint8))
        for condition in conditions:
            if condition == "none":
                region = whole
            else:
                crop = crops[condition][int(row)]
                if not crop.placed:
                    unplaced[condition].append(int(row))
                    continue
                region = whole.crop(crop.on(whole.height, whole.width))
            if (region.width, region.height) != tuple(int(v) for v in sides[condition][position]):
                raise SystemExit(
                    "row %d: the crop measured before the image pass is %s and the crop taken "
                    "during it is %s. One of the two reads Crop.on differently and the physical "
                    "bin count was sized on the wrong one."
                    % (row, tuple(sides[condition][position]), (region.width, region.height)))
            # One transform, three ring assignments. Binning the same coefficients is what makes
            # the three arms comparable by construction rather than by coincidence.
            power, grids = spectrum.prepared(spectrum.greyscale(region))
            radius = spectrum.normalised_radius(grids)
            values, counts = spectrum.profile_from(power, radius, spectrum.NYQUIST,
                                                   spectrum.BINS)
            profiles[(condition, "normalised")][position] = values
            ring_counts[(condition, "normalised")][position] = counts
            if want_physical and has_spacing[position]:
                matched = physical_bins[condition]
                values, counts = spectrum.profile_from(power, radius, spectrum.NYQUIST, matched)
                profiles[(condition, "normalised_matched")][position] = values
                ring_counts[(condition, "normalised_matched")][position] = counts
                values, counts = spectrum.profile_from(
                    power, spectrum.physical_radius(grids, tuple(spacing[position])),
                    limit, matched)
                profiles[(condition, "physical")][position] = values
                ring_counts[(condition, "physical")][position] = counts
        if position % 250 == 0:
            print("  spectra %d/%d  %.1fs" % (position, rows.size, time.time() - started),
                  flush=True)

    for condition, missing in unplaced.items():
        if missing:
            raise SystemExit(
                "%d rows have no %s window, so the row set and the crop file disagree about "
                "which frames carry both windows: first %s"
                % (len(missing), condition, missing[:5]))

    # ---- probes -----------------------------------------------------------------------------
    suite = ProbeSuite(config)
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    per_frame: dict = {}
    results: dict = {}

    def run(block_key, features, usable):
        """One probe cell per target per reduction, on the rows whose features are finite."""
        out = {"n_frames": int(usable.sum()),
               "n_dropped_non_finite": int((~usable).sum()),
               "dropped_per_scanner": {machine: int(((~usable) & (scanner == machine)).sum())
                                       for machine in sorted(set(scanner.tolist()))}}
        if usable.sum() < 25 or len(np.unique(scanner[usable])) < 2:
            out["measured"] = False
            out["why"] = "fewer than 25 usable rows, or a single scanner among them"
            results[block_key] = out
            return
        for target, labels in (("scanner", scanner), ("subplane", subplane)):
            for reduction in REDUCTIONS:
                got = probe_once(features[usable], labels[usable], patient[usable],
                                 suite, resampler, reduction, args.components)
                name = "%s.%s" % (target, reduction)
                if got.get("measured"):
                    per_frame["%s|%s" % ("|".join(block_key), name)] = {
                        "row": rows[usable],
                        "predicted": got.pop("predicted").astype(str),
                        "covered": got.pop("covered")}
                else:
                    got.pop("predicted", None)
                    got.pop("covered", None)
                out[name] = got
        results[block_key] = out

    for condition in conditions:
        geometry, names = spectrum.geometry_features(native, sides[condition])
        run((condition, "geometry", "-"), geometry, np.ones(rows.size, dtype=bool))
        results[(condition, "geometry", "-")]["columns"] = names
        results[(condition, "geometry", "-")]["distinct_shapes"] = {
            key: {machine: int((scanner[np.array(where)] == machine).sum())
                  for machine in sorted(set(scanner.tolist()))}
            for key, where in spectrum.size_classes(native, sides[condition]).items()}
        if want_physical:
            with_spacing, names = spectrum.geometry_features(
                native, sides[condition], spacing)
            run((condition, "geometry_spacing", "-"), with_spacing, has_spacing)
            results[(condition, "geometry_spacing", "-")]["columns"] = names

        for axis in AXES:
            if axis != "normalised" and not want_physical:
                continue
            table = profiles[(condition, axis)]
            for band in BANDS:
                # The bands are quarters of whatever axis this is, so the slice has to be taken
                # against THIS arm's bin count. The physical axis is not 64 bins wide.
                columns = spectrum.band_slice(band, width_of(condition, axis))
                features = table[:, columns]
                usable = np.isfinite(features).all(axis=1)
                if axis != "normalised":
                    # Both cycles/mm-derived arms are only defined where a spacing exists, and
                    # normalised_matched is restricted to the same rows so that it is a width
                    # control for the physical arm and not also a row control.
                    usable &= has_spacing
                run((condition, axis, band), features, usable)
                print("%-14s %-10s %-11s  n=%4d  %.1fs"
                      % (condition, axis, band, int(usable.sum()), time.time() - started),
                      flush=True)

    # ---- report -----------------------------------------------------------------------------
    report = {
        "design": __doc__,
        "commit": args.commit,
        "repository": repository,
        "provenance": config.provenance(),
        "cohort": "FETAL_PLANES",
        "row_set": str(args.rows),
        "n_frames": int(rows.size),
        "per_scanner_frames": {machine: int((scanner == machine).sum())
                               for machine in sorted(set(scanner.tolist()))},
        "conditions": conditions,
        "restriction": {condition: block_m.restriction_record(condition, rows, rows)
                        for condition in conditions},
        "spectrum": {
            "bins": spectrum.BINS,
            "statistic": "log10 of the ring mean of |F|^2 / (H*W)",
            "jensen_note": ("log of the ring mean, NOT the ring mean of the log; the two differ "
                            "by a gap that grows with the ring's variance"),
            "power_vs_magnitude": ("immaterial to every accuracy here: log|F|^2 = 2 log|F| and "
                                   "every probe standardises inside its fold"),
            "taper": "np.hanning on each axis, separable, zero at both ends",
            "mean_removed_before_taper": True,
            "dc_note": ("removing the mean before tapering leaves a residual at zero frequency, "
                        "confined to bin 0; the full_no_dc band is the diagnostic for it"),
            "physical_axis": {
                "computed": want_physical,
                "limit_cycles_per_mm": (None if not want_physical else float(limit)),
                "bins_per_condition": {condition: int(physical_bins[condition])
                                       for condition in conditions},
                "coarsest_frequency_step_cycles_per_mm": {
                    condition: worst_step.get(condition) for condition in conditions},
                "bin_count_note": ("not 64: a ring narrower than the coarsest image's frequency "
                                   "step comes back empty, and dropping those rows selected 114 "
                                   "Voluson E6 frames against 25 Aloka and 16 Voluson S10 in the "
                                   "200-row smoke run. Binned at what the coarsest image "
                                   "resolves instead; see spectrum.resolvable_bins"),
                "rows_with_spacing": int(has_spacing.sum()),
                "spacing_source": ("annotator mm/px on the 959 x 661 grid, carried to each "
                                   "native axis; readings off the burnt-in scale, not DICOM"),
            },
        },
        "geometry_leak": {
            "native_sizes": shape_table(native, scanner),
            "analysed_shapes": {condition: shape_table(
                np.column_stack([native, sides[condition]]), scanner)
                for condition in conditions},
            "crop_side_native": {condition:
                                 sorted({int(v) for v in sides[condition][:, 0].tolist()})
                                 for condition in conditions},
            "reading": ("the analysed array's shape is itself a scanner label on this row set; "
                        "every spectral cell must be read against the geometry floor"),
        },
        "header_size_mismatch": {"n": len(header_mismatch), "first": header_mismatch[:5]},
        "ring_counts": {
            "%s.%s" % (condition, axis): ring_count_table(
                ring_counts[(condition, axis)], native, sides[condition])
            for condition in conditions for axis in AXES
            if np.isfinite(profiles[(condition, axis)]).any()
        },
        "probe": {
            "estimator": "multinomial logistic regression",
            "C": float(config.probes.logistic_c),
            "max_iter": int(config.probes.max_iter),
            "class_weight": "balanced",
            "folds": "patient-grouped, deterministic unique[i::5]",
            "metric": "mean per-class recall, chance-corrected against 3 declared classes",
            "reduction": {
                "pca_capped": ("StandardScaler then whitened PCA to min(%d, n_features, n_train) "
                               "components, svd_solver full, float64, fitted on the training rows "
                               "of each fold" % args.components),
                "scaler_only": "StandardScaler inside each fold, no PCA",
                "why_both": ("the cap binds on every band here, so the two differ; the column to "
                             "join against the encoder and pixel table is the one those arms "
                             "used"),
            },
            "interval": "delete-a-patient-group jackknife over %d groups, no refit"
                        % config.probes.jackknife_groups,
            "differs_from_r4": ("radial_decoding.probe_bin leaves class_weight alone and reports "
                                "a separately subsampled balanced arm; this reweights. Two "
                                "different corrections, not interchangeable columns"),
        },
        "results": {"|".join(key): value for key, value in results.items()},
        "seconds": round(time.time() - started, 1),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("wrote %s" % out, flush=True)

    if args.profiles_out:
        destination = Path(args.profiles_out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"row": rows, "scanner": scanner, "subplane": subplane, "patient": patient,
                   "native": native, "spacing": spacing, "has_spacing": has_spacing,
                   "physical_limit": np.array([limit])}
        for condition in conditions:
            payload["side.%s" % condition] = sides[condition]
            for axis in AXES:
                payload["profile.%s.%s" % (condition, axis)] = profiles[(condition, axis)]
                payload["counts.%s.%s" % (condition, axis)] = ring_counts[(condition, axis)]
        for name, block in per_frame.items():
            for field, values in block.items():
                payload["oof.%s.%s" % (name, field)] = values
        np.savez_compressed(destination, **payload)
        print("wrote %s" % destination, flush=True)

    # One line per spectral cell beside its floor, so the comparison the report exists for is
    # visible in the log and not only in the JSON.
    print("\n%-14s %-16s %-11s %-9s %8s %8s" % ("condition", "axis", "band", "target",
                                                "scanner", "subplane"), flush=True)
    for condition in conditions:
        for axis in ("geometry", "geometry_spacing") + AXES:
            for band in (("-",) if axis.startswith("geometry") else BANDS):
                block = results.get((condition, axis, band))
                if not block:
                    continue
                def show(target):
                    got = block.get("%s.pca_capped" % target)
                    if not isinstance(got, dict) or not got.get("measured"):
                        return "    n/a"
                    return "%8.3f" % got["point"]
                print("%-14s %-16s %-11s %-9s %s %s"
                      % (condition, axis, band, "pca_capped", show("scanner"),
                         show("subplane")), flush=True)


if __name__ == "__main__":
    main()
