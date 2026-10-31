#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does the ring average measure the frequency it claims, and does the physical axis fix the grid?

Run anywhere, no dataset and no GPU::

    PYTHONPATH=src python checks/check_spectrum.py --out <folder>/spectrum.json

Synthetic throughout, deliberately. Every assertion here has a closed-form answer, so a failure
names a wrong formula rather than a surprising cohort. What the check cannot do is tell you the
spectra of the real frames are informative; that is the probe's job.

The two groups that matter:

**The ring average finds a known frequency.** A single sinusoid at ``f0`` cycles per pixel must put
its peak in the ring that contains ``f0``, from either axis, with the ring populations matching a
brute-force count of the Fourier plane. Three invariances are exact rather than approximate and are
asserted as such: adding a constant changes nothing (the mean is removed first), scaling the image
by ``c`` shifts every log bin by exactly ``2 log10 c`` (which is also why power against magnitude
cannot move a probe that standardises), and a constant image has no log spectrum at all.

**The physical axis makes two sampling grids agree, and the normalised axis does not.** One physical
pattern -- the same cycles per millimetre -- is sampled on two grids whose pixel spacing differs by
the ratio Aloka and Voluson E6 differ by. On the normalised axis the two land in DIFFERENT rings,
which is the confound stated in :mod:`representation_analysis.experiments.frames.spectrum`; on the common
cycles/mm axis they land in the SAME ring. The check asserts both halves, because the control is
only worth running if it demonstrably removes what it is for.

**The geometry leak is asserted as a number, not described.** ``Crop.on`` turns the 179-px window
into 106 native pixels on Aloka's 640 x 392, 179 on both Voluson E6 sizes and 212 on Voluson S10's
1137 x 787. Those four integers decide the scanner on the shared row set, so they are pinned here:
if a later change to the crop conversion moves them, this check fails and the geometry floor in
``run_spectrum_probe.py`` has to be re-read before any spectral number is quoted again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402

CASES: list = []


def check(name: str, got, want, tolerance: float = 0.0, note: str = "") -> None:
    """Record one comparison. ``tolerance`` 0 means exact, which most of these are."""
    if isinstance(want, bool) or isinstance(got, bool) or want is None \
            or isinstance(want, (str, tuple, list)):
        passed = got == want
        difference = None
    else:
        difference = float(abs(np.asarray(got, dtype=np.float64)
                               - np.asarray(want, dtype=np.float64)).max())
        passed = difference <= tolerance
    CASES.append({"name": name, "got": got, "want": want, "difference": difference,
                  "tolerance": tolerance, "passed": bool(passed), "note": note})


def sinusoid(height: int, width: int, cycles_per_pixel: float, axis: str) -> np.ndarray:
    """A plane wave of a known frequency, on a mid-grey background."""
    if axis == "x":
        phase = 2.0 * np.pi * cycles_per_pixel * np.arange(width)[None, :]
        return 128.0 + 60.0 * np.cos(np.broadcast_to(phase, (height, width)))
    phase = 2.0 * np.pi * cycles_per_pixel * np.arange(height)[:, None]
    return 128.0 + 60.0 * np.cos(np.broadcast_to(phase, (height, width)))


def ring_of(frequency: float, bins: int, limit: float) -> int:
    """Which ring a frequency falls in, by the same edges the module builds."""
    edges = np.linspace(0.0, limit, bins + 1)
    return int(np.clip(np.digitize([frequency], edges)[0] - 1, 0, bins - 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="checks/reports/spectrum.json")
    args = ap.parse_args()

    from representation_analysis.experiments.frames import spectrum
    from representation_analysis.experiments.frames.head_windows import CHOSEN_SIDE, Crop

    # ---- bands -------------------------------------------------------------------------------
    low = spectrum.band_slice("low")
    high = spectrum.band_slice("high")
    check("band.low", (low.start, low.stop), (0, 16))
    check("band.high", (high.start, high.stop), (48, 64))
    check("band.full", (spectrum.band_slice("full").start,
                        spectrum.band_slice("full").stop), (0, 64))
    check("band.full_no_dc", (spectrum.band_slice("full_no_dc").start,
                              spectrum.band_slice("full_no_dc").stop), (1, 64))
    check("band.low_and_high_disjoint", low.stop <= high.start, True,
          note="the two controls must not share a bin")
    check("band.unknown_refused",
          _raises(spectrum.band_slice, "middle"), "KeyError")

    # ---- the ring average finds a known frequency ---------------------------------------------
    for frequency in (0.05, 0.17, 0.33, 0.44):
        for axis in ("x", "y"):
            profile, counts = spectrum.normalised_profile(
                sinusoid(256, 320, frequency, axis))
            check("peak_ring.f%.2f.%s" % (frequency, axis),
                  int(np.nanargmax(profile)), ring_of(frequency, spectrum.BINS, 0.5),
                  note="a single sinusoid peaks in the ring holding its frequency")

    profile, counts = spectrum.normalised_profile(sinusoid(256, 320, 0.17, "x"))
    vertical, horizontal = spectrum.frequency_grids(256, 320)
    radius = np.sqrt(horizontal ** 2 + vertical ** 2)
    check("ring_counts.total", int(counts.sum()), int((radius <= 0.5).sum()),
          note="every coefficient inside the Nyquist disc lands in exactly one ring")
    check("ring_counts.brute_force",
          counts.tolist(),
          np.bincount(np.clip((radius[radius <= 0.5] / 0.5 * spectrum.BINS).astype(int),
                              0, spectrum.BINS - 1),
                      minlength=spectrum.BINS).tolist(),
          note="digitize and a direct floor agree on every bin")
    check("ring_counts.all_populated", int((counts == 0).sum()), 0,
          note="a 256x320 image populates all 64 rings")

    # ---- the three exact invariances ----------------------------------------------------------
    image = sinusoid(200, 200, 0.21, "x")
    base, _ = spectrum.normalised_profile(image)
    shifted, _ = spectrum.normalised_profile(image + 37.0)
    check("invariance.added_constant", shifted, base, 1e-9,
          note="the mean is removed, so a brightness offset is invisible -- but NOT bit-exactly: "
               "(x + c).mean() is not x.mean() + c in floating point, so the mean-removed arrays "
               "differ in their last bits and the log profile by about 8e-12")
    scaled, _ = spectrum.normalised_profile(image * 3.0)
    check("invariance.scaled_by_3", scaled - base,
          np.full(spectrum.BINS, 2.0 * np.log10(3.0)), 1e-9,
          note="log10 of power shifts by 2 log10 c, which is why |F|^2 against |F| cannot move "
               "a probe that standardises inside its fold. Measured gap about 1e-11: scaling "
               "then transforming is not bit-identical to scaling the transform")
    flat, _ = spectrum.normalised_profile(np.full((64, 64), 42.0))
    check("constant_image.all_non_finite", bool(np.isfinite(flat).any()), False,
          note="zero power gives -inf and is dropped by the caller, never clamped")

    # ---- the physical axis fixes what the normalised axis cannot ------------------------------
    # One physical pattern at 0.8 cycles/mm, sampled on two grids. The spacings are Aloka's and
    # Voluson E6's, so the ratio is the one that matters on this cohort.
    cycles_per_mm = 0.8
    fine, coarse = 0.10, 0.15  # mm per pixel
    limit = spectrum.physical_limit([(fine, fine), (coarse, coarse)])
    check("physical_limit", limit, 1.0 / (2.0 * coarse), 1e-12,
          note="the coarsest axis in the set sets the common outer edge")

    rings_normalised, rings_physical = [], []
    for spacing in (fine, coarse):
        grey = sinusoid(256, 256, cycles_per_mm * spacing, "x")
        values, _ = spectrum.normalised_profile(grey)
        rings_normalised.append(int(np.nanargmax(values)))
        values, _ = spectrum.physical_profile(grey, (spacing, spacing), limit)
        rings_physical.append(int(np.nanargmax(values)))
    check("physical.same_ring_on_both_grids", rings_physical[0], rings_physical[1],
          note="one physical frequency, one bin, whatever the sampling grid")
    check("physical.expected_ring", rings_physical[0],
          ring_of(cycles_per_mm, spectrum.BINS, limit))
    check("normalised.different_ring_on_each_grid",
          rings_normalised[0] != rings_normalised[1], True,
          note="THE CONFOUND: the same physical pattern is a different feature column per "
               "scanner on the specified axis")

    # ---- the physical axis must be binned at what the coarsest image resolves -----------------
    # The regression this guards: at 64 bins the crop arm's rings were narrower than a 179-px
    # Voluson E6 crop's frequency step, so rings 1 and 2 held no coefficient and the full and low
    # bands dropped 155 of 200 frames, 114 of them E6.
    check("frequency_step.square", spectrum.frequency_step((100, 100), (0.5, 0.5)),
          1.0 / 50.0, 1e-15)
    check("frequency_step.takes_the_coarser_axis",
          spectrum.frequency_step((100, 200), (0.5, 0.5)), 1.0 / 50.0, 1e-15,
          note="the 100-sample axis resolves 1/50 and the 200-sample axis 1/100; the coarser one "
               "decides whether a ring can be populated")
    check("resolvable_bins.caps_at_64", spectrum.resolvable_bins(1.0, [1e-6]), 64)
    check("resolvable_bins.floors_at_4", spectrum.resolvable_bins(1.0, [10.0]), 4)
    check("resolvable_bins.exact_ratio", spectrum.resolvable_bins(1.0, [0.03]), 33,
          note="floor(1.0 / 0.03)")
    check("resolvable_bins.refuses_empty",
          _raises(spectrum.resolvable_bins, 1.0, []), "ValueError")
    check("resolvable_bins.refuses_zero_limit",
          _raises(spectrum.resolvable_bins, 0.0, [0.01]), "ValueError")

    # End to end on the geometry that actually failed. The cohort-wide outer edge is set by the
    # COARSEST frame (0.9932 cycles/mm in the smoke run), while the emptiness is caused by the
    # frame of smallest physical EXTENT: a 179-px crop at 0.112 mm/px spans 20 mm, so it resolves
    # frequencies only every 0.0499 cycles/mm against a 64-bin width of 0.0155. That reproduces
    # the observed ring populations [1, 0, 0, 4] exactly.
    measured_limit = 0.9931951578187936
    tight = (0.112, 0.112)
    step = spectrum.frequency_step((179, 179), tight)
    chosen = spectrum.resolvable_bins(measured_limit, [step])
    image_179 = sinusoid(179, 179, 0.2, "x")
    over, counts_over = spectrum.physical_profile(image_179, tight, measured_limit, bins=64)
    check("physical.empty_rings_at_64_bins", int((counts_over == 0).sum()), 5,
          note="THE REGRESSION, reproduced: binning a 20 mm crop at the specified 64 rings "
               "leaves five of them empty")
    check("physical.observed_ring_populations", counts_over[:4].tolist(), [1, 0, 0, 4],
          note="the exact counts the 200-row smoke run reported for a 179-px Voluson E6 crop")
    values, counts = spectrum.physical_profile(image_179, tight, measured_limit, bins=chosen)
    check("physical.no_empty_ring_at_resolvable_bins", int((counts == 0).sum()), 0,
          note="%d bins chosen at a step of %.4f cycles/mm" % (chosen, step))
    check("physical.all_finite_at_resolvable_bins", bool(np.isfinite(values).all()), True)
    check("physical.chosen_bins_for_the_tight_crop", chosen, 19)

    # The width control: the specified axis re-binned at the physical arm's own bin count, so a
    # drop from normalised to physical cannot be read as a feature-count effect.
    matched, matched_counts = spectrum.normalised_profile(image_179, bins=chosen)
    check("matched.width_equals_physical", len(matched), len(values),
          note="normalised_matched and physical must have the same feature count or the "
               "comparison between them is confounded by width")
    check("matched.no_empty_ring", int((matched_counts == 0).sum()), 0)
    check("matched.differs_from_physical", bool(np.allclose(matched, values)), False,
          note="same width, same transform, different ring assignment: so a difference between "
               "them is the axis and nothing else")

    # One transform, three bins of it: assert the arms really do share the coefficients.
    power, grids = spectrum.prepared(image_179)
    direct = spectrum.profile_from(power, spectrum.normalised_radius(grids),
                                   spectrum.NYQUIST, spectrum.BINS)[0]
    wrapped = spectrum.normalised_profile(image_179)[0]
    check("prepared.one_transform_three_bins", direct, wrapped, 0.0,
          note="exact: profile_from over prepared() is the same arithmetic the wrapper runs")

    # ---- spacing arithmetic -------------------------------------------------------------------
    spacing_e6 = spectrum.native_spacing(0.30, (959, 661))
    check("native_spacing.e6_isotropic", spacing_e6[0], spacing_e6[1], 1e-15,
          note="the annotation grid IS Voluson E6's native grid, so no rescaling happens")
    spacing_aloka = spectrum.native_spacing(0.30, (640, 392))
    check("native_spacing.aloka_x", spacing_aloka[0], 0.30 * 959.0 / 640.0, 1e-15)
    check("native_spacing.aloka_y", spacing_aloka[1], 0.30 * 661.0 / 392.0, 1e-15)
    check("native_spacing.aloka_anisotropy", spacing_aloka[1] / spacing_aloka[0], 1.1247, 1e-3,
          note="about 12.5%, the figure the work order records for the Aloka mask warp")
    check("native_spacing.refuses_zero_mm", _raises(spectrum.native_spacing, 0.0, (959, 661)),
          "ValueError")

    # ---- the geometry leak, pinned as four integers -------------------------------------------
    # Five native sizes, not four. 959 x 496 was found in the 200-row smoke run: one Voluson E6
    # frame, so a third E6 size exists on the shared rows. `run_size_probe.py`'s premise is that
    # "Voluson E6 is the one cohort that carries two sizes", which that frame contradicts; its
    # two-class design would mislabel or silently exclude such rows. Flagged for the integrator,
    # not fixed here. Every one of the five shapes belongs to exactly one scanner.
    expected = {"Aloka 640x392": 106, "Voluson E6 959x496": 134, "Voluson E6 959x661": 179,
                "Voluson E6 961x663": 179, "Voluson S10 1137x787": 212}
    for label, want in expected.items():
        width, height = (int(v) for v in label.split()[-1].split("x"))
        crop = Crop(0, 0, 0, CHOSEN_SIDE, (661, 959), True)
        left, top, right, bottom = crop.on(height, width)
        check("crop_side.%s" % label.replace(" ", "_"), right - left, want,
              note="the analysed square's native side; these four integers decide the scanner")
        check("crop_square.%s" % label.replace(" ", "_"), right - left, bottom - top,
              note="Crop.on returns a square")

    sides = np.array([[106, 106], [179, 179], [212, 212]])
    natives = np.array([[640, 392], [959, 661], [1137, 787]])
    features, names = spectrum.geometry_features(natives, sides)
    check("geometry_features.shape", list(features.shape), [3, 4])
    check("geometry_features.names", names, list(spectrum.GEOMETRY_COLUMNS))
    with_spacing, names = spectrum.geometry_features(
        natives, sides, np.array([[0.45, 0.51], [0.30, 0.30], [0.25, 0.25]]))
    check("geometry_features.spacing_shape", list(with_spacing.shape), [3, 8])
    check("geometry_features.spacing_names", names,
          list(spectrum.GEOMETRY_COLUMNS) + list(spectrum.SPACING_COLUMNS))
    check("geometry_features.refuses_mismatch",
          _raises(spectrum.geometry_features, natives, sides[:2]), "ValueError")
    buckets = spectrum.size_classes(natives, sides)
    check("size_classes.one_bucket_per_shape", len(buckets), 3,
          note="each shape appears under one scanner only on this cohort, which is the leak")

    # ---- refusals -----------------------------------------------------------------------------
    check("taper.refuses_tiny", _raises(spectrum.taper, 3, 64), "ValueError")
    check("transform.refuses_3d",
          _raises(spectrum.transform, np.zeros((8, 8, 3))), "ValueError")
    check("ring_means.refuses_unsorted_edges",
          _raises(spectrum.ring_means, np.zeros((4, 4)), np.zeros((4, 4)),
                  np.array([0.0, 0.5, 0.2])), "ValueError")
    check("physical_limit.refuses_empty", _raises(spectrum.physical_limit, []), "ValueError")

    # ---- report -------------------------------------------------------------------------------
    passed = sum(1 for case in CASES if case["passed"])
    report = {"design": __doc__, "stamp": stamp(),
              "checked": len(CASES), "passed": passed,
              "failed": [case for case in CASES if not case["passed"]],
              "cases": CASES}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("%d checked, %d passed, %d failed -> %s"
          % (len(CASES), passed, len(CASES) - passed, out))
    for case in CASES:
        if not case["passed"]:
            print("  FAIL %s: got %r want %r" % (case["name"], case["got"], case["want"]))
    raise SystemExit(0 if passed == len(CASES) else 1)


def _raises(function, *arguments) -> str:
    """The exception type a call raises, as a name, or ``"no exception"``.

    A refusal is part of these modules' behaviour -- a wrong edge array or a 3-px image must stop
    rather than return something shaped correctly -- so the refusals are checked like any value.
    """
    try:
        function(*arguments)
    except Exception as why:  # noqa: BLE001 - the type IS the assertion
        return type(why).__name__
    return "no exception"


if __name__ == "__main__":
    main()
