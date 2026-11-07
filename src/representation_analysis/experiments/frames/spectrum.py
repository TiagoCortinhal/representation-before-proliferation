# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Radially averaged power spectra of the frames the encoders were given. CPU, no re-extraction.

The head-only control asks whether the scanner is readable from head tissue or from what surrounds
it, and answers with 16 encoders. This asks something cheaper and more basic: how much of the
scanner is already in the **second-order statistics** of the pixels. One 64-number summary per
image -- the power spectrum averaged over rings of spatial frequency -- carries speckle grain,
transducer bandwidth, log-compression, scan conversion and whatever sharpening the machine applies,
and carries almost nothing else. If the scanner probe reaches encoder-level accuracy from 64 ring
averages, no claim about what a foundation model "encodes" can rest on scanner decodability alone.

**No image is altered and nothing is re-extracted.** The input is the cached no-text native frame,
which is the array ``FrameSource.frame`` produced for the extraction, cropped with the very
``Crop.on`` that ``Controls.window_crop`` uses. Greyscale is ``PIL``'s ``convert("L")``, the same
conversion :mod:`representation_analysis.pixels` uses, so the spectral arm and the pixel arm see
one greyscale and a difference between them is not a difference in colour handling.

## The confound this module exists to measure, not to hide

Native resolution is a scanner label. The shared row set holds Aloka at 640 x 392 on all 469 rows
and Voluson S10 at 1137 x 787 on all 236; Voluson E6 carries 959 x 661 and 961 x 663 and nothing
else. ``head_window`` inherits it: the 179-px square on the annotation grid becomes a native side
of **106 px on Aloka, 179 on both E6 sizes and 212 on S10**, because :meth:`Crop.on` converts by
proportion of the grid. So the side of the analysed square, on its own, separates the three
machines perfectly, and so does the frame's shape.

A ring average on the normalised axis does not escape that. Bin ``k`` is the band
``[k, k+1) / (2 * 64)`` cycles per PIXEL on every frame, and a pixel is a different distance on
each machine, so the same bin index reads a different physical band per scanner. Three further
routes, all pure geometry:

* **millimetres per pixel.** Bin ``k`` on Aloka and bin ``k`` on S10 are not the same cycles/mm;
* **ring population.** A 106-px crop has about a twentieth of the Fourier samples of a 959-px
  frame, so each ring mean is estimated with correspondingly more noise, and the noise level is
  itself scanner-determined;
* **the taper.** ``np.hanning`` is zero at both ends, so it discards two rows and two columns:
  1.9% of a 106-px crop against 0.2% of a 959-px frame.

This is the failure mode already recorded for SAM, whose padded visible extent decides the scanner
on 2,563 of 2,563 rows. A probe that reaches 1.0 here would be consistent with "the machine has a
spectral signature" and equally consistent with "the array has a scanner-shaped size", and the
normalised-axis arm alone cannot separate them.

So this module computes **two** profiles from the same Fourier transform:

``normalised``  rings of ``sqrt(fx^2 + fy^2)`` in cycles per pixel, 64 bins to the Nyquist 0.5.
                The arm as specified, and the one whose scanner number must be read beside the
                geometry floor rather than on its own.
``physical``    rings of ``sqrt((fx/sx)^2 + (fy/sy)^2)`` in cycles per MILLIMETRE, on one common
                edge array shared by every frame, truncated at the lowest Nyquist in the cohort so
                that every frame actually covers every bin. Bin ``k`` is then the same physical
                band on all three machines. Its bin COUNT is not 64 but whatever the coarsest image
                in the set can resolve -- see :func:`resolvable_bins`, and the measured failure
                that put it there.

Re-binning a transform is not altering an image: the same ``fft2`` output is weighted into
different rings. ``sx`` and ``sy`` come from the annotators' per-frame mm/px on the 959 grid,
carried to the native grid per axis -- ``sx = mmpx * 959 / W``, ``sy = mmpx * 661 / H`` -- which is
anisotropic on Aloka by about 12.5% exactly as the work order's mask warp records. Block M's
caveat applies unchanged: those are readings off a burnt-in scale, not DICOM spacing.

The **geometry floor** in :func:`geometry_features` closes the argument from the other side. Give
the probe nothing but the numbers that describe the grid -- native width and height, the crop's
native side in each axis, optionally the spacings -- and read what it gets. That is the accuracy
available from size alone, and no spectral number above it is evidence of anything spectral.

## Choices that are not free, and what they cost

**Mean removed, then tapered, in that order.** Subtracting the mean before the taper leaves a
residual at zero frequency, because a zero-mean signal multiplied by a non-constant window no
longer has zero mean. The residual is confined to the lowest ring, so bin 0 is reported and
:func:`band_slice` keeps it, but ``run_spectrum_probe.py`` also probes the full band with bin 0
dropped. Tapering first and then removing the mean would put the correction into every bin instead
of one, which is worse and harder to describe.

**log10 of the ring mean of power, not the ring mean of log power.** The two differ by a Jensen
gap that grows with the ring's variance, so they are different statistics and the choice has to be
recorded. Power against magnitude does NOT matter here and the report says so rather than leaving
it to be rediscovered: ``log |F|^2 = 2 log |F|``, a scale factor, and every probe below fits a
``StandardScaler`` inside its fold, so the two give bit-comparable accuracies.

**A constant image has no log spectrum.** All-flat input gives identically zero power and
``-inf``, which is a real refusal and not a small number: such a row is dropped, counted and
reported per scanner rather than clamped to a floor that would read as a measurement.
"""

from __future__ import annotations

import numpy as np

BINS = 64
"""Rings from zero to the Nyquist frequency, as specified."""

LOW_BAND = slice(0, BINS // 4)
"""The lowest quarter of the frequencies: bins 0-15. Anatomy, shadow, the cone's gross shape."""

HIGH_BAND = slice(3 * BINS // 4, BINS)
"""The highest quarter: bins 48-63. Speckle grain, interpolation kernel, sharpening."""

NYQUIST = 0.5
"""Cycles per pixel at the Nyquist limit, the outer edge of the normalised axis."""

ANNOTATION_GRID = (959, 661)
"""(width, height) of the grid the masks and the mm/px readings were taken on.

Duplicated from ``head_masks.ANNOTATION_GRID`` as (width, height) rather than imported, because
that constant is stored (width, height) and this module's callers work in (height, width) for
arrays; :func:`native_spacing` asserts the pair it was given rather than trusting an order."""


def greyscale(image) -> np.ndarray:
    """One frame as float64 luma, through PIL's ``convert("L")``.

    The same conversion the pixel baseline uses. Taking a channel mean instead would be a second
    greyscale in the same table: the ITU-R 601-2 luma of ``convert("L")`` weights the channels
    0.299/0.587/0.114, and burnt-in graphics are not grey, so the two differ exactly where the
    screen furniture is.
    """
    from PIL import Image

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    return np.asarray(image.convert("L"), dtype=np.float64)


def taper(height: int, width: int) -> np.ndarray:
    """Separable Hann window, ``np.hanning`` on each axis.

    Separable rather than radial: a radial Hann on a non-square frame is not a window of one
    length and would taper the two axes by different fractions of their extent, which is a
    scanner-dependent transformation on a cohort whose aspect ratios differ by scanner.

    ``np.hanning(n)`` is the symmetric window, zero at both ends. The periodic variant is the
    better spectral-estimation choice and is NOT used, because "a Hann window" in the image
    literature means this one and the difference is one sample in a hundred at worst. What the
    choice costs is recorded: two rows and two columns are annihilated, which is 1.9% of a 106-px
    Aloka crop and 0.2% of a 959-px Voluson E6 frame.
    """
    if height < 4 or width < 4:
        raise ValueError("a %dx%d image is too small to taper and ring-average" % (height, width))
    return np.outer(np.hanning(height), np.hanning(width))


def transform(grey: np.ndarray) -> np.ndarray:
    """Power at every Fourier coefficient: mean removed, tapered, ``fft2``, modulus squared.

    Divided by the sample count so the scale is comparable between a 106-px crop and a 959-px
    frame. Immaterial to any probe here -- the in-fold standardiser removes it -- and kept so that
    a profile can be read and plotted without knowing the image size.
    """
    grey = np.asarray(grey, dtype=np.float64)
    if grey.ndim != 2:
        raise ValueError("expected one 2-D greyscale image, got shape %s" % (grey.shape,))
    height, width = grey.shape
    windowed = (grey - grey.mean()) * taper(height, width)
    coefficients = np.fft.fft2(windowed)
    return (coefficients.real ** 2 + coefficients.imag ** 2) / float(height * width)


def frequency_grids(height: int, width: int) -> tuple:
    """Cycles per pixel along each axis, as a broadcastable pair ``(fy, fx)``.

    ``fftfreq`` and not ``rfftfreq``: the full transform is used, so every ring is populated by
    both halves of the plane and a ring mean is not silently taken over a half-plane whose
    membership depends on which axis was reduced.
    """
    return np.fft.fftfreq(height)[:, None], np.fft.fftfreq(width)[None, :]


def ring_means(power: np.ndarray, radius: np.ndarray, edges: np.ndarray) -> tuple:
    """Mean power in each ring, and the number of coefficients behind each mean.

    Coefficients beyond the last edge are dropped rather than folded into the outer ring: the
    corners of the Fourier plane reach ``sqrt(2)`` times the Nyquist frequency on one axis, they
    exist for only part of the ring's angular range, and including them would make the outermost
    bin an average over a wedge rather than a ring.

    **The last edge is inclusive, and that is a decision, not a rounding detail.** ``fftfreq`` of
    an even length contains exactly ``-0.5``, so a frame of even height and width has coefficients
    whose radius equals the Nyquist frequency precisely -- two of them on a 256 x 320 image, on the
    axes. ``digitize`` places a value equal to the last edge one bin past the end, which silently
    discarded them: the ring populations then did not sum to the number of coefficients inside the
    disc, which is how this was found. They belong in the outermost ring, so they are put there
    explicitly. Dropping them would make the outer bin of an even-sized image an average over a
    different coefficient set than the same bin of an odd-sized one -- a size-dependent rule, on a
    cohort where size is the scanner.

    A ring with no coefficient returns ``nan`` and count 0. That is a geometry fact about the
    image size, not a missing measurement, and the caller reports it instead of interpolating.
    """
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("edges must be a strictly increasing 1-D array of at least two values")
    bins = edges.size - 1
    flat = radius.ravel()
    index = np.digitize(flat, edges) - 1
    index = np.where(flat == edges[-1], bins - 1, index)
    inside = (index >= 0) & (index < bins)
    counts = np.bincount(index[inside], minlength=bins).astype(np.int64)
    totals = np.bincount(index[inside], weights=power.ravel()[inside], minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)
    return means, counts


def log_profile(means: np.ndarray) -> np.ndarray:
    """``log10`` of the ring means, with zero and negative values left as ``-inf``/``nan``.

    Not clamped. A ring whose mean power is exactly zero comes from a constant image, and a
    sentinel like ``log10(1e-12)`` would enter a probe as an ordinary feature value and be read as
    a measurement of that frame. The caller drops non-finite rows and counts them per scanner.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(np.asarray(means, dtype=np.float64))


def prepared(grey: np.ndarray) -> tuple:
    """``(power, grids)`` for one image: the transform and its two frequency axes, computed once.

    Every axis this module offers is a different RING ASSIGNMENT over the same coefficients, so
    computing the transform once and binning it three ways is not only cheaper than three calls but
    is the thing that makes the arms comparable by construction. Two calls to ``fft2`` on the same
    array agree to the last bit, so nothing would have been wrong; it would just have been a
    coincidence rather than a property.
    """
    power = transform(grey)
    return power, frequency_grids(*np.asarray(grey).shape)


def normalised_radius(grids: tuple) -> np.ndarray:
    """Distance from zero frequency in cycles per PIXEL."""
    vertical, horizontal = grids
    return np.sqrt(horizontal ** 2 + vertical ** 2)


def physical_radius(grids: tuple, spacing: tuple) -> np.ndarray:
    """Distance from zero frequency in cycles per MILLIMETRE, per axis spacing."""
    vertical, horizontal = grids
    return np.sqrt((horizontal / float(spacing[0])) ** 2
                   + (vertical / float(spacing[1])) ** 2)


def profile_from(power: np.ndarray, radius: np.ndarray, limit: float, bins: int) -> tuple:
    """``(log_mean_power, counts)`` over ``bins`` equal rings of ``[0, limit]``."""
    means, counts = ring_means(power, radius, np.linspace(0.0, float(limit), int(bins) + 1))
    return log_profile(means), counts


def normalised_profile(grey: np.ndarray, bins: int = BINS) -> tuple:
    """The arm as specified: ``bins`` rings of cycles per pixel, from 0 to the Nyquist.

    Returns ``(log_mean_power, counts)``. The axis is the same for every frame by construction, so
    bin ``k`` is comparable across frames as an index -- and, as the module docstring says, not as
    a physical band.
    """
    power, grids = prepared(grey)
    return profile_from(power, normalised_radius(grids), NYQUIST, bins)


def native_spacing(mm_per_pixel_grid: float, native_size: tuple,
                   grid: tuple = ANNOTATION_GRID) -> tuple:
    """Millimetres per NATIVE pixel on each axis, from one reading on the annotation grid.

    ``native_size`` and ``grid`` are both ``(width, height)``. The annotators measured on frames
    resized to 959 x 661, so a native pixel spans ``grid / native`` annotation pixels and carries
    that many times the millimetres. The two axes are returned separately because the resize was
    NOT isotropic: on Aloka's 640 x 392 the factors are 1.498 and 1.686, a 12.5% anisotropy, which
    is the same figure the mask warp records. Treating the spacing as one number would put that
    12.5% into the physical frequency axis of one scanner only.
    """
    width, height = (int(native_size[0]), int(native_size[1]))
    grid_width, grid_height = (int(grid[0]), int(grid[1]))
    if width <= 0 or height <= 0:
        raise ValueError("native size %s is not a pixel count" % (native_size,))
    if not np.isfinite(mm_per_pixel_grid) or mm_per_pixel_grid <= 0:
        raise ValueError("mm/px on the annotation grid must be positive, got %r"
                         % (mm_per_pixel_grid,))
    return (float(mm_per_pixel_grid) * grid_width / width,
            float(mm_per_pixel_grid) * grid_height / height)


def physical_limit(spacings) -> float:
    """The highest cycles/mm every frame in the set can represent on BOTH axes.

    The minimum over frames and over axes of ``1 / (2 * spacing)``. Binning past it would give the
    coarsest frames empty outer rings while the finest kept data there, so the probe would read
    "this bin is populated" as a feature -- the geometry leak reintroduced inside the control that
    exists to remove it.
    """
    values = [1.0 / (2.0 * float(value)) for pair in spacings for value in pair]
    if not values:
        raise ValueError("no spacings given, so no common band is defined")
    return float(min(values))


def frequency_step(shape: tuple, spacing: tuple) -> float:
    """The coarsest spacing between adjacent representable frequencies, in cycles/mm.

    An ``n``-sample axis at ``s`` mm per pixel resolves frequencies ``k / (n * s)``, so its step is
    ``1 / (n * s)`` and the image's step is the larger of its two axes'. This is the quantity a
    common physical axis has to respect: a ring narrower than the step contains no representable
    frequency at all for that image, and comes back empty.
    """
    height, width = (int(shape[0]), int(shape[1]))
    return max(1.0 / (width * float(spacing[0])), 1.0 / (height * float(spacing[1])))


def resolvable_bins(limit: float, steps, maximum: int = BINS, minimum: int = 4) -> int:
    """How many rings the COARSEST image in the set can populate, over ``[0, limit]``.

    This exists because of a measured failure, not a hypothetical one. Binned at the specified 64
    rings, the cycles/mm axis over the 2,563-row crop arm has a width of 0.0155 cycles/mm, while a
    179-px Voluson E6 crop at 0.30 mm/px resolves frequencies only every 0.0186 -- so rings 1 and 2
    held no coefficient, the profile carried ``nan``, and the full and low bands dropped **155 of
    200 frames in the smoke run, skewed by scanner**: 114 Voluson E6 against 25 Aloka and 16
    Voluson S10. A control that discards most of one machine's frames is worse than the confound it
    was built to remove, since the surviving subset is itself scanner-selected.

    So the physical axis is binned at what the coarsest image can resolve, and the count is
    reported rather than assumed. Whole frames are 640 px and wider and reach the cap; the crop arm
    lands near half of it, which costs resolution on an axis whose purpose is comparability and not
    detail. The alternative -- keeping 64 rings and imputing the empty ones -- would invent
    coefficients the transform does not contain.
    """
    steps = [float(value) for value in steps]
    if not steps:
        raise ValueError("no frequency steps given, so no bin count is defined")
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("the outer edge must be positive, got %r" % (limit,))
    return int(max(minimum, min(int(maximum), int(np.floor(limit / max(steps))))))


def physical_profile(grey: np.ndarray, spacing: tuple, limit: float,
                     bins: int = BINS) -> tuple:
    """Rings of cycles per millimetre on a COMMON axis, from the same transform.

    ``spacing`` is ``(mm_per_px_x, mm_per_px_y)`` for this frame and ``limit`` is the cohort-wide
    outer edge from :func:`physical_limit`, passed in rather than derived here so that every frame
    provably shares one edge array.
    """
    power, grids = prepared(grey)
    return profile_from(power, physical_radius(grids, spacing), limit, bins)


def band_slice(name: str, bins: int = BINS) -> slice:
    """The feature columns of one band: ``full``, ``low``, ``high``, or ``full_no_dc``.

    ``full_no_dc`` drops bin 0, which holds the residual of removing the mean before tapering. It
    is a diagnostic rather than a band: if the full-band result moves when bin 0 goes, the result
    was partly about a windowing artefact.
    """
    if name == "full":
        return slice(0, bins)
    if name == "full_no_dc":
        return slice(1, bins)
    if name == "low":
        return slice(0, bins // 4)
    if name == "high":
        return slice(3 * bins // 4, bins)
    raise KeyError("%r is not a band; one of full, full_no_dc, low, high" % (name,))


GEOMETRY_COLUMNS = ("native_width", "native_height", "side_x", "side_y")
"""The pure-pixel geometry of the analysed region: frame shape and the crop's native side.

``side_x`` and ``side_y`` are the crop's extent in native pixels and are equal to the frame's own
width and height on the ``none`` arm, where the analysed region is the whole frame. Keeping the
columns present and degenerate rather than dropping them means the floor has one feature layout on
every arm, so two arms' floors are the same probe on different numbers."""

SPACING_COLUMNS = ("mm_per_px_x", "mm_per_px_y", "extent_mm_x", "extent_mm_y")
"""Added for the second floor. Annotator mm/px and the analysed region's physical extent.

Separate from :data:`GEOMETRY_COLUMNS` because these are READINGS and those are array shapes. A
floor built only from shapes needs no annotation file and cannot be dismissed as depending on the
burnt-in scale; a floor that adds the spacings is the stronger bound and carries block M's
caveat."""


def geometry_features(native_sizes, sides, spacings=None) -> tuple:
    """The geometry floor's feature matrix, and the names of its columns.

    What a probe can read from the shape of the array alone. Every spectral number has to be read
    against this: if the floor is already at the ceiling, the scanner is decodable from the grid
    and a spectral probe that matches it has added no evidence about the spectrum.

    ``native_sizes`` is ``(width, height)`` per row, ``sides`` is ``(side_x, side_y)`` per row in
    native pixels, and ``spacings`` is the optional ``(mm_per_px_x, mm_per_px_y)`` per row.
    """
    native_sizes = np.asarray(native_sizes, dtype=np.float64)
    sides = np.asarray(sides, dtype=np.float64)
    if native_sizes.shape != sides.shape or native_sizes.ndim != 2 \
            or native_sizes.shape[1] != 2:
        raise ValueError("native_sizes and sides must both be (n, 2); got %s and %s"
                         % (native_sizes.shape, sides.shape))
    columns = [native_sizes[:, 0], native_sizes[:, 1], sides[:, 0], sides[:, 1]]
    names = list(GEOMETRY_COLUMNS)
    if spacings is not None:
        spacings = np.asarray(spacings, dtype=np.float64)
        if spacings.shape != native_sizes.shape:
            raise ValueError("spacings must be (n, 2) to match; got %s" % (spacings.shape,))
        columns += [spacings[:, 0], spacings[:, 1],
                    sides[:, 0] * spacings[:, 0], sides[:, 1] * spacings[:, 1]]
        names += list(SPACING_COLUMNS)
    return np.column_stack(columns), names


def size_classes(native_sizes, sides) -> dict:
    """How many distinct analysed-array shapes each scanner has, which is the leak in one table.

    Returned for the report rather than asserted, because the number IS the finding: a shape that
    appears under one scanner only makes that scanner decodable from the array's dimensions with
    no reference to its contents.
    """
    native_sizes = np.asarray(native_sizes, dtype=np.int64)
    sides = np.asarray(sides, dtype=np.int64)
    keys = [tuple(int(v) for v in row) for row in
            np.column_stack([native_sizes, sides]).tolist()]
    seen: dict = {}
    for position, key in enumerate(keys):
        seen.setdefault(key, []).append(position)
    return {"%dx%d_side_%dx%d" % key: rows for key, rows in sorted(seen.items())}

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class SpectrumAnalysis(Analysis):
    """Radially averaged power spectra of the frames the encoders were given."""
    name = "spectrum"
    design = "Radially averaged power spectra of the frames the encoders were given, in normalised and physical frequency axes."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=1,
        description="spectrum needs plane/patient/machine for sub-plane and scanner analysis"
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
        use_mask_bearing: bool = True,
    ) -> None:
        super().__init__(config)
        self.cohort = cohort
        self.use_mask_bearing = use_mask_bearing

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": self.cohort,
            "note": "Radially averaged power spectra - normalised and physical axes",
            "geometry_floor": "native width/height, crop side, spacing",
        }
