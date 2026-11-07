# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Radial coordinates on the fetal head: where a point sits relative to the skull, not the frame.

The head-only control asks whether the scanner is readable from head tissue or from what surrounds
it, and answers with two crops. This asks the graded version: how does whatever the encoders carry
vary with distance from the centre of the head, through the skull, and out into the surroundings.
For that, every point of a dense feature map needs a coordinate that means the same thing on every
frame, and the frame's own pixels do not provide one -- a head fills a different share of the
frame on each scanner, and that share is exactly the nuisance under study.

So the coordinate is the Brain mask's own ellipse. Each frame's mask is fitted with an ellipse by
second central moments, and a point's **normalised radius** is the factor by which that ellipse
must be scaled to pass through it: ``r = 0`` at the centre, ``r = 1`` on the fitted boundary,
``r > 1`` outside. The ellipse is taken with its ORIENTATION, not as a circle of equivalent area,
because a fetal head in a standard plane is markedly elongated and its long axis lies at whatever
angle the probe was held: a circular approximation would read points off the short axis as further
out than points off the long axis, and the probe angle differs systematically by operator and so
potentially by scanner.

That makes ``r`` comparable across frames and scanners in the one way that matters here: it is
defined by the anatomy in each frame rather than by the pixels, so a scanner that images the same
head larger does not move its points outward.

**What this does not fix.** Normalising by the fitted ellipse removes head SIZE from the
coordinate; it does not remove sampling density. Millimetres per pixel still differ by scanner, so
two points at the same ``r`` on two scanners are the same fraction of a head but not the same
amount of tissue, and the resolution at which that tissue was imaged differs. Any radial profile
difference between scanners therefore remains open to a sampling-density reading, which is the
same limitation block M records for field of view.
"""

from __future__ import annotations

import math

import numpy as np


def fit_ellipse(mask: np.ndarray) -> dict:
    """Centre, semi-axes and orientation of the ellipse matching the mask's second moments.

    Returns the eigenvectors as well as the eigenvalues, which :func:`normalised_radius` needs and
    which ``head_masks.ellipse`` does not return: that function answers a circumference question,
    where only the axis lengths matter, and this one answers a direction question.

    For a filled ellipse the covariance eigenvalues are ``a^2/4`` and ``b^2/4``, so each semi-axis
    is twice a square root -- the same convention as ``head_masks.ellipse``, kept identical so the
    two cannot disagree about what ellipse a mask has.
    """
    rows, cols = np.nonzero(mask)
    if rows.size < 20:
        return {}
    points = np.vstack([cols, rows]).astype(np.float64)
    centre = points.mean(axis=1)
    values, vectors = np.linalg.eigh(np.cov(points))
    if values.min() <= 0:
        return {}
    order = np.argsort(values)[::-1]  # major axis first
    values, vectors = values[order], vectors[:, order]
    return {"centre_xy": [float(centre[0]), float(centre[1])],
            "semi_major_px": float(2.0 * math.sqrt(values[0])),
            "semi_minor_px": float(2.0 * math.sqrt(values[1])),
            "major_axis_xy": [float(vectors[0, 0]), float(vectors[1, 0])],
            "minor_axis_xy": [float(vectors[0, 1]), float(vectors[1, 1])],
            "angle_degrees": float(math.degrees(math.atan2(vectors[1, 0], vectors[0, 0]))),
            "area_px": int(mask.sum())}


def normalised_radius(ellipse: dict, xs, ys) -> np.ndarray:
    """How many fitted-ellipse radii each point lies from the centre: 0 at centre, 1 on the border.

    The point is expressed in the ellipse's own frame -- projected onto the major and minor axes,
    each divided by its semi-axis -- and the radius is the length of the result. That is exactly
    the scale factor the ellipse needs to pass through the point, so it is comparable between
    frames whose heads differ in size, elongation and orientation.

    Vectorised over points because a dense map supplies a whole grid at once and a per-point
    Python loop over 2,563 frames times 49 cells is the kind of cost that gets a pilot cut down
    to a sample it did not need to be.
    """
    centre = np.asarray(ellipse["centre_xy"], dtype=np.float64)
    major = np.asarray(ellipse["major_axis_xy"], dtype=np.float64)
    minor = np.asarray(ellipse["minor_axis_xy"], dtype=np.float64)
    offsets = np.stack([np.asarray(xs, dtype=np.float64) - centre[0],
                        np.asarray(ys, dtype=np.float64) - centre[1]], axis=-1)
    along = offsets @ major / ellipse["semi_major_px"]
    across = offsets @ minor / ellipse["semi_minor_px"]
    return np.sqrt(along ** 2 + across ** 2)


def ellipse_points(ellipse: dict, scale: float, count: int = 720) -> np.ndarray:
    """``count`` points on the fitted ellipse scaled by ``scale``, as ``(x, y)`` rows.

    Used to draw a ring. Generated from the ellipse's own parametrisation rather than by
    thresholding :func:`normalised_radius` on a pixel grid, so a ring stays one pixel wide and
    visible at every scale instead of thickening where the radius field is flat.
    """
    centre = np.asarray(ellipse["centre_xy"], dtype=np.float64)
    major = np.asarray(ellipse["major_axis_xy"], dtype=np.float64)
    minor = np.asarray(ellipse["minor_axis_xy"], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    offsets = (np.outer(np.cos(angles), major * ellipse["semi_major_px"] * scale)
               + np.outer(np.sin(angles), minor * ellipse["semi_minor_px"] * scale))
    return offsets + centre


RING_SCALES = (0.5, 1.0, 1.5, 2.0, 2.5)
"""Rings drawn on the overlays: the spec's 0.5, 1, 1.5, 2 plus 2.5, the edge of the binned range.

1.0 is the fitted skull boundary and is drawn in red, because it is the one ring a reader has to
check against the anatomy. The others are reference marks.

2.5 is here because it is where `RADIUS_EDGES` stops: a point beyond it is `beyond_2.50`, a
separate category rather than the top bin, and a figure that shows bins up to 2.5 should show
where 2.5 actually is. On most frames the outer rings leave the image, which is why
`ring_overlay` clips and `ring_coverage` reports how much of each ring was lost.
"""

RING_COLOURS = {0.5: (60, 160, 255), 1.0: (255, 40, 40), 1.5: (255, 200, 40),
                2.0: (120, 220, 120), 2.5: (200, 120, 220)}
"""The fitted boundary is red and the inner rings are blue, so the one ring that has to be checked
against the skull is the one that stands out."""


def ring_overlay(frame: np.ndarray, ellipse: dict, scales=RING_SCALES, thickness: int = 1):
    """Draw the rings on a copy of the frame, in native pixels, returning the array.

    Drawn by marking the pixels each ring passes through rather than by filling, for the same
    reason the mask overlays drew an outline: a filled region hides the boundary that is being
    checked.
    """
    pixels = np.array(frame, dtype=np.uint8, copy=True)
    height, width = pixels.shape[0], pixels.shape[1]
    for scale in scales:
        points = ellipse_points(ellipse, float(scale))
        colour = RING_COLOURS.get(scale, (255, 255, 255))
        for dx in range(-thickness, thickness + 1):
            for dy in range(-thickness, thickness + 1):
                cols = np.clip(np.round(points[:, 0]).astype(int) + dx, 0, width - 1)
                rows = np.clip(np.round(points[:, 1]).astype(int) + dy, 0, height - 1)
                inside = ((points[:, 0] + dx >= 0) & (points[:, 0] + dx < width)
                          & (points[:, 1] + dy >= 0) & (points[:, 1] + dy < height))
                pixels[rows[inside], cols[inside]] = colour
    return pixels


def ring_coverage(ellipse: dict, width: int, height: int, scales=RING_SCALES) -> dict:
    """Per ring, the share of its circumference that falls OUTSIDE the frame.

    An outer ring is mostly off-image on most frames, and a reader looking at a clipped arc has no
    way to tell a ring that is genuinely small from one that has been cut away. Reported per ring
    so the overlay's title can say it rather than leave it to be guessed.
    """
    out = {}
    for scale in scales:
        points = ellipse_points(ellipse, float(scale))
        inside = ((points[:, 0] >= 0) & (points[:, 0] < width)
                  & (points[:, 1] >= 0) & (points[:, 1] < height))
        out["%.2f" % scale] = float(1.0 - inside.mean())
    return out


def radius_report(ellipse: dict, mask: np.ndarray, samples: int = 4096, seed: int = 0) -> dict:
    """How well the fitted ellipse describes this mask, in numbers a check can assert on.

    The fit is by moments, so it is not guaranteed to contain the mask or to be contained by it.
    What should hold is that the mask's own pixels sit at a normalised radius near 1 on average
    and below it in the middle: if the median radius over mask pixels drifts far from the value a
    filled ellipse gives, the mask is not ellipse-like and a radial coordinate built on it is
    describing something other than the head.

    For a uniformly filled ellipse the normalised radius is distributed as ``sqrt(U)``, so its
    median is ``sqrt(0.5)`` = 0.707 and the share of pixels inside ``r <= 1`` is 1.
    """
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return {}
    if rows.size > samples:
        pick = np.random.default_rng(seed).choice(rows.size, samples, replace=False)
        rows, cols = rows[pick], cols[pick]
    radii = normalised_radius(ellipse, cols, rows)
    return {"median_radius_over_mask": round(float(np.median(radii)), 4),
            "mean_radius_over_mask": round(float(radii.mean()), 4),
            "share_within_unit_radius": round(float((radii <= 1.0).mean()), 4),
            "max_radius_over_mask": round(float(radii.max()), 4),
            "filled_ellipse_median": round(float(math.sqrt(0.5)), 4),
            "axis_ratio": round(float(ellipse["semi_minor_px"] / ellipse["semi_major_px"]), 4)}


SAMPLE_SIDE = 32
"""Sample points per axis, in ORIGINAL-frame coordinates: 1,024 per frame.

In original-frame coordinates and not in any model's token grid, because the models do not see the
same pixels in the same places -- DINOv2-B and ResNet50 stretch the whole frame to 224, SAM
resizes the longest edge to 1024 and pads the rest -- so a grid defined in one model's space is a
different set of locations in another's. One grid in the frame's own coordinates is the only
version of "the same point" all three can be asked about."""

RADIUS_EDGES = np.arange(0.0, 2.5 + 1e-9, 0.25)
"""Bin edges on the normalised radius: 0 to 2.5 in steps of 0.25, ten bins.

1.0 is the fitted skull boundary, so the bins straddle it rather than ending at it: the question
is how whatever the encoders carry changes ACROSS the boundary, and a coordinate that stopped at
the head could not show that."""

OUTSIDE_CONE = "outside_cone"
"""The eleventh category, which is not a radius bin.

A point outside the imaging sector has a perfectly well-defined radius and no tissue at all: it is
black surround, and its value is a property of the display rather than of the fetus. Pooling it
into the radius bin it happens to fall in would mix "far from the head" with "not imaged", and the
two differ by scanner because the sector geometry does. It is therefore held out as its own
category and never folded into a radius bin."""


def sample_grid(width: int, height: int, side: int = SAMPLE_SIDE) -> tuple:
    """Cell-centre coordinates of a ``side`` x ``side`` grid over the frame, as ``(xs, ys)``.

    Cell centres rather than corners, so no sample sits on a frame edge where the token it falls
    in would depend on a rounding convention.
    """
    fractions = (np.arange(side) + 0.5) / side
    xs, ys = np.meshgrid(fractions * width, fractions * height, indexing="xy")
    return xs.ravel(), ys.ravel()


def sample_points(ellipse: dict, cone: np.ndarray, text: np.ndarray,
                  width: int, height: int, side: int = SAMPLE_SIDE) -> dict:
    """Every sample point of one frame: its position, its normalised radius and its flags.

    ``cone`` and ``text`` are the frame's masks already on the native grid. They are passed in
    rather than resampled here so that one resampling is shared with whatever else needs them, and
    so this function has no opinion about which grid they were cached on.
    """
    xs, ys = sample_grid(width, height, side)
    columns = np.clip(np.round(xs).astype(int), 0, width - 1)
    rows = np.clip(np.round(ys).astype(int), 0, height - 1)
    inside_cone = cone[rows, columns].astype(bool)
    inside_text = text[rows, columns].astype(bool)
    return {"x": xs, "y": ys, "side": side,
            "radius": normalised_radius(ellipse, xs, ys),
            "inside_cone": inside_cone,
            "inside_text": inside_text}


def outside_frame_content(transform: dict, xs, ys, width: int, height: int) -> np.ndarray:
    """Per MODEL: points its input holds no real image pixel for.

    This is a property of a model's transform, not of the frame, which is why it is computed here
    from the transform rather than stored with the sample points. SAM resizes the longest edge to
    1024 and pads the remainder of the square with zeros, so a non-square frame reaches it with a
    band of padding whose width depends on the aspect ratio -- and aspect ratio differs by scanner,
    which makes "how much of this model's input was padding" a scanner cue in its own right. A
    point that lands in that band has no feature the model computed from image content, and
    averaging the padding token into a radius bin would put a scanner-dependent constant into the
    profile.

    ``transform`` is the record R1 writes per model: ``visible`` is the ``(width, height)`` the
    real image occupies inside ``canvas``, the square the model actually reads. A model that
    stretches the whole frame has ``visible == canvas`` and excludes nothing; a model that crops
    excludes whatever falls outside the crop.

    Excluded for that model ONLY. The per-frame categories -- ``outside_cone`` and
    ``beyond_2.50`` -- are unaffected: they describe the frame and apply to every model alike.
    """
    canvas_w, canvas_h = transform["canvas"]
    visible_w, visible_h = transform["visible"]
    # Where each original-frame point lands on this model's canvas.
    on_canvas_x = np.asarray(xs, dtype=np.float64) * visible_w / float(width)
    on_canvas_y = np.asarray(ys, dtype=np.float64) * visible_h / float(height)
    return ((on_canvas_x < 0) | (on_canvas_x >= visible_w)
            | (on_canvas_y < 0) | (on_canvas_y >= visible_h)
            | (on_canvas_x >= canvas_w) | (on_canvas_y >= canvas_h))


MIN_FRAMES_PER_BIN = 100
"""A bin with fewer frames than this for ANY scanner is greyed out and not interpreted.

Frames, not points: 1,024 points from one frame are one frame's worth of evidence, and a bin can
hold many points from few frames when a handful of unusual frames reach far out. The threshold is
applied per scanner because the comparison is between scanners, so the weakest scanner decides
whether the bin can carry one."""


def greyed_bins(frames_per_bin: dict, minimum: int = MIN_FRAMES_PER_BIN) -> list:
    """Bin labels that fall below ``minimum`` frames for at least one scanner."""
    out = []
    for label, per_scanner in frames_per_bin.items():
        if per_scanner and min(per_scanner.values()) < minimum:
            out.append(label)
    return out


def bin_index(radius: np.ndarray, inside_cone: np.ndarray) -> np.ndarray:
    """Bin each point: ``0..len(RADIUS_EDGES)-2`` by radius, ``-1`` for outside the cone.

    Outside the cone wins over the radius, because such a point carries no tissue whatever its
    distance from the head. ``-2`` marks a point inside the cone whose radius exceeds the last
    edge, which is kept distinct from outside-the-cone rather than merged into the top bin: it is
    imaged tissue, just further out than the range covers.
    """
    out = np.full(radius.shape, -1, dtype=np.int64)
    imaged = np.asarray(inside_cone, dtype=bool)
    placed = np.digitize(radius[imaged], RADIUS_EDGES) - 1
    placed = np.where(placed >= len(RADIUS_EDGES) - 1, -2, placed)
    out[imaged] = placed
    return out


def radius_field(ellipse: dict, width: int, height: int) -> np.ndarray:
    """The normalised radius at every pixel of a frame, as a ``(height, width)`` array.

    For painting, not for measuring. The measurement is on the 32 x 32 sample grid and stays
    there; this exists so a figure can show a per-bin value as a function of ``r`` at the image's
    own resolution instead of as a field of sample cells.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    return normalised_radius(ellipse, xs.ravel(), ys.ravel()).reshape(height, width)


def paint_field(field: np.ndarray, values, edges: np.ndarray = RADIUS_EDGES) -> np.ndarray:
    """Per-bin values rendered against a radius field, linearly between bin centres.

    **Why not paint the sample cells.** The 32 x 32 grid spans the whole frame, so a cell is
    ``width/32`` by ``height/32`` pixels, while a bin is ``0.25`` of a head radius. On a typical
    frame that makes a bin one to two cells across -- 1.37 on row 6757 -- so the cell mosaic
    cannot resolve the bands it is being asked to show, and the staircase it produces crosses the
    rings. The mosaic's structure is the grid's, not the measurement's.

    **What this assumes, and what it does not.** The painted value is a function of ``r`` and of
    nothing else, which is exactly what the measurement is: there is no spatial detail here that
    was not in the ten numbers. The one assumption is that the profile varies smoothly between
    bin centres. Where it cannot be checked -- a bin with no measurement -- the radii belonging to
    that bin are left ``nan`` rather than bridged, because ``np.interp`` would otherwise paint a
    confident value across a gap where nothing was measured.

    Radii at or beyond the last edge are ``nan``: they are ``beyond_2.50``, a separate category.
    """
    centres = 0.5 * (edges[:-1] + edges[1:])
    per_bin = np.asarray(values, dtype=np.float64)[: len(centres)]
    usable = np.isfinite(per_bin)
    if not usable.any():
        return np.full(field.shape, np.nan)
    painted = np.interp(field, centres[usable], per_bin[usable])
    blank = field >= edges[-1]
    for index, present in enumerate(usable):
        if not present:
            blank |= (field >= edges[index]) & (field < edges[index + 1])
    return np.where(blank, np.nan, painted)


def bin_labels() -> list:
    """Human-readable label per bin, in the order :func:`coverage_table` reports them."""
    labels = ["[%.2f, %.2f)" % (RADIUS_EDGES[i], RADIUS_EDGES[i + 1])
              for i in range(len(RADIUS_EDGES) - 1)]
    return labels + ["beyond_%.2f" % RADIUS_EDGES[-1], OUTSIDE_CONE]


def coverage_table(bins_per_frame: dict, scanner_of_row) -> dict:
    """Points per radius bin per scanner, as counts and as a share of that scanner's points.

    Coverage is reported before any feature is averaged in a bin, because a bin that is nearly
    empty on one scanner cannot support a between-scanner comparison however stable its mean
    looks, and the emptiness is itself informative: the outer bins are reachable only on frames
    whose head is small relative to the sector.
    """
    labels = bin_labels()
    counts: dict = {}
    frames: dict = {}
    for row, assigned in bins_per_frame.items():
        machine = str(scanner_of_row[int(row)])
        table = counts.setdefault(machine, np.zeros(len(labels), dtype=np.int64))
        seen = frames.setdefault(machine, np.zeros(len(labels), dtype=np.int64))
        for position, label in enumerate(labels):
            if label == OUTSIDE_CONE:
                hits = int((assigned == -1).sum())
            elif label.startswith("beyond_"):
                hits = int((assigned == -2).sum())
            else:
                hits = int((assigned == position).sum())
            table[position] += hits
            # Frames, counted once each: a bin holding 1,024 points from one frame holds one
            # frame's worth of evidence, and that is what the greyed-out rule is about.
            seen[position] += int(hits > 0)
    out = {}
    for machine, table in sorted(counts.items()):
        total = int(table.sum())
        seen = frames[machine]
        out[machine] = {
            "n_points": total,
            "n_frames": sum(1 for row in bins_per_frame
                            if str(scanner_of_row[int(row)]) == machine),
            "counts": {label: int(value) for label, value in zip(labels, table)},
            "frames": {label: int(value) for label, value in zip(labels, seen)},
            "share": {label: round(float(value) / total, 5) if total else 0.0
                      for label, value in zip(labels, table)}}
    frames_per_bin = {label: {machine: out[machine]["frames"][label] for machine in out}
                      for label in labels}
    return {"labels": labels, "per_scanner": out, "frames_per_bin": frames_per_bin,
            "greyed_out": greyed_bins(frames_per_bin),
            "greyed_rule": ("a bin with fewer than %d FRAMES for any scanner is greyed out and "
                            "not interpreted" % MIN_FRAMES_PER_BIN)}

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class RadialAnalysis(Analysis):
    """Radial coordinates on the fetal head: where a point sits relative to the skull, not the frame."""
    name = "radial"
    design = "Radial coordinates on the fetal head: where a point sits relative to the skull, not the frame."
    requires = Requirements(
        columns=("plane", "patient"),
        min_encoders=1,
        description="radial needs plane/patient for sub-plane analysis"
    )

    def __init__(
        self,
        config: Config | None = None,
        cohort: str = "FETAL_PLANES",
    ) -> None:
        super().__init__(config)
        self.cohort = cohort

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cohort", default="FETAL_PLANES",
                            help="Cohort to analyse (default: FETAL_PLANES)")
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        return {
            "cohort": self.cohort,
            "note": "Radial coordinates on fetal head - normalised radius from fitted ellipse",
        }
