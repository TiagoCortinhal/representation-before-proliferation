# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The two crops of the head-only control, and the geometry that decides where they go.

The question is whether the scanner is readable from the fetal head tissue itself or from what
surrounds it -- background, cone edge, screen graphics, ruler, the shape of the head against its
surroundings. Two crops answer it, both the same fixed size so that neither can differ from the
other by how much image it contains:

``head_window``     a square entirely INSIDE the Brain mask, centred on the mask centroid;
``outside_window``  a square of the same size entirely OUTSIDE the Brain mask, inside the cone and
                    outside the text mask.

**Why a crop and not a fill around the head.** Setting everything outside the mask to a constant
leaves the head's outline visible, and the outline's size and position follow the depth preset,
which is a scanner cue of exactly the kind the text mask turned out to be. A fixed-size crop taken
from inside the mask contains no mask boundary at all, so nothing about the silhouette survives
into the encoder's input.

**Why one size for the whole cohort.** If each frame kept its own largest square, the crop size
would track head size, head size tracks the depth preset, and the preset tracks the scanner: the
control would carry the cue it exists to remove. The size is therefore one constant,
:data:`CHOSEN_SIDE`, measured on the 959-grid the masks were drawn on and converted to each
frame's native grid.

**Both arms are placed on one row set.** A frame enters the control only if BOTH windows fit, so
``none``, ``head_window`` and ``outside_window`` describe the same frames and a difference between
the arms cannot be a difference in which frames they contain. Frames where either window does not
fit are dropped and counted per scanner: a reported drop with a stated criterion, unlike the 40
frames that carry no Brain mask at all.

Every test here is exact rather than sampled. A square is inside a mask when the mask's integral
image gives it a sum equal to its area, and outside when that sum is zero; the same two queries
settle cone containment and text exclusion. Testing the four corners, or a decimated grid, would
pass a window that clips a concavity of the skull or a caption narrower than the step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HEAD_WINDOW_QUANTILE = 0.05
"""The crop must fit inside the mask in at least 95% of mask-bearing frames.

Not the minimum over frames, which one unusually small or badly drawn head would set for the whole
cohort, and not the median, which would drop half of them. The 5% that do not fit are reported per
scanner rather than absorbed."""

CHOSEN_SIDE = 179
"""The side both arms use, in 959-grid pixels: 5.05% of frame area.

Derived by ``scripts/run_head_window_size.py`` over all 2,677 mask-bearing frames as the largest
side at which BOTH windows place in at least 95% of **each scanner's** frames. Per scanner and not
pooled, because the control is a scanner contrast: a pooled 95% can be met while one scanner loses
a quarter of its frames, and that scanner's arm is then a different population from the others.
Voluson E6 is two thirds of the cohort, so a pooled rule is close to E6's rule alone.

Per scanner the largest qualifying side was Aloka 182, Voluson E6 180, Voluson S10 195; the
smallest binds, and 180 is taken down to 179 so the head window can be centred exactly on an
integer centroid. E6 is the binding scanner.

**It replaces a rule that did not work.** Sizing on the head window alone gave 281 px, at which
``outside_window`` could be placed on 475 of 2,677 frames -- 17%, and skewed by scanner (Voluson
E6 1,603 dropped, Aloka 422, Voluson S10 177). A square large enough to sit inside a fetal skull
usually cannot also be placed in the cone beside it, so the outside window is the binding
constraint and a rule that cannot see it is sizing on the wrong thing. The median largest outside
square is 229 to 258 px against a median largest head square of 323 to 386, so this holds at the
middle of the distribution and not only in the tail.

At 179 px, 2,563 of 2,677 frames carry both windows: Aloka 469 of 490, E6 1,858 of 1,945, S10 236
of 242."""

HEAD_WINDOW_SEED = 0
"""Seed for the outside-window placement. Per frame the draw is seeded by this plus the row, so a
frame's window does not depend on which other frames were processed or in what order."""

OUTSIDE_MARGIN = 0
"""Pixels of clearance demanded between the outside window and the Brain mask, on the 959 grid.

Zero: the window must not overlap the mask, and touching it is not overlapping. A positive margin
would push the window outward into the cone edge, which is one of the things the control is trying
to let the encoder see or not see on its own terms."""


def integral(mask: np.ndarray) -> np.ndarray:
    """Summed-area table with a zero first row and column, so a window sum is four lookups."""
    return np.pad(np.asarray(mask, dtype=np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def window_sums(table: np.ndarray, tops: np.ndarray, lefts: np.ndarray, side: int) -> np.ndarray:
    """Sum inside every ``side``-square whose top-left corner is at ``(tops, lefts)``."""
    bottoms, rights = tops + side, lefts + side
    return (table[bottoms, rights] - table[tops, rights]
            - table[bottoms, lefts] + table[tops, lefts])


def largest_centred_square(table: np.ndarray, centre_row: int, centre_col: int,
                           height: int, width: int) -> int:
    """Side of the largest square centred on this point whose every pixel is in the mask.

    Binary search on the half-side, with the integral image settling each candidate in constant
    time. The square is kept odd-sided and exactly centred, because a square allowed to drift off
    the centroid could sit in a lobe of the mask rather than on the head's middle, and the two
    crops would then differ in what part of the anatomy they hold.
    """
    limit = min(centre_row, centre_col, height - 1 - centre_row, width - 1 - centre_col)
    low, high, best = 0, int(limit), 0
    while low <= high:
        half = (low + high) // 2
        side = 2 * half + 1
        top, left = centre_row - half, centre_col - half
        if window_sums(table, np.array([top]), np.array([left]), side)[0] == side * side:
            best, low = half, half + 1
        else:
            high = half - 1
    return 2 * best + 1


@dataclass(frozen=True)
class Crop:
    """One frame's crop, in the pixels of the grid it was computed on."""

    row: int
    top: int
    left: int
    side: int
    grid: tuple
    placed: bool
    reason: str = ""

    def box(self) -> tuple:
        """``(left, top, right, bottom)``, the order PIL's ``crop`` takes."""
        return (self.left, self.top, self.left + self.side, self.top + self.side)

    def on(self, height: int, width: int) -> tuple:
        """The same crop on a frame of this size, by proportion of the grid it was measured on.

        Proportional rather than absolute because the masks are drawn on one grid for all three
        scanners while the frames are native, and a native frame is not a scaled copy of the grid
        in both axes: Aloka's resize was anisotropic. Rounding is to the nearest pixel and the
        side is recomputed from the rounded corners, so a crop never runs off the frame.
        """
        grid_height, grid_width = self.grid
        top = int(round(self.top * height / grid_height))
        left = int(round(self.left * width / grid_width))
        side_y = int(round(self.side * height / grid_height))
        side_x = int(round(self.side * width / grid_width))
        side = max(1, min(side_y, side_x, height - top, width - left))
        return (left, top, left + side, top + side)

    def describe(self) -> dict:
        return {"row": self.row, "top": self.top, "left": self.left, "side": self.side,
                "grid": list(self.grid), "placed": self.placed, "reason": self.reason}


class HeadWindows:
    """Where both crops go, for every row of the mask-bearing set.

    Built once from the masks and the cached cone and text grids, then consulted per frame during
    extraction. Holding the geometry apart from the extraction is what lets the placement be
    checked on its own -- ``checks/check_head_windows.py`` asserts containment on every placed
    window without loading an encoder.
    """

    def __init__(self, masks: dict, cones, texts, grid: tuple = (661, 959),
                 quantile: float = HEAD_WINDOW_QUANTILE, seed: int = HEAD_WINDOW_SEED,
                 side: int | None = None):
        """``masks`` maps cohort row to a binary Brain mask on ``grid`` (height, width).

        ``side`` fixes the window size instead of deriving it. The derivation here sizes on the
        head window alone, which is the rule the control started with and which does not work:
        see :data:`CHOSEN_SIDE`. Extraction passes the chosen value so that the size is a recorded
        constant rather than something each run recomputes from whatever rows it was given.
        """
        self.masks = masks
        self.cones = cones
        self.texts = texts
        self.grid = tuple(grid)
        self.quantile = float(quantile)
        self.seed = int(seed)
        self._tables = {row: integral(mask) for row, mask in masks.items()}
        self._largest = {}
        height, width = self.grid
        for row, mask in masks.items():
            rows_hit, cols_hit = np.nonzero(mask)
            centre = (int(round(rows_hit.mean())), int(round(cols_hit.mean())))
            self._largest[row] = (largest_centred_square(self._tables[row], centre[0], centre[1],
                                                         height, width), centre)
        sizes = np.array([value[0] for value in self._largest.values()])
        if side is not None:
            self.side = int(side)
        else:
            # The size that fits in at least (1 - quantile) of frames is the quantile of the
            # per-frame largest sizes, taken DOWNWARD so the fraction that fits is at least the
            # one asked for. Head window only: see CHOSEN_SIDE for why that is insufficient.
            self.side = int(np.floor(np.quantile(sizes, self.quantile)))
        if self.side % 2 == 0:
            self.side -= 1  # odd, so it can be exactly centred on an integer centroid
        self.derived_from = "explicit" if side is not None else "head-window quantile"
        self.sizes = sizes

    def size_report(self) -> dict:
        return {"grid": list(self.grid), "quantile": self.quantile, "side": int(self.side),
                "share_of_grid_area": round(float(self.side ** 2)
                                            / float(self.grid[0] * self.grid[1]), 5),
                "largest_centred_square": {
                    "min": int(self.sizes.min()), "max": int(self.sizes.max()),
                    "median": float(np.median(self.sizes)),
                    "p05": float(np.quantile(self.sizes, 0.05))},
                "frames_fitting": int((self.sizes >= self.side).sum()),
                "frames_total": int(self.sizes.size)}

    def head_window(self, row: int) -> Crop:
        """The centred square, or an unplaced crop saying the size does not fit this mask."""
        largest, centre = self._largest[row]
        half = self.side // 2
        if largest < self.side:
            return Crop(row, 0, 0, self.side, self.grid, False,
                        "largest centred square is %d < %d" % (largest, self.side))
        return Crop(row, centre[0] - half, centre[1] - half, self.side, self.grid, True)

    def _mask_on_grid(self, cached, row: int) -> np.ndarray:
        """One cached 256-grid mask resampled onto the annotation grid, nearest neighbour."""
        source = np.asarray(cached[row])
        height, width = self.grid
        rows = np.minimum((np.arange(height) * source.shape[0]) // height, source.shape[0] - 1)
        cols = np.minimum((np.arange(width) * source.shape[1]) // width, source.shape[1] - 1)
        return source[np.ix_(rows, cols)]

    def outside_window(self, row: int) -> Crop:
        """A same-sized square outside the mask, inside the cone and clear of the text.

        Every admissible top-left corner is enumerated and one is drawn uniformly, rather than
        sampling positions until one passes: a rejection loop has no bound on a frame whose cone
        leaves little room, and it would quietly place more windows in the easy corners of the
        frames where many positions are admissible.
        """
        height, width = self.grid
        side = self.side
        if height <= side or width <= side:
            return Crop(row, 0, 0, side, self.grid, False, "grid smaller than the window")

        mask_table = self._tables[row]
        cone_table = integral(self._mask_on_grid(self.cones, row))
        text_table = integral(self._mask_on_grid(self.texts, row))

        tops, lefts = np.meshgrid(np.arange(height - side + 1), np.arange(width - side + 1),
                                  indexing="ij")
        tops, lefts = tops.ravel(), lefts.ravel()
        area = side * side
        admissible = ((window_sums(mask_table, tops, lefts, side) == 0)
                      & (window_sums(cone_table, tops, lefts, side) == area)
                      & (window_sums(text_table, tops, lefts, side) == 0))
        if not admissible.any():
            return Crop(row, 0, 0, side, self.grid, False,
                        "no position is outside the mask, inside the cone and clear of the text")
        # Seeded per row so a frame's window is independent of the order frames were processed in.
        choice = np.random.default_rng(self.seed + int(row)).integers(int(admissible.sum()))
        index = np.flatnonzero(admissible)[choice]
        return Crop(row, int(tops[index]), int(lefts[index]), side, self.grid, True)

    def largest_outside_square(self, row: int, ceiling: int | None = None) -> int:
        """Largest side for which some square is outside the mask, inside the cone, clear of text.

        Binary search is exact here because feasibility is monotone in the side: every sub-square
        of an admissible square is itself admissible -- its mask and text sums can only fall, and
        the cone covers it because the cone covered the larger square. So the first side that
        fails bounds every larger one.

        This is the quantity the sizing rule was missing. The rule as written sized on the head
        window alone, and the head window is not the binding constraint: a square large enough to
        sit inside a fetal skull usually cannot also be placed in the cone beside it.
        """
        height, width = self.grid
        mask_table = self._tables[row]
        cone_table = integral(self._mask_on_grid(self.cones, row))
        text_table = integral(self._mask_on_grid(self.texts, row))
        low, high, best = 1, int(ceiling or min(height, width)), 0
        while low <= high:
            side = (low + high) // 2
            if side < 1 or side > height or side > width:
                high = side - 1
                continue
            tops, lefts = np.meshgrid(np.arange(height - side + 1), np.arange(width - side + 1),
                                      indexing="ij")
            tops, lefts = tops.ravel(), lefts.ravel()
            area = side * side
            if ((window_sums(mask_table, tops, lefts, side) == 0)
                    & (window_sums(cone_table, tops, lefts, side) == area)
                    & (window_sums(text_table, tops, lefts, side) == 0)).any():
                best, low = side, side + 1
            else:
                high = side - 1
        return best

    def largest_head_square(self, row: int) -> int:
        """Largest centred square inside this frame's Brain mask, computed in __init__."""
        return int(self._largest[row][0])

    def place_all(self, rows) -> dict:
        """Both crops for every row, with the per-scanner drop counts a result has to report."""
        head = {int(row): self.head_window(int(row)) for row in rows}
        outside = {int(row): self.outside_window(int(row)) for row in rows}
        return {"head_window": head, "outside_window": outside}


def save_crops(path, crops: dict, rows, side: int, grid: tuple) -> None:
    """Write the placed crops once, so every extraction reads them instead of replacing them.

    Placement is deterministic -- the head window is centred on the mask centroid, and the outside
    window is drawn from the enumerated admissible positions under a per-row seed -- so every run
    that recomputes it gets the same answer at the same cost. That cost is not small: enumerating
    admissible positions for 2,563 frames takes about eleven minutes, which is twenty times the
    GPU time of a fast encoder and is paid once per encoder per condition. Caching it turns about
    six hours of repeated arithmetic into one pass.

    Saved as plain arrays rather than pickled objects so the file can be read by anything, and
    with the side and grid alongside, because crops are only meaningful against the geometry they
    were measured on.
    """
    import numpy as _np

    rows = _np.asarray(rows, dtype=_np.int64)
    columns = {"row": rows, "side": _np.int64(side), "grid": _np.asarray(grid, dtype=_np.int64)}
    for condition in ("head_window", "outside_window"):
        placed = crops[condition]
        columns["%s_top" % condition] = _np.array(
            [placed[int(r)].top for r in rows.tolist()], dtype=_np.int64)
        columns["%s_left" % condition] = _np.array(
            [placed[int(r)].left for r in rows.tolist()], dtype=_np.int64)
        columns["%s_placed" % condition] = _np.array(
            [placed[int(r)].placed for r in rows.tolist()], dtype=bool)
    _np.savez_compressed(path, **columns)


def load_crops(path, rows, side: int, grid: tuple) -> dict:
    """Read cached crops, refusing any file that does not describe this run's geometry.

    The refusals matter more than the loading. A crop file from a different side, a different
    annotation grid or a different row set would place every window somewhere plausible and wrong,
    and the extraction would finish normally. So the side, the grid and the exact row set are all
    compared before a single crop is used.
    """
    import numpy as _np

    stored = _np.load(path)
    rows = _np.asarray(rows, dtype=_np.int64)
    if int(stored["side"]) != int(side):
        raise ValueError("crop cache was built at side %d, this run uses %d"
                         % (int(stored["side"]), int(side)))
    if tuple(int(v) for v in stored["grid"]) != tuple(int(v) for v in grid):
        raise ValueError("crop cache was built on grid %s, this run uses %s"
                         % (tuple(stored["grid"]), tuple(grid)))
    if not _np.array_equal(stored["row"], rows):
        raise ValueError("crop cache covers %d rows and this run has %d; the row sets differ"
                         % (stored["row"].size, rows.size))

    out: dict = {}
    for condition in ("head_window", "outside_window"):
        placed = {}
        for index, row in enumerate(rows.tolist()):
            placed[int(row)] = Crop(
                int(row), int(stored["%s_top" % condition][index]),
                int(stored["%s_left" % condition][index]), int(side), tuple(grid),
                bool(stored["%s_placed" % condition][index]),
                "" if stored["%s_placed" % condition][index] else "not placed when cached")
        out[condition] = placed
    return out

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class HeadWindowsAnalysis(Analysis):
    """The two crops of the head-only control, and the geometry that decides where they go."""
    name = "head_windows"
    design = "The two crops of the head-only control: head_window (inside Brain) and outside_window (outside Brain, inside cone, no text)."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=1,
        description="head windows need plane/patient/machine for sub-plane and scanner analysis"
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
        from .head_masks import ANNOTATION_GRID
        return {
            "cohort": self.cohort,
            "n_frames": len(labels),
            "head_window_side": CHOSEN_SIDE,
            "outside_window_side": CHOSEN_SIDE,
            "grid": list(ANNOTATION_GRID),
            "note": "Head window and outside window crops",
        }
