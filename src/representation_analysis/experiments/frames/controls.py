# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""The geometry controls, so that no frame's silhouette can name the scanner that made it.

The measurement that forces all of this: the burnt-in text mask alone, with the image thrown away
and only the annotation's shape kept, identifies the scanner at **0.9953** balanced accuracy
against a chance of 0.3333. The cone's shape alone reaches 0.5594 and the two together 0.7812. A
representation read off an uncontrolled frame can therefore be read off the outline instead, and no
analysis in the paper may condition on one. Everything in this module exists to produce an input
for which that sentence is false.

**Why flattening the outside of the cone is not enough, and why the reason is itself a confound.**
``sector_flat`` replaces every pixel outside the sector with one constant. On Voluson E6 and S10
the caption sits outside the cone, so that removes it: the share of text pixels that fall inside
the cone is 0.012 and 0.000. On Aloka that share is **1.000** -- the annotation is printed inside
the sector -- so ``sector_flat`` cannot touch it at all. The control is thus strong on two scanners
and a no-op on the third, which means the strength of the control varies with the label the control
is meant to hide. (A') has no such asymmetry: it removes the recipient's own text mask and its
donors' on every scanner alike.

**Why (A') mixes rather than equalises.** The strict control, the set of pixels inside every
frame's cone and outside every frame's text mask, is EMPTY on this cohort; the largest rectangle
inscribed in it is 0 by 0. So (A') gives up on making the silhouette identical and makes it
uninformative instead. Each frame is shown through its own cone intersected with one donor cone
from each OTHER scanner, with its own text mask and its donors' removed, and everything outside
filled with one cohort-wide constant. The silhouette still varies frame to frame, which is fine;
what it no longer does is vary WITH the scanner, and that is the only part a probe can use.

The donors were drawn once, with seed 0, and written to ``a_prime_donors.npy``. They are read from
that file and never redrawn. Redrawing them would silently give a different control from the one
whose verification numbers are on record, and frame-by-frame reproducibility is the whole reason
the draw was written down.

**The verification is a real test here, not a formality.** Under a control that makes every
silhouette identical, chance decodability follows by construction and a probe only confirms the
arithmetic. (A') masks genuinely differ between frames, so the probe is the only evidence that what
differs is not the scanner. :meth:`Controls.keep_mask_probe` classifies the scanner from the mask
and nothing else, and the recorded result is a_prime 0.3228 against a chance of 0.3333: below
chance, which is what a feature carrying no class information looks like once a grouped fold split
has removed the patient shortcut.

**The (B) pair, and why one crop is useless alone.** ``b_square`` is the largest square inscribed
where the cone covers at least 95% of frames and text appears in at most 5%, 265 by 265 on a
512-square, taken in normalised coordinates so it is the same region of every frame. Comparing it
against an uncontrolled frame would confound two changes: the geometry has been removed, and three
quarters of the image has been thrown away. A plane probe would fall for the second reason and be
read as falling for the first. ``b_reference`` is the matched partner, the WHOLE frame resized onto
the same 265-square canvas, so it carries the same number of source pixels in a different place.
The quantity to quote is b_square minus b_reference, which isolates crop position from crop size.

**Two things nothing here controls, recorded rather than left to be discovered.** The three
scanners have different native aspect ratios and every encoder resizes its input to a square, so
each scanner is stretched by a different factor pair; a square on the common grid is not a square
in native pixels, and (B) does not remove that. And FETAL PLANES ships no pixel spacing, so tissue
per pixel differs by scanner and no mask or crop can equalise it. Residual scanner decodability
under any control here may be a sampling-density effect rather than a representational one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...config import Config

MASK_GRID = 256
"""Side of the common grid the cached cone and text masks were resampled onto.

The frames are not all the same size, so (A') has to intersect masks that live on different pixel
grids. Everything is therefore done on one square grid and lifted back to the frame's own shape at
the moment of use. 256 is what the cached arrays were built at and is not a free parameter here.
"""

WINDOW_GRID = 512
"""Side of the grid the (B) window search ran on. Finer than :data:`MASK_GRID` because a window is
a single box for the whole cohort and is worth locating to half a percent of the frame, whereas the
mask grid is multiplied by 12,058 frames."""

PROBE_SIDE = 32
"""Side the keep masks are downsampled to before the verification probe reads them."""

KEEP_MASKS = ("cone", "text", "a_prime", "union")
"""The four masks the verification probe compares.

``union`` is a misnomer and is kept anyway, because the recorded 0.7812 is filed under that name.
What it actually holds is the cone with the text removed, which is the keep mask of an
UNCONTROLLED frame. Read as an upper bound on what the raw geometry gives a probe, it is the number
(A') has to beat.
"""

MEASURED_KEEP_MASK_ACCURACY = {"cone": 0.5594, "text": 0.9953, "a_prime": 0.3228, "union": 0.7812}
"""Scanner balanced accuracy from each mask alone, as measured on 4,000 frames at seed 0.

Quoted here because they are the reason the module is shaped the way it is, not as a target a
recomputation is expected to hit: they are on a 4,000-frame sample of the cohort and a different
sample moves them in the third digit. The pair worth not confusing is this ``a_prime`` 0.3228,
from the four-mask probe, with the 0.3025 reported by the (A') builder's own verification. The two

answer the same question on different frames, 4,000 sampled against all 12,058, and handle an
unscored row differently; they are two measurements, not a disagreement.
"""

CUE_MARGIN = 0.05
"""How far above chance a mask has to classify before the control is called broken.

Not a significance threshold. A grouped five-fold probe on a few thousand frames has a per-run
spread of a percent or two, so a verdict drawn at chance itself would flip between samples.
"""

B_SQUARE_QUANTILE = 0.05
B_SQUARE_OVER = "frames"
"""Which cached sweep the (B) square is cut from.

``q`` is the share of frames allowed to violate the control: a pixel is kept when the cone covers
it in at least ``1 - q`` of frames and text fires on it in at most ``q``. ``over="frames"`` treats
every frame as its own geometry. The alternative, reducing each scanner to its own consensus
geometry first and intersecting the three, gives a larger window at the price of leaving
within-scanner depth and zoom variation uncontrolled, and is not what the extraction used.
"""

EXTRACTION_FILL_STRIDE = 20
"""Every twentieth frame contributes to the extraction's shared fill constant.

:meth:`~representation_analysis.data.FrameSource.shared_fill` defaults to every fortieth, which is
what the mask diagnostics used. The caches were built with every twentieth, and the two constants
differ, so a re-extraction that took the default would fill with a value no cache contains.
"""

EXTRACTED_CONDITIONS = ("none", "a_prime", "b_square", "b_reference",
                        "head_window", "outside_window")
"""The four inputs the controlled re-extraction writes a cache for.

Not the same list as ``data.CONDITIONS``. That one names what a frame is masked by and includes
``sector_flat``, which the module docstring explains is not usable as a control. This one names
what the re-extraction arms are, and its ``none`` is the no-text frame the shipped caches hold,
which is the baseline the other three are differenced against.
"""


def on_grid(mask: np.ndarray, side: int) -> np.ndarray:
    """A binary mask resampled onto a ``side``-square, by nearest neighbour.

    Nearest neighbour, and a threshold at half, because the result has to stay a mask: a mask
    averaged down and then used to index an array would quietly keep pixels no detector marked.
    """
    from PIL import Image

    image = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.asarray(image.resize((side, side), Image.NEAREST), dtype=np.uint8) > 127


def soft_on_grid(mask: np.ndarray, side: int) -> np.ndarray:
    """A binary mask resampled onto a ``side``-square as per-cell coverage in [0, 1], bilinearly.

    Bilinear and not nearest, and the difference decides how strong the verification probe is. A
    nearest-neighbour downsample of a mask discards where inside its cell the boundary fell, and
    the position of the cone edge and of the caption box is exactly the part of the silhouette that
    differs between scanners. Downsampling with nearest would hand the probe a weaker feature and
    make every control look better than it is.
    """
    from PIL import Image

    image = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.asarray(image.resize((side, side), Image.BILINEAR), dtype=np.float32) / 255.0


def largest_rectangle(mask: np.ndarray) -> tuple:
    """The largest axis-aligned all-True rectangle, as ``(top, bottom, left, right, area)``.

    The maximal-rectangle histogram sweep, linear in the number of cells. Written as a loop over
    an explicit stack rather than vectorised because the stack is what makes it linear; the
    obvious vectorisation is over candidate boxes and is quadratic.
    """
    height, width = mask.shape
    heights = np.zeros(width, dtype=np.int64)
    best = (0, 0, 0, 0, 0)
    for row in range(height):
        heights = np.where(mask[row], heights + 1, 0)
        stack: list = []
        for column in range(width + 1):
            current = heights[column] if column < width else 0
            start = column
            while stack and stack[-1][1] >= current:
                start, tall = stack.pop()
                area = int(tall) * (column - start)
                if area > best[4]:
                    best = (row - int(tall) + 1, row + 1, start, column, area)
            stack.append((start, current))
    return best


def largest_square(mask: np.ndarray) -> tuple:
    """The largest axis-aligned all-True square, as ``(side, (top, left))``.

    A square rather than the larger rectangle above, because every encoder resizes its input to a
    square: a tall narrow strip is stretched anisotropically by the preprocessing, and since the
    three scanners have different native aspects that stretch is itself scanner-shaped. Taking the
    square costs area and avoids putting back the cue the crop was cut to remove.

    The square is square on the common grid. In a frame's own pixels it is not, because the frame
    is not square, and the module docstring says what that leaves uncontrolled.
    """
    height, width = mask.shape
    previous = np.zeros(width, dtype=np.int64)
    best, corner = 0, (0, 0)
    for row in range(height):
        current = np.zeros(width, dtype=np.int64)
        for column in range(width):
            if not mask[row, column]:
                continue
            if row == 0 or column == 0:
                current[column] = 1
            else:
                current[column] = 1 + min(previous[column], current[column - 1],
                                          previous[column - 1])
            if current[column] > best:
                best = int(current[column])
                corner = (row - best + 1, column - best + 1)
        previous = current
    return best, corner


@dataclass(frozen=True)
class Window:
    """A box on the common grid, in the half-open convention, with the grid it was found on.

    The grid travels with the box because a window is only meaningful as a fraction of the frame.
    A box recorded as four integers and applied to a frame of a different size is the one mistake
    this type exists to make impossible.
    """

    grid: int
    top: int
    bottom: int
    left: int
    right: int

    @property
    def size(self) -> tuple:
        return int(self.bottom - self.top), int(self.right - self.left)

    @property
    def share(self) -> float:
        rows, columns = self.size
        return rows * columns / float(self.grid * self.grid)

    @property
    def is_square(self) -> bool:
        return self.size[0] == self.size[1]

    def normalised(self) -> dict:
        return {"top": self.top / self.grid, "bottom": self.bottom / self.grid,
                "left": self.left / self.grid, "right": self.right / self.grid}

    def pixels(self, height: int, width: int) -> tuple:
        """The same normalised region in one frame's own pixels, rounded to the nearest."""
        return (int(round(self.top / self.grid * height)),
                int(round(self.bottom / self.grid * height)),
                int(round(self.left / self.grid * width)),
                int(round(self.right / self.grid * width)))

    def describe(self) -> dict:
        return {"grid": self.grid, "rows": [self.top, self.bottom],
                "columns": [self.left, self.right], "size": list(self.size),
                "share_of_frame": self.share, "normalised": self.normalised()}


B_SQUARE = Window(grid=WINDOW_GRID, top=209, bottom=474, left=125, right=390)
"""The (B) square as the accepted extraction cut it: 265 on a side, 26.8% of the frame.

Written down as well as recomputed. :meth:`Controls.b_square` derives it from the cached sweep and
raises if the two disagree, because a crop that moved would change every (B) number without
changing a line of code.
"""


@dataclass(frozen=True)
class MixedAreas:
    """How much of the grid (A') keeps per frame, beside how much an uncontrolled frame keeps.

    The pair is the credibility check on (A') that does not involve a probe: if the controlled area
    came out systematically larger on one scanner, the control would have replaced a silhouette cue
    with an area cue and the probe might well not notice.
    """

    controlled: np.ndarray
    uncontrolled: np.ndarray

    def summary(self, scanner: np.ndarray) -> dict:
        """The published (A') area block, overall and per scanner.

        The means are taken in **float32**, which is not a tidiness question. The accepted numbers
        were accumulated into float32 arrays and reduced in float32, and recomputing the same areas
        in float64 moves the seventh digit, so a float64 mean does not reproduce the recorded
        0.6767308115959167 and a reader comparing the two would be chasing a difference that is
        nothing but the accumulator.
        """
        controlled = np.asarray(self.controlled, dtype=np.float32)
        uncontrolled = np.asarray(self.uncontrolled, dtype=np.float32)
        scanner = np.asarray(scanner)
        return {
            "mean_kept_area": float(controlled.mean()),
            "mean_kept_area_uncontrolled": float(uncontrolled.mean()),
            "per_scanner": {
                name: {"n_frames": int((scanner == name).sum()),
                       "mean_kept_area_controlled": float(controlled[scanner == name].mean()),
                       "mean_kept_area_uncontrolled": float(uncontrolled[scanner == name].mean())}
                for name in sorted(set(scanner.tolist()))},
        }


class Controls:
    """(A') silhouette mixing, its verification probe, the (B) crops, and the extraction driver."""

    def __init__(self, config: Config | None = None, controls_root: Path | str | None = None,
                 grid: int = MASK_GRID):
        self.config = config or Config()
        self.probes = self.config.probes
        if controls_root is not None:
            self.root = Path(controls_root)
        elif (self.config.paths.data / "masks" / "controls").exists():
            self.root = self.config.paths.data / "masks" / "controls"
        else:
            self.root = self.config.paths.data / "out_controls"
        self.grid = int(grid)
        self._cones = None
        self._texts = None
        self._donors = None
        self._b_square = None
        self._crops = None
        self._crop_rows = None

    # ---- the frozen inputs -----------------------------------------------------------------------

    def grids(self) -> tuple:
        """The cached cone and text masks for every frame, on the common grid.

        Memory-mapped rather than read. The two arrays are 790 MB each and a donor lookup touches
        three rows of them per frame, so loading either in full would cost more than the whole of
        (A') does and would put two workers on this machine into swap.
        """
        if self._cones is None:
            self._cones = np.load(self.root / "cone_grid.npy", mmap_mode="r")
            self._texts = np.load(self.root / "text_grid.npy", mmap_mode="r")
            if self._cones.shape[1] != self.grid:
                raise ValueError("the cached masks are on a %d-grid and this instance expects %d"
                                 % (self._cones.shape[1], self.grid))
        return self._cones, self._texts

    def donors(self) -> np.ndarray:
        """The frozen donor assignment, one row per frame, ``-1`` where a column is unused.

        The column for a frame's own scanner stays at ``-1``: a frame does not donate to itself,
        and the recipient's own cone and text are already in the mixture. Reading the file rather
        than redrawing is the point; see the module docstring.
        """
        if self._donors is None:
            self._donors = np.load(self.root / "a_prime_donors.npy")
        return self._donors

    # ---- (A') silhouette mixing ------------------------------------------------------------------

    def a_prime_keep(self, row: int) -> np.ndarray:
        """The mask (A') shows for one frame: donor-intersected cone, every text mask removed.

        Intersection over the cones and union over the text masks, which is the only combination
        that is safe in both directions. A union of cones would show a recipient pixels its own
        detector never called imaging, and an intersection of text masks would leave a donor's
        caption visible wherever the recipient had none, which is precisely the cue being removed.
        """
        cones, texts = self.grids()
        cone = np.array(cones[row])
        text = np.array(texts[row])
        for donor in self.donors()[row]:
            if donor < 0:
                continue
            cone &= cones[donor]
            text |= texts[donor]
        return cone & ~text

    def a_prime_areas(self, rows: np.ndarray | None = None) -> MixedAreas:
        """Kept area per frame under (A') and under no control, as a share of the grid."""
        cones, texts = self.grids()
        rows = np.arange(len(self.donors())) if rows is None else np.asarray(rows)
        controlled = np.zeros(len(rows))
        uncontrolled = np.zeros(len(rows))
        for position, row in enumerate(rows):
            row = int(row)
            controlled[position] = float(self.a_prime_keep(row).mean())
            uncontrolled[position] = float((np.asarray(cones[row])
                                            & ~np.asarray(texts[row])).mean())
        return MixedAreas(controlled=controlled, uncontrolled=uncontrolled)

    def a_prime_frame(self, array: np.ndarray, row: int, fill: float) -> np.ndarray:
        """One frame under (A'): the kept region at its own values, one constant everywhere else.

        The mask is lifted from the common grid to the frame's own shape here rather than built at
        the frame's shape in the first place, because the donors are other frames and their masks
        are on other pixel grids; the grid is what makes the intersection meaningful at all.

        ``fill`` is one number for the whole cohort and every scanner, not a per-frame mean. A
        per-frame fill would reintroduce exactly what the control removes: the fill value would
        then depend on the frame's own brightness, which is scanner-specific.
        """
        from PIL import Image

        array = np.asarray(array, dtype=np.float32).copy()
        height, width = array.shape[0], array.shape[1]
        keep = self.a_prime_keep(row)
        lifted = np.asarray(Image.fromarray((keep.astype(np.uint8) * 255))
                            .resize((width, height), Image.NEAREST), dtype=np.uint8) > 127
        array[~lifted] = fill
        return array

    # ---- the verification probe ------------------------------------------------------------------

    def keep_mask_features(self, rows: np.ndarray, side: int = PROBE_SIDE) -> dict:
        """The four keep masks of :data:`KEEP_MASKS`, downsampled and flattened, per frame.

        The mask and nothing else. No pixel of the image enters the feature matrix, so a probe that
        succeeds here has classified the scanner from the shape of the visible region alone, which
        is the claim being tested.
        """
        cones, texts = self.grids()
        rows = np.asarray(rows)
        out = {kind: np.zeros((len(rows), side * side), dtype=np.float32)
               for kind in KEEP_MASKS}
        for position, row in enumerate(rows):
            row = int(row)
            cone, text = np.asarray(cones[row]), np.asarray(texts[row])
            out["cone"][position] = soft_on_grid(cone, side).ravel()
            out["text"][position] = soft_on_grid(text, side).ravel()
            out["a_prime"][position] = soft_on_grid(self.a_prime_keep(row), side).ravel()
            out["union"][position] = soft_on_grid(cone & ~text, side).ravel()
        return out

    def _scanner_from_mask(self, block: np.ndarray, scanner: np.ndarray,
                           patient: np.ndarray) -> dict:
        """Scanner balanced accuracy from one mask feature matrix, out of patient-grouped folds.

        Grouped by patient, as everywhere else: a patient contributes many frames of the same
        anatomy on the same machine and its masks are near-duplicates, so a row-wise split would
        have the probe recognise the patient and report it as recognising the scanner. That failure
        reads as a strong result rather than a broken one, which is why the control would have
        looked fine and been useless.

        The probe is the paper's one probe configuration, but spelled out here rather than taken
        from ``ProbeSuite``: the frozen base does not carry the probe suite, and this module may
        not add to it. Every constant comes from ``Config.probes`` so that the two cannot drift
        apart on a penalty or a fold count while they coexist.

        ``multi_class`` is deliberately not named. ``LogisticRegression`` resolves its default to
        the multinomial fit for the ``lbfgs`` solver, which is what the recorded numbers were
        computed with, and naming it is a removal warning from scikit-learn 1.5 onwards.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        patient = np.asarray(patient)
        scanner = np.asarray(scanner)
        predicted = np.empty(len(scanner), dtype=object)
        for held in self.probes.fold_assignment(np.unique(patient)):
            test = np.isin(patient, held)
            if test.all() or not test.any():
                continue
            scaler = StandardScaler().fit(block[~test])
            model = LogisticRegression(C=self.probes.logistic_c, max_iter=self.probes.max_iter,
                                       random_state=self.probes.seed)
            model.fit(scaler.transform(block[~test]), scanner[~test])
            predicted[test] = model.predict(scaler.transform(block[test]))

        # A row no fold held out is left unscored rather than counted as wrong. It happens only
        # when a fold degenerates, and scoring it against a probe that trained on it would be the
        # one reading of this number that cannot be trusted.
        scored = predicted != None  # noqa: E711
        truth = scanner[scored]
        guess = predicted[scored].astype(str)
        accuracy = float(np.mean([np.mean(guess[truth == name] == name)
                                  for name in sorted(set(truth.tolist()))]))
        return {"scanner_balanced_accuracy": accuracy, "n_scored": int(scored.sum())}

    def keep_mask_probe(self, rows: np.ndarray, scanner: np.ndarray, patient: np.ndarray,
                        side: int = PROBE_SIDE) -> dict:
        """Can the scanner be read from the mask alone, for each of the four masks?

        This is what validates (A'). The cone and the ``union`` rows say how large the cue is in an
        uncontrolled frame, the text row says it is nearly perfect, and the ``a_prime`` row says
        whether the control removed it. A mask at chance carries no scanner cue; a mask clearly
        above chance means every analysis conditioned on that input inherits one.

        ``rows`` indexes the cohort's kept frames, the same coordinates the cached grids and the
        donor file are in.
        """
        rows = np.asarray(rows)
        scanner = np.asarray(scanner)
        patient = np.asarray(patient)
        if len(scanner) != len(rows) or len(patient) != len(rows):
            raise ValueError("scanner and patient must already be restricted to rows: got %d and "
                             "%d labels for %d frames"
                             % (len(scanner), len(patient), len(rows)))

        features = self.keep_mask_features(rows, side)
        kept_share = np.array([float(self.a_prime_keep(int(row)).mean()) for row in rows])
        present = sorted(set(scanner.tolist()))

        # Chance is declared from the configured class count, not counted off the sample. A subset
        # missing a scanner would otherwise be corrected against its own scale and its number would
        # not be comparable with any other; ``n_scanners_present`` makes that case visible instead
        # of silently rescaling it.
        chance = float(self.probes.chance(self.probes.scanner_classes))
        report = {"side": int(side), "n_frames": int(len(rows)), "chance": chance,
                  "n_scanners_present": len(present),
                  "kept_share_by_scanner": {
                      name: {"n": int((scanner == name).sum()),
                             "mean": float(kept_share[scanner == name].mean()),
                             "sd": float(kept_share[scanner == name].std()),
                             "min": float(kept_share[scanner == name].min()),
                             "max": float(kept_share[scanner == name].max())}
                      for name in present},
                  "masks": {}}
        for kind in KEEP_MASKS:
            got = self._scanner_from_mask(features[kind], scanner, patient)
            got["above_chance"] = got["scanner_balanced_accuracy"] - chance
            report["masks"][kind] = got
        read = report["masks"]["a_prime"]["scanner_balanced_accuracy"]
        report["leaves_a_cue"] = bool(read > chance + CUE_MARGIN)
        return report

    # ---- (B) the two crops -----------------------------------------------------------------------

    def sweep(self, q: float = B_SQUARE_QUANTILE, over: str = B_SQUARE_OVER) -> np.ndarray:
        """The cached eligibility mask at one tolerance, on the window grid."""
        if over not in ("frames", "scanners"):
            raise ValueError("over must be 'frames' or 'scanners', not %r" % over)
        return np.load(self.root / ("keep_over_%s_q%03d.npy" % (over, round(q * 1000))))

    def window(self, q: float = B_SQUARE_QUANTILE, over: str = B_SQUARE_OVER,
               shape: str = "square") -> Window:
        """The largest box of the requested shape inscribed in the sweep at ``q``."""
        eligible = self.sweep(q, over)
        grid = int(eligible.shape[0])
        if shape == "square":
            side, (top, left) = largest_square(eligible)
            return Window(grid=grid, top=int(top), bottom=int(top + side),
                          left=int(left), right=int(left + side))
        if shape == "rectangle":
            top, bottom, left, right, _ = largest_rectangle(eligible)
            return Window(grid=grid, top=int(top), bottom=int(bottom), left=int(left),
                          right=int(right))
        raise ValueError("shape must be 'square' or 'rectangle', not %r" % shape)

    def b_square(self) -> Window:
        """The (B) crop window, recomputed from the cached sweep and checked against the record.

        The check is not ceremony. The window is four integers that nothing downstream recomputes,
        so if the sweep were rebuilt at a different tolerance every (B) number would move with no
        visible change anywhere; raising here is the only place that can be noticed.

        Held on the instance after the first call, because the search is a sequential sweep over a
        512-square and the extraction asks for the window once per frame.
        """
        if self._b_square is None:
            found = self.window(B_SQUARE_QUANTILE, B_SQUARE_OVER, "square")
            if found != B_SQUARE:
                raise ValueError("the cached q=%.3f sweep gives %s; the accepted (B) crop is %s"
                                 % (B_SQUARE_QUANTILE, found.describe(), B_SQUARE.describe()))
            self._b_square = found
        return self._b_square

    def b_square_crop(self, array: np.ndarray) -> np.ndarray:
        """One frame cut to the (B) window, in that frame's own pixels."""
        window = self.b_square()
        array = np.asarray(array)
        top, bottom, left, right = window.pixels(array.shape[0], array.shape[1])
        return array[top:bottom, left:right]

    def b_reference(self, image):
        """The size-matched partner of :meth:`b_square_crop`: the whole frame on the same canvas.

        The matching is on the common grid, where both arms hand the encoder a 265-square. What
        differs is what fills it, a quarter of the frame at its own detail against the whole frame
        downsampled to fit, so the difference between the two is crop position with crop size held
        fixed. In native pixels the match is only approximate, because rounding a normalised window
        into three different frame shapes cannot land on one pixel count.

        Bicubic, because this arm is a resample of real tissue rather than of a mask, and the
        nearest-neighbour aliasing that :func:`on_grid` wants is a texture artefact here.
        """
        from PIL import Image

        side = self.b_square().size[0]
        return image.resize((side, side), Image.BICUBIC)

    # ---- (d) the four-condition extraction driver ------------------------------------------------

    # ---- the head-only control's two crops -------------------------------------------------------

    def attach_windows(self, crops: dict, rows) -> None:
        """Supply the per-frame crops of the head-only control, and the cohort row of each frame.

        ``rows`` is taken explicitly and not derived from the position, because this control runs
        on the 2,677-row brain subset while the crops, the cached cone and text grids and the
        donor file are all indexed by the FULL 12,058-row cohort. Using the subset position as a
        cohort row is the mistake this argument exists to prevent: it would silently crop each
        frame with another frame's window, every array would have the right shape, and the only
        symptom would be a result.
        """
        expected = set(crops.get("head_window", {})) | set(crops.get("outside_window", {}))
        missing = [int(row) for row in rows if int(row) not in expected]
        if missing:
            raise KeyError("no window was placed for %d of the %d rows, first %s"
                           % (len(missing), len(rows), missing[:5]))
        self._crops = crops
        self._crop_rows = [int(row) for row in rows]

    def window_crop(self, position: int, condition: str, image):
        """One frame cropped to its window, or a stated refusal when the window was not placed.

        A frame whose window could not be placed raises rather than returning the uncropped frame
        or a fill: either would put a frame into the cache that is not under the condition the
        cache claims, and the drop is meant to be counted per scanner by the caller before any
        extraction starts, not discovered here one frame at a time.
        """
        if self._crops is None or self._crop_rows is None:
            raise RuntimeError("condition %r needs attach_windows() first" % condition)
        row = self._crop_rows[position]
        crop = self._crops[condition][row]
        if not crop.placed:
            raise ValueError("row %d has no %s: %s" % (row, condition, crop.reason))
        return image.crop(crop.on(image.height, image.width))

    def extraction_fill(self, paths, store, index_of: dict, open_paths=None) -> float:
        """The one in-cone mean every flattening arm of the extraction fills with.

        Wrapped rather than left to the caller only because of the stride: see
        :data:`EXTRACTION_FILL_STRIDE` for why the default is the wrong one here.
        """
        from ...inputs import FrameSource

        return FrameSource(self.config, condition="none").shared_fill(
            list(open_paths) if open_paths is not None else paths, store, index_of,
            every=EXTRACTION_FILL_STRIDE, keys=list(paths))

    def prepared(self, position: int, path: str, condition: str, masked,
                 fill: float, key: str | None = None, frames=None):
        """One frame as the encoder sees it under one of :data:`EXTRACTED_CONDITIONS`.

        ``masked`` is the no-text transform, which runs first for every condition including the
        crops. That ordering is not interchangeable: cropping before removing the annotation would
        leave any caption inside the window in place, and under (B) the window was chosen to hold
        text in at most 5% of frames, which is a tolerance rather than a guarantee.

        ``position`` indexes the cached grids and the donor file; ``path`` is the same frame on
        disk. Both are taken because (A') needs the first and the mask store needs the second, and
        deriving either from the other here would hide the alignment the whole control rests on.
        """
        from PIL import Image

        if condition not in EXTRACTED_CONDITIONS:
            raise KeyError("condition %r is not one of %s"
                           % (condition, list(EXTRACTED_CONDITIONS)))
        if frames is not None:
            # The cached no-text frame IS what masked() would return: the cache is built by
            # FrameSource.frame under this same condition, so the masking is that code and not a
            # second copy of it. Keyed by the stored path, never by position.
            image = Image.fromarray(frames.frame(key if key is not None else path)
                                    .astype(np.uint8))
        else:
            image = masked(Image.open(path).convert("RGB"), key if key is not None else path)
        if condition == "none":
            return image
        if condition in ("head_window", "outside_window"):
            return self.window_crop(position, condition, image)
        if condition == "b_reference":
            return self.b_reference(image)
        array = np.asarray(image, dtype=np.float32)
        if condition == "a_prime":
            array = self.a_prime_frame(array, position, fill)
        else:
            array = self.b_square_crop(array)
        # Back through uint8 because this is an encoder input and the released caches were built
        # from one. The clip matters for (A') only, where the fill is a cohort mean that a frame's
        # own dynamic range need not contain.
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))

    def extract(self, space: str, condition: str, paths, store, index_of: dict,
                fill: float | None = None, device: str = "cuda", batch: int = 32,
                local_paths=None, frames=None, rows=None) -> tuple:
        """Re-embed the whole cohort under one control, returning the block and its provenance.

        Four conditions, one run each, so every arm is a cache a downstream analysis reads rather
        than a transformation it repeats. ``none`` is the baseline the other three are differenced
        against, and the pair to quote is always b_square minus b_reference.

        Writing is left to the caller. The released script ended in ``np.save`` and an argparse
        shell; keeping those here would make this module unimportable without torch and would put
        a result path inside a library, and the result tree has one owner per module.
        """
        from ...encoders import loading, registry

        if condition not in EXTRACTED_CONDITIONS:
            raise KeyError("condition %r is not one of %s"
                           % (condition, list(EXTRACTED_CONDITIONS)))
        from .detector_masks import masking_transform

        masked = masking_transform(store, index_of, "no-text")
        open_paths = list(local_paths) if local_paths is not None else list(paths)
        if len(open_paths) != len(paths):
            raise ValueError("local_paths has %d entries for %d frames"
                             % (len(open_paths), len(paths)))
        fill = (self.extraction_fill(paths, store, index_of, open_paths)
                if fill is None else float(fill))

        spec = self._encoder_spec(space, registry)
        request = self.counterpart_request(space)
        fingerprint = None
        if request is None:
            loaded = loading.load(spec, device)
        else:
            # THE FINGERPRINT GATE, before a single frame is embedded. An untrained counterpart of
            # the wrong architecture writes a perfectly well-formed cache: right row count, right
            # dtype, finite throughout, and a width that is sometimes right too. Nothing
            # downstream can see it. Three things it cannot fake -- total parameter count, the
            # ordered list of module class names, and the shape of every parameter and buffer --
            # are checked here against the pretrained twin loaded through the same calls.
            #
            # Checked before the run rather than after because an hour of K80 time on the wrong
            # network is wasted either way, and a build that cannot be fingerprinted should say so
            # before it writes.
            from ...encoders import EncoderZoo

            name, seed = request
            zoo = EncoderZoo(self.config)
            if zoo.random_spec(name, seed=seed) != spec:
                raise SystemExit(
                    "%s: the spec the gate checks and the spec the run uses are not the same "
                    "object. Refusing to extract." % space)
            # THE GATE RUNS ON THE CPU, and the counterpart is then loaded on `device` for the
            # run. Not a convenience: counterpart_pair holds the pretrained twin AND the
            # counterpart at once, and on a 12 GB K80 that is fatal for the big ones. SD-DIFT
            # alone reaches ~8 GB at batch 4, so the pair OOMs during the gate and three cells
            # died that way before this was changed. MedSAM at 1024 px is 5.5 GB and would be
            # next.
            #
            # Nothing is lost. The fingerprint is parameter count, module classes, parameter
            # shapes and buffer shapes: properties of the architecture, identical on any device.
            # What it does cost is that the model fingerprinted is not the same Python object as
            # the model used, so that is not assumed either -- the run's model is fingerprinted
            # again after loading and compared to the gate's. random_spec seeds before
            # construction, so the two builds are the same network, and this checks it rather
            # than trusting it.
            gate_device = "cpu"
            pair = zoo.counterpart_pair(name, seed=seed, device=gate_device)
            fingerprint = pair["comparison"]
            if fingerprint.get("comparable") and not fingerprint.get("same_architecture"):
                raise SystemExit(
                    "%s: the untrained counterpart is NOT the same architecture as %s. "
                    "parameters trained %s vs random %s; module classes %s; parameter shapes %s. "
                    "First divergence: %s. A counterpart of the wrong architecture is not a weak "
                    "floor, it is a different measurement."
                    % (space, name, fingerprint["n_parameters"]["trained"],
                       fingerprint["n_parameters"]["random"],
                       "match" if fingerprint["module_classes_match"] else "DIFFER",
                       "match" if fingerprint["parameter_shapes_match"] else "DIFFER",
                       fingerprint.get("first_parameter_divergence")
                       or fingerprint.get("first_module_divergence")
                       or ("buffer shapes differ" if not fingerprint["buffer_shapes_match"]
                           else None)))
            if not fingerprint.get("comparable"):
                print("WARNING %s exposes no torch module; fingerprint not taken (%s)"
                      % (space, fingerprint.get("why")), flush=True)
            gate_print = zoo.fingerprint(pair["random"])
            # Both CPU models dropped before anything touches the accelerator.
            del pair
            loaded = loading.load(spec, device)
            run_print = zoo.fingerprint(loaded)
            if gate_print.get("available") and run_print.get("available"):
                differing = [key for key in ("n_parameters", "module_classes",
                                             "parameter_shapes", "buffer_shapes")
                             if gate_print.get(key) != run_print.get(key)]
                if differing:
                    raise SystemExit(
                        "%s: the counterpart loaded on %s is not the network the gate checked on "
                        "%s; %s differ. random_spec seeds before construction, so two builds from "
                        "one spec must agree. Refusing to extract."
                        % (space, device, gate_device, ", ".join(differing)))
            fingerprint = dict(fingerprint)
            fingerprint["gate_device"] = gate_device
            fingerprint["run_device"] = device
            fingerprint["run_build_matches_gate_build"] = True

        # An encoder whose embedding is not a function of the image alone gets told which rows it
        # is looking at, so it can key itself to the row instead of to batch position. Only
        # SD-DIFT needs this: its noise draw restarts per call, so without row ids the image at
        # batch index k always receives the k-th noise block. `rows` is optional and the hook is
        # feature-detected, so every other loader and every existing caller is untouched.
        keyed = rows is not None and hasattr(loaded.embed, "set_row_ids")
        if rows is not None and len(rows) != len(paths):
            raise ValueError("rows has %d entries for %d frames" % (len(rows), len(paths)))
        if rows is not None and not keyed and hasattr(loaded.embed, "noise_mode"):
            raise SystemExit(
                "%s exposes a noise mode but no set_row_ids, so its rows cannot be keyed and the "
                "cache would silently depend on batch position" % space)

        blocks = []
        for start in range(0, len(paths), batch):
            stop = min(start + batch, len(paths))
            prepared = [self.prepared(position, open_paths[position], condition, masked,
                                      fill, key=paths[position], frames=frames)
                        for position in range(start, stop)]
            if keyed:
                loaded.embed.set_row_ids([int(r) for r in rows[start:stop]])
            blocks.append(np.asarray(loaded.embed(prepared), dtype=np.float32))
        features = np.concatenate(blocks, axis=0)
        record = self.extraction_record(space, condition, spec, features, fill)
        if hasattr(loaded.embed, "noise_mode"):
            # Recorded for every run, not only the new ones: a cache that does not say how its
            # noise was keyed cannot be compared with one that does, and the two differ by far
            # more than float noise.
            record["noise_keying"] = {
                "mode": getattr(loaded.embed, "noise_mode"),
                "row_ids_supplied": bool(keyed),
                "note": ("per_row: the noise block is drawn from a generator seeded by the row "
                         "id, so a row's embedding is a property of the row. per_batch: the "
                         "historical draw, one stream re-seeded per call, under which a row's "
                         "embedding depends on its index within its extraction batch."),
            }
        if request is not None:
            name, seed = request
            # Recorded, not implied. The spec name carries "-random" but not the seed, and the
            # seed is the whole identity of a draw, so a reader of this cache must not have to
            # reconstruct it from the space string's spelling.
            record["counterpart"] = {
                "encoder": name,
                "seed": seed,
                "spec_name": spec.name,
                "route": "EncoderZoo.random_spec via Controls._encoder_spec",
                "fingerprint": fingerprint,
                "registry_width": int(spec.dim),
            }
            if int(features.shape[1]) != int(spec.dim):
                raise SystemExit(
                    "%s produced width %d where the registry declares %d. A counterpart of the "
                    "wrong architecture writes a well-formed cache, so this is refused rather "
                    "than noted." % (space, features.shape[1], spec.dim))
        return features, record

    LEGACY_RANDOM = {"random_resnet50": "ResNet50", "random_vitb16": "Sup-ViT-B"}
    """The two control-network names the released results were computed under.

    They are kept because ``experiments.matched_floor`` keys its architecture table on
    ``random_resnet50_s0`` and the five siblings, and because a published cache is identified by
    the space string it records. They now resolve through the same single route as every other
    counterpart; only the spelling is legacy.
    """

    @staticmethod
    def counterpart_request(space: str):
        """``(encoder, seed)`` if ``space`` names an untrained counterpart, else ``None``.

        Two spellings, one meaning:

        ``<Encoder>-random_s<seed>``   the general form, any encoder in the registry
        ``random_<model>_s<seed>``     the two legacy control names (see :data:`LEGACY_RANDOM`)

        The seed is part of the name in both, and that is not decoration: a control is only a
        control if the draw is recorded, and two counterparts on a shared backbone must differ by
        seed or a same-architecture floor is a network compared with itself.
        """
        if space.startswith("random_") and "_s" in space:
            stem, _, seed = space.rpartition("_s")
            if stem in Controls.LEGACY_RANDOM and seed.isdigit():
                return Controls.LEGACY_RANDOM[stem], int(seed)
        marker = "-random_s"
        if marker in space:
            base, _, seed = space.rpartition(marker)
            if base and seed.isdigit():
                return base, int(seed)
        return None

    def _encoder_spec(self, space: str, registry):
        """The encoder record for ``space``, including the randomly initialised control networks.

        THE ONE ROUTE. A counterpart spec is obtained from :meth:`EncoderZoo.random_spec` and
        from nowhere else. This function used to build its own with ``dataclasses.replace``, and
        that is the defect this version exists to remove, for two reasons that compound:

        * ``random_spec`` RENAMES the spec to ``<name>-random``, and ``_load_local`` dispatches on
          that name after stripping the suffix. A hand-built spec keeps the encoder's own name, so
          for the LOCAL family the dispatch matched the pretrained branch and the "untrained"
          cache was the encoder wearing an untrained label. FetalCLIP once came out 768 wide where
          it is a 1024-wide ViT-L, and MOFO 768 where CSWin is 512; USFM's BEiT-B is 768 and so was
          the fallback, so for that one nothing in the output would have shown it at all.
        * the hand-built table covered two encoders of sixteen, so every other counterpart raised
          ``KeyError`` and no untrained arm could be extracted under any condition.

        ``EncoderZoo.counterpart_pair`` -- the gate :meth:`extract` runs before embedding -- builds
        its random side with this same ``random_spec``, so the spec checked and the spec used are
        one object, not two that agree today.
        """
        request = self.counterpart_request(space)
        if request is None:
            return registry.get(space)
        from ...encoders import EncoderZoo

        name, seed = request
        return EncoderZoo(self.config).random_spec(name, seed=seed)

    def native_geometry(self, paths, scanner: np.ndarray, spec, per_scanner: int = 200) -> dict:
        """Each scanner's median frame shape and the stretch the encoder's square resize applies.

        Measured and recorded rather than corrected, because it cannot be corrected here: the
        encoders are frozen and all of them resize to a square. The anisotropy per scanner is the
        size of the one geometric cue no control in this module removes.
        """
        from PIL import Image

        scanner = np.asarray(scanner)
        out = {}
        for name in sorted(set(scanner.tolist())):
            shapes = []
            for position in np.flatnonzero(scanner == name)[:per_scanner]:
                with Image.open(paths[position]) as handle:
                    shapes.append((handle.height, handle.width))
            height = float(np.median([shape[0] for shape in shapes]))
            width = float(np.median([shape[1] for shape in shapes]))
            out[name] = {"median_height": height, "median_width": width,
                         "aspect_width_over_height": width / height,
                         "stretch_to_model_square": {
                             "x": spec.side / width, "y": spec.side / height,
                             "anisotropy_x_over_y": (spec.side / width) / (spec.side / height)}}
        return out

    def extraction_record(self, space: str, condition: str, spec, features: np.ndarray,
                          fill: float) -> dict:
        """What a controlled cache must carry to be comparable with another one."""
        return {
            "provenance": self.config.provenance(),
            "condition": condition,
            "space": space,
            "n_frames": int(features.shape[0]),
            "width": int(features.shape[1]),
            "model_input_side": int(spec.side),
            "model_transform": spec.transform.name,
            "shared_fill_constant": float(fill),
            "fill_stride": EXTRACTION_FILL_STRIDE,
            "square_window": self.b_square().describe(),
            "uncontrolled_limitation": (
                "FETAL PLANES ships no pixel spacing, so tissue per pixel differs by scanner and "
                "no mask or crop in this study equalises it. Any residual scanner decodability "
                "may be a sampling-density effect rather than a representational one."),
        }


# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config
from representation_analysis.inputs import FrameSource
from representation_analysis.measures import ProbeSuite

@analyses.register()
class ControlsAnalysis(Analysis):
    """Geometry controls: text mask, cone, sector_flat, A', b_square, b_reference."""
    name = "controls"
    design = "Geometry controls: text mask, cone, sector_flat, A', b_square, b_reference."
    requires = Requirements(
        columns=("machine", "operator"),
        min_encoders=1,
        description="controls need machine/operator for scanner decodability tests"
    )

    def __init__(self, config: Config | None = None) -> None:
        super().__init__(config)
        self.controls = Controls(config)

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
        parser.add_argument("--out", type=Path, required=True,
                            help="Output JSON path")

    def run(self, labels, features: dict, encoders: list) -> dict:
        # Controls are applied to frames, not features
        # This analysis returns the control metadata for each condition
        from ...inputs import CONDITIONS

        b_sq = (
            self.controls.b_square().describe()
            if (self.controls.root / "keep_over_frames_q050.npy").exists()
            else B_SQUARE.describe()
        )
        return {
            "conditions": list(CONDITIONS),
            "b_square": b_sq,
            "native_geometry": {},
        }
