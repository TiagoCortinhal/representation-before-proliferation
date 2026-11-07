# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R3: do two encoders arrange the POINTS WITHIN one frame the same way, at each distance?

R3b asked the cheap complementary question across frames and its answer is confounded where the
scanner probe saturates: where the scanner is near ceiling both trained and untrained arms sort
frames by scanner first, so the trained-minus-floor difference has little room left. **That
confound cannot operate here.** Within one frame the scanner is a constant, so no part of a
within-frame agreement can be carried by scanner separability. The ring marks are still reported
alongside, as context for a reader moving between the two experiments, but they do not bound this
measure.

**The position correction, and why it is not optional.** Two points near each other in the frame
have correlated features in *any* arm, trained or not, because they overlap in receptive field and
because the frame is smooth. That component is a property of the sampling geometry and would
appear identically in two independently initialised networks. So the mean similarity of each
ORDERED PAIR OF SCREEN POSITIONS, taken over all frames, is subtracted before anything is
correlated: what remains is how this frame departs from what that pair of positions usually does.
Without it the measure would report the grid, and the grid is the same for every arm.

**Granularity is the live confound here, in place of the scanner.** A sample grid of 16 x 16
asks for 256 points, but the arms do not have 256 distinct tokens to answer with: the stages run
from a 7 x 7 grid (49 tokens, ResNet50's final stage and its twins) to 64 x 64 (4,096, SAM and
MedSAM). Where an arm has fewer tokens than sample points, several points read the SAME token, so
its similarity rows carry ties that no amount of representation can break, and the achievable
agreement is capped by the coarser arm of the pair. :func:`distinct_tokens` records the count per
frame per arm and :func:`granularity_note` turns it into the flag a pair has to be read against.
This is the same class of problem as the feature-count dependence that forces a debiased CKA in
R3b, and it is handled the same way: measured and reported, not corrected away.

**Ties are ranked by average**, as elsewhere in this codebase, so a coarse arm's Spearman is
attenuated rather than undefined. Attenuation that is a property of the arm and not of the pair is
exactly what the matched untrained floor absorbs, which is why a pair's floor is its OWN twins and
not a global constant.
"""

from __future__ import annotations

import numpy as np

SAMPLE_SIDE = 16
"""Sample points per axis for R3: 256 per frame, in original-frame coordinates.

Half R2's 32 per axis, and deliberately. R3 holds a similarity ROW per point, so cost grows as the
square of the point count where R2's bin means grow linearly: 1,024 points would be a 1,024 x 1,024
matrix per frame per arm, sixteen times this one, for a resolution finer than the token grid of
most arms can support. 256 points already exceeds the 49 tokens of the coarsest arm by a factor of
five.
"""


def similarity(points: np.ndarray) -> np.ndarray:
    """Correlation similarity between every pair of points of one frame.

    The complement of ``run_cross_frame_agreement.dissimilarity``, with the same centring: each
    point's feature vector is centred over its OWN features and normalised, so the result is the
    correlation between two points' feature profiles and is invariant to a per-point offset and
    scale. Kept as the complement rather than re-derived so the two experiments cannot disagree
    about what "similar" means.
    """
    rows = np.asarray(points, dtype=np.float32)
    rows = rows - rows.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    rows = rows / norm
    return rows @ rows.T


def distinct_tokens(flat_cell: np.ndarray, usable: np.ndarray) -> int:
    """How many DIFFERENT tokens this frame's usable sample points actually read.

    The granularity record. A frame whose 256 usable points read 49 tokens cannot produce a
    similarity row with more than 49 distinct values however rich the representation is.
    """
    if not usable.any():
        return 0
    return int(np.unique(np.asarray(flat_cell)[np.asarray(usable, dtype=bool)]).size)


def granularity_note(left_tokens: float, right_tokens: float, points: int) -> dict:
    """The flag a pair is read against: does either arm have fewer tokens than sample points?

    ``limited_by`` names the coarser arm, because that is the one that caps the pair. A pair where
    both arms resolve every point is unflagged; a pair mixing 49 tokens with 4,096 is flagged and
    the agreement is an underestimate whose size is not known from these numbers alone.
    """
    coarsest = min(float(left_tokens), float(right_tokens))
    return {
        "median_distinct_tokens_left": float(left_tokens),
        "median_distinct_tokens_right": float(right_tokens),
        "sample_points": int(points),
        "ties_forced": bool(coarsest < points),
        "tie_ratio": float(points) / coarsest if coarsest > 0 else float("nan"),
        "limited_by": "left" if left_tokens <= right_tokens else "right",
        "note": ("where an arm reads fewer distinct tokens than there are sample points, its "
                 "similarity rows carry ties the representation cannot break, so the pair's "
                 "agreement is attenuated by sampling granularity and not only by "
                 "representation. The matched untrained floor shares the attenuation and is the "
                 "comparison that survives it."),
    }


def corrected_rows(block: np.ndarray, position_mean: np.ndarray,
                   keep: np.ndarray) -> np.ndarray:
    """One frame's off-diagonal similarity rows, position-corrected, over the kept points.

    Returns ``(n_keep, n_keep - 1)``: row ``p`` holds point ``p``'s corrected similarity to every
    other kept point, self removed. The diagonal is dropped rather than set to a constant because
    a constant would enter the rank correlation identically in both arms and inflate it.
    """
    index = np.flatnonzero(keep)
    sub = similarity(block[index]).astype(np.float64)
    sub -= position_mean[np.ix_(index, index)]
    count = index.size
    off = ~np.eye(count, dtype=bool)
    return sub[off].reshape(count, count - 1)


def rank_rows(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks along each row, centred, for a row-wise Pearson on ranks."""
    from scipy.stats import rankdata
    ranks = rankdata(values, axis=1).astype(np.float64)
    return ranks - ranks.mean(axis=1, keepdims=True)


def per_point_agreement(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Spearman per point between two arms' corrected similarity rows.

    Row-wise Pearson on average ties, which is Spearman. Vectorised over points because the
    alternative is one ``rankdata`` call per point per frame, and at 256 points over 2,563 frames
    that is 656,000 calls per pair.
    """
    a = rank_rows(left)
    b = rank_rows(right)
    numerator = (a * b).sum(axis=1)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    out = np.full(a.shape[0], np.nan)
    live = denominator > 0
    out[live] = numerator[live] / denominator[live]
    return out


class GroupedMean:
    """Per-category sums and counts per frame, so a patient jackknife needs no refit.

    A ring's value is the mean of its points' agreements over every frame that has such a point.
    Deleting a patient is then a subtraction of that patient's frames' sums and counts, not a
    recomputation -- which is what makes 20 deletions over 85 pairs affordable, and is the same
    reasoning that put the bin means on disk in R4.
    """

    def __init__(self, n_frames: int, n_categories: int) -> None:
        self.sums = np.zeros((n_frames, n_categories))
        self.counts = np.zeros((n_frames, n_categories), dtype=np.int64)

    def add(self, frame: int, categories: np.ndarray, values: np.ndarray) -> None:
        live = np.isfinite(values)
        if not live.any():
            return
        np.add.at(self.sums[frame], categories[live], values[live])
        np.add.at(self.counts[frame], categories[live], 1)

    def mean_over(self, frames: np.ndarray) -> np.ndarray:
        total = self.sums[frames].sum(axis=0)
        count = self.counts[frames].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    def per_frame(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.counts > 0, self.sums / np.maximum(self.counts, 1), np.nan)

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class WithinFrameAnalysis(Analysis):
    """R3: do two encoders arrange the POINTS WITHIN one frame the same way, at each distance?"""
    name = "within_frame"
    design = "R3: do two encoders arrange the POINTS WITHIN one frame the same way, at each distance?"
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=2,
        description="within_frame needs plane/patient/machine for sub-plane and scanner analysis"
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
            "note": "Within-frame encoder agreement at each radial distance",
        }
