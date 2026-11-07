# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Analysis side of the head-only control: one row set, and the restriction that enforces it.

The three arms were not all extracted on the same rows. ``head_window`` and ``outside_window`` run
on the 2,563 frames where both windows place at :data:`head_windows.CHOSEN_SIDE`; ``none`` was
extracted earlier, on all 2,677 mask-bearing frames, and is **restricted** to those same 2,563 at
analysis time rather than re-extracted. Re-extracting it would cost another pass over the SAM
family for no change in any value a probe sees, since the restriction is a row selection and not a
recomputation.

That makes alignment the thing that can go wrong, and it can go wrong silently. A cache is an
array whose rows are in cohort order but whose row NUMBERS are not stored in it: the i-th row of
``E_X.npy`` is the i-th entry of whatever row set the extraction was given, and nothing in the
``.npy`` says which set that was. Restricting by position instead of by cohort row, or restricting
a cache that was already restricted, produces an array of exactly the right shape holding the
wrong frames. Every probe downstream would run, and every number would be wrong by an amount
nobody could see.

:func:`restrict` therefore takes the row set the cache was built with, explicitly, and returns the
rows of the shared set in the shared set's own order. It refuses anything it cannot prove.
"""

from __future__ import annotations

import numpy as np

SHARED_ROWS = "shared_both_windows"
"""The row set every arm of the head-only control is analysed on, by LOGICAL name.

A logical name rather than a filename, because ``config.row_set`` resolves it and verifies the
md5 from the manifest. A bare filename was wrong in two ways at once here: it named
``block_m_rows_mask_bearing.npy``, which exists on media-server and not on the HPC, where the
same rows are in ``block_m_rows.npy``; and a filename carries no way to tell the 2,677-row set
from the superseded 2,717-row one, which differ by forty rows and load identically.

2,563 of the 2,677 mask-bearing frames: Aloka 469, Voluson E6 1,858, Voluson S10 236. A frame is
in it exactly when both windows place at 179 px, so the three arms describe one population and a
difference between them cannot be a difference in which frames they contain."""

EXTRACTED_ROWS = {
    "none": "mask_bearing",
    "head_window": SHARED_ROWS,
    "outside_window": SHARED_ROWS,
}
"""Which row set each arm's cache was EXTRACTED on, which is not the set it is analysed on.

Recorded here because the caches cannot say it themselves, and because the asymmetry is real and
easy to forget: ``none`` holds 2,677 rows and the other two hold 2,563."""


def restrict(features: np.ndarray, cache_rows, wanted) -> np.ndarray:
    """Rows of ``features`` for ``wanted``, in ``wanted``'s order, or a refusal saying why not.

    ``cache_rows`` is the row set the cache was built with -- not its length, and not an
    assumption. Passing the wrong one is the failure this function exists to make impossible, so
    it is a required argument rather than something inferred from the array's shape.
    """
    cache_rows = np.asarray(cache_rows, dtype=np.int64)
    wanted = np.asarray(wanted, dtype=np.int64)

    if features.shape[0] != cache_rows.size:
        raise ValueError(
            "the cache has %d rows and the row set given for it has %d. One of the two is not "
            "the set this cache was extracted on." % (features.shape[0], cache_rows.size))
    if cache_rows.size != np.unique(cache_rows).size:
        raise ValueError("the cache's row set repeats a cohort row, so no restriction is defined")

    position_of = {int(row): index for index, row in enumerate(cache_rows.tolist())}
    missing = [int(row) for row in wanted.tolist() if int(row) not in position_of]
    if missing:
        raise KeyError(
            "%d wanted rows are not in this cache, first %s. A cache extracted on a smaller set "
            "cannot be restricted to a larger one." % (len(missing), missing[:5]))

    return features[np.array([position_of[int(row)] for row in wanted.tolist()])]


def restriction_record(condition: str, cache_rows, wanted) -> dict:
    """What a result file must say about which rows it used, for one arm.

    Written into every result rather than left to the reader, because "2,563 rows" alone does not
    distinguish a cache extracted on 2,563 from one extracted on 2,677 and cut down, and the two
    are not the same provenance even though they hold identical values.
    """
    cache_rows = np.asarray(cache_rows, dtype=np.int64)
    wanted = np.asarray(wanted, dtype=np.int64)
    return {
        "condition": condition,
        "extracted_on": EXTRACTED_ROWS.get(condition, "unknown"),
        "extracted_rows": int(cache_rows.size),
        "analysed_on": SHARED_ROWS,
        "analysed_rows": int(wanted.size),
        "restricted": bool(cache_rows.size != wanted.size),
        "dropped_rows": int(cache_rows.size - wanted.size),
        "checksum_analysed_row_sum": int(wanted.sum()),
        "note": ("none was extracted on the 2,677 mask-bearing frames and is restricted to the "
                 "2,563 shared rows here; head_window and outside_window were extracted on the "
                 "shared rows directly. Every PCA and every probe is fitted on the shared rows "
                 "only, for all three arms."),
    }

# ---- Analysis registration ---------------------------------------------------------------------

import argparse
from pathlib import Path

from representation_analysis.registry import analyses
from representation_analysis.registry.analysis_base import Analysis, Requirements
from representation_analysis.config import Config

@analyses.register()
class BlockMAnalysis(Analysis):
    """Analysis side of the head-only control: one row set, and the restriction that enforces it."""
    name = "block_m"
    design = "Analysis side of the head-only control: one row set, and the restriction that enforces it."
    requires = Requirements(
        columns=("plane", "patient", "machine"),
        min_encoders=1,
        description="block_m needs plane/patient/machine for sub-plane and scanner analysis"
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
            "shared_rows": "shared_both_windows",
            "extracted_rows": {
                "none": "mask_bearing",
                "head_window": "shared_both_windows",
                "outside_window": "shared_both_windows",
            },
            "note": "Block M restriction logic - alignment of cache rows to shared row set",
        }
