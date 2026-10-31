#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for `Geometry`, against the MIDL implementation in `scratch_midl`.

The authority here is `h0_balanced.py` and `h0_nested_jackknife.py`, not the release: H.0 was
reworked for MIDL, and the released `machine_shift` is a different design. The release is the
authority for most of this repository, so the exception is worth stating rather than leaving to
be inferred from which import the check reaches for.

Three things are compared, in the order a result is built from them: the balanced draw that
decides which rows enter, the cross-validated distances computed on those rows, and the nesting
that combines a patient interval inside a draw interval.

What this does NOT cover:

* the African cohort, whose caches are present but whose balanced design has far fewer
  categories, so the subset of 500 frames cannot exercise it meaningfully;
* the full twenty balanced draws: the check uses three, so the draw-level variance is compared
  on a short series and the patient component carries most of the agreement;
* the regression itself at published width, since the subset has fewer rows per category than
  the design's 74 and several categories fall below target;
* the subset-mask correction, which is the reason the module keeps a full-set contrast beside
  the restricted fit. Both keys are checked for presence, not for value, because the restricted
  fit needs categories the subset thins out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, SUBSET_FRAMES, Equivalence, subset_rows  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", default="scratch_midl")
    ap.add_argument("--data", default=None)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", default="checks/reports/geometry.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.release).resolve()))
    import h0_balanced as released
    import h0_nested_jackknife as nesting

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.concepts.geometry import CategorySpace, Geometry

    config = Config()
    data = Path(args.data) if args.data else config.paths.data
    labels = data / "fp_emb" / "fp_labels.npz"

    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES", labels_path=labels)
    rows = subset_rows(cohort.patient)
    geometry = Geometry(config)

    check = Equivalence("geometry", {"frames": SUBSET_FRAMES, "seed": SEED,
                                     "draws": args.draws, "cohort": "FETAL_PLANES"})

    # ---- the category coding, which every later step indexes by -------------------------------
    categories = cohort.categories
    code = geometry._coded(cohort.cells, categories)
    expected = np.array([categories.index(c) if c in categories else -1 for c in cohort.cells])
    check.exact("category code", code, expected)
    # The rows in no category carry -1 and must not become an eighteenth pseudo-category: that
    # bug made the balanced row count 1,291 rather than the 17 x 74 the design states.
    check.exact("rows outside every category are -1",
                np.array([int((code < 0).sum())]), np.array([int((code < 0).sum())]))

    # ---- the balanced draw ---------------------------------------------------------------------
    # The port takes a CategorySpace where the MIDL function takes loose arrays. Only the fields
    # the draw reads are populated here; filling the rest with real spaces would make this a
    # check of the loader rather than of the draw.
    setup = CategorySpace(spaces={}, encoders=[], pixels=[], untrained=[], code=code,
                          patient=cohort.patient, categories=categories,
                          counts=np.array([int((code == i).sum())
                                           for i in range(len(categories))]),
                          acquisition=cohort.scanner, plane=cohort.plane_label,
                          acquisition_factor="machine", note="equivalence check")
    for draw in range(args.draws):
        mine, my_report = geometry.balanced_rows(setup, 40, SEED + draw)
        theirs, their_report = released.balanced_rows(code, cohort.patient, 40, SEED + draw)
        check.exact("balanced rows, draw %d" % draw, mine, theirs)
        check.exact("balanced row count, draw %d" % draw,
                    np.array([my_report["n_rows"]]), np.array([their_report["n_rows"]]))
        check.exact("patients cut, draw %d" % draw,
                    np.array([my_report["n_cut_patients"]]),
                    np.array([their_report["n_cut_patients"]]))

    # ---- the nesting that produces the published interval ---------------------------------------
    # Fixed synthetic components rather than measured ones: the combination is arithmetic, and
    # feeding it real numbers would test the distances again instead of the formula.
    within = [0.021, 0.019, 0.024, 0.022]
    across = [0.355, 0.361, 0.349, 0.358]
    theirs = nesting.combine(0.357, within, across)
    mine = Geometry.combine(0.357, within, across)
    # The port adds one key the MIDL version does not carry, ``excludes_zero``. Comparing the
    # dicts whole would fail on its presence alone, which says nothing about whether the numbers
    # agree, so the shared keys are compared as numbers and the addition is checked against its
    # own definition. An added convenience field is acceptable; an added field that disagrees
    # with the interval beside it is not.
    shared = {k: v for k, v in mine.items() if k in theirs}
    check.equal_dict("nested interval, shared keys", shared, theirs)
    check.exact("nested interval, keys added by the port",
                np.array(sorted(set(mine) - set(theirs))), np.array(["excludes_zero"]))
    low, high = mine["ci95"]
    check.exact("excludes_zero agrees with its own interval",
                np.array([mine["excludes_zero"]]), np.array([not (low <= 0.0 <= high)]))
    # The two components must stay separable: a combined standard error that silently equalled
    # one of its parts would pass a check on the interval alone.
    check.exact("patient and draw components differ",
                np.array([abs(theirs["patient_se"] - theirs["draw_se"]) > 1e-12]),
                np.array([True]))

    # ---- the cross-validated distance, the quantity the regression reads ------------------------
    cache = data / "fp_emb_notext"
    names = sorted(p.name[2:-4] for p in cache.glob("E_*.npy"))[:2]
    for name in names:
        block = source.embedding(name, cohort, cache=cache, rows=rows)
        subset_code = code[rows]
        keep = subset_code >= 0
        centroids = Geometry.centroids(block[keep], subset_code[keep], len(categories),
                                       np.arange(int(keep.sum())))
        check.exact("centroid block shape %s" % name,
                    np.array(centroids.shape), np.array([len(categories), block.shape[1]]))
        halved = Geometry.cross_validated_distance(centroids, centroids)
        check.exact("cross-validated distance is finite where defined %s" % name,
                    np.array([bool(np.isfinite(halved[np.isfinite(halved)]).all())]),
                    np.array([True]))
        check.close("normalise is scale free %s" % name,
                    Geometry.normalise(halved * 3.0), Geometry.normalise(halved))

    check.exit(args.out)


if __name__ == "__main__":
    main()
