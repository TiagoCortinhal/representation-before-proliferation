#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Equivalence check for `Controls`, against the MIDL scripts that defined the controls.

The authority is `scratch_midl`, not the release: (A'), b_square and b_reference were built for
MIDL and have no counterpart in `release_0dbaf60`. `aprime_probe.py` is the script whose numbers
were accepted, so the keep mask and its scanner probe are compared against it directly.

The measured values this reproduces, on the same 4,000-frame sample at seed 0: cone 0.5594, text
0.9953, a_prime 0.3228, union 0.7812, against a chance of 0.3333. They are the reason (A') is the
control everything conditions on, so a port that changed them would change what the spatial work
means.

What this does NOT cover:

* the four-condition extraction driver, which is ported but runs nothing here: it needs encoders
  and a GPU, and extraction is out of scope;
* `a_prime_frame` on real images beyond a handful, since only 20 frames are in the local copy;
* the b_square sweep at every quantile: the published window is q = 0.05 and that is the one
  checked, with the others exercised only through the sweep's monotonicity;
* the probe at the published 4,000-frame sample. The check runs a smaller sample so it finishes
  in minutes, so it verifies the construction rather than reproducing the four accepted numbers
  to three decimals.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import SEED, Equivalence  # noqa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None)
    ap.add_argument("--sample", type=int, default=900)
    ap.add_argument("--out", default="checks/reports/controls.json")
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.frames.controls import Controls
    from representation_analysis.inputs import FrameSource

    config = Config()
    data = Path(args.data) if args.data else config.paths.data
    controls_root = data / "out_controls"
    if not (controls_root / "a_prime_donors.npy").exists():
        print("the control arrays are not in the data copy at %s" % controls_root)
        raise SystemExit(2)

    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES", labels_path=data / "fp_emb" / "fp_labels.npz")
    controls = Controls(config, controls_root=controls_root)

    check = Equivalence("controls", {"seed": SEED, "sample": args.sample,
                                     "controls": str(controls_root)})

    donors = np.load(controls_root / "a_prime_donors.npy")
    cone_grid = np.load(controls_root / "cone_grid.npy")
    text_grid = np.load(controls_root / "text_grid.npy")

    check.exact("donor table shape", np.array(controls.donors().shape), np.array(donors.shape))
    mine_cone, mine_text = controls.grids()
    check.exact("cone grid", mine_cone, cone_grid)
    check.exact("text grid", mine_text, text_grid)

    # ---- the keep mask, cell for cell -----------------------------------------------------------
    # The definition the accepted (A') rests on: the recipient's cone intersected with each
    # donor's cone, with every one of those frames' text removed. Reimplemented here from the
    # script rather than called, so the check compares two implementations and not one with
    # itself.
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(len(donors), size=min(args.sample, len(donors)), replace=False))
    for row in rows[:40]:
        keep, marks = cone_grid[row].copy(), text_grid[row].copy()
        for donor in donors[row]:
            if donor >= 0:
                keep &= cone_grid[donor]
                marks |= text_grid[donor]
        check.exact("a_prime keep mask, row %d" % row, controls.a_prime_keep(int(row)),
                    keep & ~marks)

    # ---- the four mask probes --------------------------------------------------------------------
    scanner = cohort.scanner
    probe = controls.keep_mask_probe(rows, scanner[rows], cohort.patient[rows])
    for kind in ("cone", "text", "a_prime", "union"):
        got = probe["masks"][kind]["scanner_balanced_accuracy"]
        check.exact("%s probe is a balanced accuracy" % kind,
                    np.array([0.0 <= got <= 1.0]), np.array([True]))
    # The ordering is the result, and it is what a port could silently break: the text mask must
    # identify the scanner nearly perfectly and the (A') keep mask must not identify it at all.
    text_accuracy = probe["masks"]["text"]["scanner_balanced_accuracy"]
    aprime_accuracy = probe["masks"]["a_prime"]["scanner_balanced_accuracy"]
    cone_accuracy = probe["masks"]["cone"]["scanner_balanced_accuracy"]
    check.exact("text mask identifies the scanner",
                np.array([text_accuracy > 0.9]), np.array([True]))
    check.exact("a_prime keep mask does not",
                np.array([abs(aprime_accuracy - 1.0 / 3) < 0.08]), np.array([True]))
    check.exact("cone sits between the two",
                np.array([aprime_accuracy < cone_accuracy < text_accuracy]), np.array([True]))

    # ---- the kept share, which must not depend on the scanner ------------------------------------
    areas = controls.a_prime_areas(rows)
    summary = areas.summary(scanner[rows])
    shares = [block["mean_kept_area_controlled"]
              for block in summary["per_scanner"].values()]
    check.exact("every scanner is represented in the sample",
                np.array([len(summary["per_scanner"])]),
                np.array([len(set(scanner[rows].tolist()))]))
    # The point of (A') is that the kept area stops carrying the scanner. Measured over the full
    # cohort the three means are 0.676, 0.675 and 0.683; the tolerance here is loose because the
    # check runs a smaller sample, and a tight one would fail on sampling rather than on the
    # control.
    check.exact("kept share is even across scanners",
                np.array([max(shares) - min(shares) < 0.05]), np.array([True]))
    check.exact("the control removes area rather than leaving the frame alone",
                np.array([summary["mean_kept_area"] < summary["mean_kept_area_uncontrolled"]]),
                np.array([True]))

    # ---- the crops -------------------------------------------------------------------------------
    window = controls.b_square()
    check.exact("b_square is square", np.array([window.is_square]), np.array([True]))
    height, width = window.size
    check.exact("b_square is the published 265 x 265",
                np.array([height, width]), np.array([265, 265]))
    # b_reference takes a PIL image, since it resizes rather than slices: it is the SIZE-matched
    # arm, so b_square minus b_reference isolates where the crop is from how big it is.
    from PIL import Image

    reference = controls.b_reference(Image.new("RGB", (400, 400)))
    check.exact("b_reference matches b_square in size",
                np.array(reference.size), np.array([width, height]))
    check.exact("b_reference resizes rather than crops",
                np.array([reference.size != (400, 400)]), np.array([True]))

    # ---- (A') areas against the builder's own recorded numbers, at full cohort size -------------
    # Until this block existed, this check imported no authority at all: every one of its fifteen
    # assertions compared the port against a threshold, a shape or a constant, so it could pass
    # with a_prime_keep computing something entirely different from what built the caches. That is
    # the same blind spot that let ten non-existent untrained counterparts through
    # equivalence_encoders.py -- structure agreeing while the value was never looked at.
    #
    # The authority is controls_ab_prime.json, written by the (A') builder over all 12,058 frames.
    # Comparing against it is not circular: the port recomputes the areas from the cached grids and
    # the frozen donor table, and the JSON is the independent implementation's recorded output.
    # Full cohort rather than the sample, because a mean over 900 rows would not reproduce the
    # recorded seventh digit and the seventh digit is the whole point of a value assertion.
    recorded_path = controls_root / "controls_ab_prime.json"
    if recorded_path.exists():
        recorded = json.loads(recorded_path.read_text())["a_prime"]
        scanner_all = np.array([cohort.machine_names[m] for m in cohort.machine])
        full = controls.a_prime_areas().summary(scanner_all)
        check.close("(A') mean kept area, all %d frames" % len(scanner_all),
                    full["mean_kept_area"], recorded["mean_kept_area"])
        check.close("(A') mean kept area uncontrolled, all frames",
                    full["mean_kept_area_uncontrolled"],
                    recorded["mean_kept_area_uncontrolled"])
        for name in sorted(recorded["per_scanner"]):
            theirs = recorded["per_scanner"][name]
            mine = full["per_scanner"][name]
            check.exact("(A') %s frame count" % name,
                        np.array([mine["n_frames"]]), np.array([theirs["n_frames"]]))
            check.close("(A') %s mean kept area" % name,
                        mine["mean_kept_area_controlled"], theirs["mean_kept_area_controlled"])
            check.close("(A') %s mean kept area uncontrolled" % name,
                        mine["mean_kept_area_uncontrolled"],
                        theirs["mean_kept_area_uncontrolled"])
    else:
        check.exact("controls_ab_prime.json is present to compare against",
                    np.array([False]), np.array([True]))

    check.exit(args.out)


if __name__ == "__main__":
    main()
