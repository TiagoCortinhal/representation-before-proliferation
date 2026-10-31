#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Assert where both crops of the head-only control actually land, on every placed frame.

The control's whole claim is positional: ``head_window`` holds head tissue and nothing else, and
``outside_window`` holds everything except head tissue. If either crop strays the two arms stop
being a contrast and the result means nothing, while every array still has the right shape and
every probe still returns a number. So containment is asserted per frame rather than sampled, and
on values rather than structure:

* every placed ``head_window`` lies **entirely inside** its Brain mask -- the mask's integral image
  over the crop equals the crop's area, exactly;
* every placed ``outside_window`` lies **entirely outside** the Brain mask (sum zero), **entirely
  inside** the cone (sum equal to the area) and **entirely clear** of the text mask (sum zero);
* the two crops are the same size on the annotation grid, since a size difference between the arms
  would let "how much image" explain whatever the probes find;
* the size fits in at least the promised share of masked frames, and the frames where it does not
  are counted per scanner, which is the drop the work order asks to be reported.

Four corners would not do. A square can have all four corners inside a mask and still cross a
concavity of the skull, and a caption narrower than a sampling step sits between sampled points.
The integral-image sum is the whole window, so it cannot miss either.

Also checked on the crop's journey to the native frame: ``Crop.on`` rounds proportionally onto a
frame that is not a scaled copy of the annotation grid in both axes, since Aloka's resize was
anisotropic. The crop must stay square and stay inside the frame after that rounding, which is
asserted on every frame rather than argued from the formula.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--controls", required=True, help="the out_controls directory")
    ap.add_argument("--rows", default=None,
                    help="npy of the shared row set; default is every mask-bearing row")
    ap.add_argument("--out", default="checks/reports/head_windows.json")
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.frames.controls import Controls
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames.head_masks import HeadMasks, warp_to_native
    from representation_analysis.experiments.frames.head_windows import (
        CHOSEN_SIDE, HeadWindows, integral, window_sums)

    config = Config()
    config.apply_threads()
    source = FrameSource(config)
    cohort = source.cohort("FETAL_PLANES",
                           labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    row_of_name = {Path(p).stem: i for i, p in enumerate(paths.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, _ = heads.read(row_of_name, heads.fetal_planes_csv())
    rows = heads.rows(found, scanner_of_row)["sets"]["mask_bearing"].rows
    if args.rows:
        # The arms run on the frames where BOTH windows place, so that is what is asserted on.
        rows = np.load(args.rows)

    masks = heads.masks_on_grid(found, rows)
    controls = Controls(config, args.controls)
    cones, texts = controls.grids()
    windows = HeadWindows(masks, cones, texts, side=CHOSEN_SIDE)
    crops = windows.place_all(rows)

    comparisons, failures = [], []

    def record(what, ok, detail=""):
        comparisons.append({"what": what, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(what)

    size = windows.size_report()
    print("window side %d px on the %s grid, %.4f of frame area; fits %d/%d masks"
          % (size["side"], size["grid"], size["share_of_grid_area"],
             size["frames_fitting"], size["frames_total"]), flush=True)

    inside_fail, outside_fail, cone_fail, text_fail, square_fail, bounds_fail = 0, 0, 0, 0, 0, 0
    dropped = {"head_window": collections.Counter(), "outside_window": collections.Counter()}
    sides = set()

    for row in rows.tolist():
        machine = scanner_of_row[row]
        head, outside = crops["head_window"][row], crops["outside_window"][row]
        mask = masks[row]
        table = integral(mask)
        sides.add(head.side)
        sides.add(outside.side)

        if not head.placed:
            dropped["head_window"][machine] += 1
        else:
            got = window_sums(table, np.array([head.top]), np.array([head.left]), head.side)[0]
            if got != head.side * head.side:
                inside_fail += 1

        if not outside.placed:
            dropped["outside_window"][machine] += 1
        else:
            box = (np.array([outside.top]), np.array([outside.left]), outside.side)
            if window_sums(table, *box)[0] != 0:
                outside_fail += 1
            cone = integral(windows._mask_on_grid(cones, row))
            text = integral(windows._mask_on_grid(texts, row))
            if window_sums(cone, *box)[0] != outside.side * outside.side:
                cone_fail += 1
            if window_sums(text, *box)[0] != 0:
                text_fail += 1

        # The crop as the extraction will actually take it, on the native frame.
        native = found[Path(paths[row]).stem].native
        if native is not None:
            width, height = native
            for crop in (head, outside):
                if not crop.placed:
                    continue
                left, top, right, bottom = crop.on(height, width)
                if (right - left) != (bottom - top):
                    square_fail += 1
                if left < 0 or top < 0 or right > width or bottom > height:
                    bounds_fail += 1

    record("every placed head_window lies entirely inside its Brain mask", inside_fail == 0,
           "%d violations" % inside_fail)
    record("every placed outside_window lies entirely outside the Brain mask", outside_fail == 0,
           "%d violations" % outside_fail)
    record("every placed outside_window lies entirely inside the cone", cone_fail == 0,
           "%d violations" % cone_fail)
    record("every placed outside_window is clear of the text mask", text_fail == 0,
           "%d violations" % text_fail)
    record("both crops are the same size on the annotation grid", len(sides) == 1,
           "sides seen: %s" % sorted(sides))
    record("every crop stays square on its native frame", square_fail == 0,
           "%d violations" % square_fail)
    record("every crop stays inside its native frame", bounds_fail == 0,
           "%d violations" % bounds_fail)
    fitting = size["frames_fitting"] / max(size["frames_total"], 1)
    record("the size fits at least 95%% of the rows checked", fitting >= 0.95,
           "%.4f fit" % fitting)
    # On the shared row set this is the statement that the size and the row set agree: a frame is
    # in that set precisely because both windows place at this side, so a single drop here means
    # the two were derived from different sizes and the arms would not be one population.
    total_dropped = sum(dropped["head_window"].values()) + sum(dropped["outside_window"].values())
    record("every row checked carries BOTH windows", total_dropped == 0,
           "%d head, %d outside unplaced"
           % (sum(dropped["head_window"].values()), sum(dropped["outside_window"].values())))

    for what in comparisons:
        print("  %-4s %-62s %s" % ("ok" if what["ok"] else "FAIL", what["what"], what["detail"]),
              flush=True)
    print("\n  dropped head_window per scanner:   %s" % dict(dropped["head_window"]), flush=True)
    print("  dropped outside_window per scanner: %s" % dict(dropped["outside_window"]), flush=True)

    report = {"design": __doc__, "stamp": stamp(), "provenance": config.provenance(),
              "size": size,
              "n_rows": int(rows.size),
              "dropped": {k: dict(v) for k, v in dropped.items()},
              "n_comparisons": len(comparisons), "n_failed": len(failures),
              "comparisons": comparisons}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\n  %d comparisons, %d failed -> %s"
          % (len(comparisons), len(failures), "PASS" if not failures else "FAIL"), flush=True)
    print("  wrote %s" % out, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
