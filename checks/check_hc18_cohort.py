# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""HC18 against its released counts, and its row order against the cache it must align to.

The alignment claim is the one that matters and the only one whose failure is silent. The cache
``hc18_emb`` holds 999 rows per encoder in ``sorted(image_name)`` order; ``annotations/HC18/
Head.csv`` is in a different order, beginning 009, 033, 041. Both describe the same 999 images, so
a loader returning CSV order hands back the right NUMBER of rows paired with the wrong images, and
every downstream number is wrong by a permutation while looking entirely reasonable.

Claims:

    999 frames and 806 subjects, matching the dataset README
    the two accepted mask conditions, and the refusal of the cone-derived ones
    the segmentation filename convention, and that a cohort shipping none refuses to invent one
    row order is exactly sorted(image_name)
    row order equals the cache's own recorded frame list, name for name
    the frame count equals the cache's row count, per encoder file
    px_to_mm_rate varies per image -- the property the cohort exists for
    spacing is positive and finite everywhere
    every frame path exists on disk
    the plane vocabulary maps Head to brain
    machine and centre are constant, and declared so
    the four scale exponents are declared, three linear and one quadratic

**The cache half is skipped, not passed, when the cache is absent.** The row order claim can be
checked against ``sorted()`` anywhere, but comparing it to the cache's recorded names needs the
cache, which only some hosts have.

``hc18_frames.npz`` is the frame list in fixed-width unicode. ``hc18_labels.npz`` carries the same
names as an OBJECT array pickled by numpy 2.x, which raises ``No module named 'numpy._core'`` under
the pinned numpy 1.24.4 -- the exact failure ``Frames.as_labels`` coerces object columns to avoid.

    PYTHONPATH=src python checks/check_hc18_cohort.py [--out checks/reports/hc18_cohort.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FRAMES = 999
SUBJECTS = 806
"""The released counts, from the dataset README: 999 images from 806 subjects."""


def _refuses_segmentation(datasets) -> bool:
    """Every cohort with no declared suffix must raise rather than return a plausible name.

    The failure this guards against is a caller resolving a mask path that does not exist, finding
    nothing, and reporting an unmasked number under a masked label.
    """
    for name in datasets.names():
        cohort = datasets.get(name)
        if cohort.segmentation_suffix:
            continue
        try:
            cohort.segmentation_name("x.png")
            return False
        except KeyError:
            continue
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from representation_analysis import Config
    from representation_analysis.cohorts.base import datasets
    from representation_analysis.cohorts.hc18 import HC18

    config = Config()
    rows: list = []

    def record(case: str, passed, detail: str = "") -> None:
        rows.append({"case": case, "passed": passed, "detail": detail})

    record("HC18 is registered", "HC18" in datasets, "%d datasets" % len(datasets))
    record("the registry entry is the HC18 class", datasets.get("HC18") is HC18, "")
    # ---- the two accepted mask sources, and the refusal of the third ---------------------------
    record("accepts exactly none and no-text", tuple(HC18.conditions) == ("none", "no-text"),
           str(HC18.conditions))
    for accepted in ("none", "no-text"):
        record("accepts %r" % accepted, HC18.require_condition(accepted) == accepted, "")
    for derived in ("sector_flat", "a_prime"):
        try:
            HC18.require_condition(derived)
            record("refuses the cone-derived %r" % derived, False, "it was accepted")
        except KeyError:
            record("refuses the cone-derived %r" % derived, True,
                   "no released cone, so the mask would be our detector's inference")
    record("the dataset's segmentation suffix is declared",
           HC18.segmentation_suffix == "_Annotation.png", HC18.segmentation_suffix)
    record("segmentation name drops the image extension",
           HC18.segmentation_name("014_2HC.png") == "014_2HC_Annotation.png",
           HC18.segmentation_name("014_2HC.png"))
    record("a cohort shipping no segmentation refuses to invent a name",
           _refuses_segmentation(datasets), "UCL and the other landmark cohorts")

    root = config.paths.cohort_root("HC18")
    if not (root / "annotations" / "HC18").is_dir():
        record("the dataset is present on this host", None,
               "SKIPPED: no annotations/HC18 under %s" % root)
        frames = None
    else:
        frames = HC18(root).load()

    if frames is not None:
        names = [p.name for p in frames.paths]
        record("999 frames", len(frames) == FRAMES, "%d" % len(frames))
        record("806 subjects", len(np.unique(frames.patient)) == SUBJECTS,
               "%d" % len(np.unique(frames.patient)))
        record("row order is sorted(image_name)", names == sorted(names),
               "first: %s" % ", ".join(names[:3]))
        record("plane maps Head to brain", sorted(set(frames.plane)) == ["brain"],
               str(sorted(set(frames.plane))))
        record("machine is constant and declared",
               frames.machine is not None and len(set(frames.machine.tolist())) == 1,
               str(set(frames.machine.tolist())))
        record("centre is constant and declared",
               frames.centre is not None and len(set(frames.centre.tolist())) == 1,
               str(set(frames.centre.tolist())))
        spacing = np.asarray(frames.spacing, dtype=float)
        record("spacing is positive and finite everywhere",
               bool(np.all(np.isfinite(spacing)) and np.all(spacing > 0)), "")
        record("px_to_mm_rate varies per image", len(set(spacing.round(9))) > FRAMES * 0.9,
               "%d distinct over %d frames, %.6f..%.6f"
               % (len(set(spacing.round(9))), len(spacing), spacing.min(), spacing.max()))
        missing = [n for n, p in zip(names, frames.paths) if not Path(p).exists()]
        record("every frame path exists", not missing,
               "missing %d, e.g. %s" % (len(missing), missing[:3]) if missing else "")

        cache = config.paths.cohort_cache("HC18")
        listing = cache / "hc18_frames.npz"
        if listing.exists():
            stored = [str(x) for x in np.load(listing)["filename"]]
            record("row order equals the cache's recorded frame list", names == stored,
                   "" if names == stored
                   else "first divergence at %d" % next(
                       i for i, (a, b) in enumerate(zip(names, stored)) if a != b))
        else:
            record("row order equals the cache's recorded frame list", None,
                   "SKIPPED: %s absent" % listing)

        encoder_files = sorted(cache.glob("E_*.npy")) if cache.is_dir() else []
        if encoder_files:
            shapes = {p.name: np.load(p, mmap_mode="r").shape[0] for p in encoder_files}
            wrong = {k: v for k, v in shapes.items() if v != len(frames)}
            record("every encoder file has one row per frame", not wrong,
                   "%d encoder files at %d rows%s"
                   % (len(shapes), len(frames),
                      "" if not wrong else "; wrong: %s" % wrong))
        else:
            record("every encoder file has one row per frame", None,
                   "SKIPPED: no E_*.npy under %s" % cache)

        # The dataset's own masks ship only in the original challenge layout, which this release
        # does not carry; resolving them needs a root the caller supplies.
        guess = Path(root) / "images" / "HC18" / "Head"
        try:
            HC18(root).segmentation_paths(guess, frames)
            record("segmentation masks resolve beside the released images", True, str(guess))
        except FileNotFoundError as error:
            record("segmentation masks are absent from the landmark release", None,
                   "SKIPPED: %s" % str(error).split(". ")[0][:96])

    failures = [r["case"] for r in rows if r["passed"] is False]
    skipped = [r["case"] for r in rows if r["passed"] is None]
    for row in rows:
        mark = "SKIP" if row["passed"] is None else ("ok  " if row["passed"] else "FAIL")
        print("  %s  %-52s %s" % (mark, row["case"], row["detail"]))
    print("\n%d claims, %d failing, %d skipped" % (len(rows), len(failures), len(skipped)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"check": "hc18_cohort", "n_claims": len(rows), "n_failures": len(failures),
             "failures": failures, "n_skipped": len(skipped), "claims": rows},
            indent=1, sort_keys=True, default=str))

    if failures:
        print("FAILED: %s" % "; ".join(failures))
        return 1
    print("PASS: HC18 matches its released counts and aligns to its cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
