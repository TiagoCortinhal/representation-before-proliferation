#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Pin the head-mask row sets and the warp geometry to the numbers they were reviewed at.

``experiments.head_masks`` cannot have an equivalence check against the implementation it was
ported from: it changes the row set on purpose, from image-present to mask-bearing, so a
comparison with ``block_m/m1_mapping.py`` would have to fail on exactly the thing the port fixes.
Its own entry in ``verification_state`` therefore names a different condition -- that it runs
against the annotations and reproduces both counts -- and this is that condition, written down so
it can be rerun rather than remembered.

What is asserted, and why each one is here rather than left to a reader:

* **both row sets, per scanner.** 2,677 mask-bearing against 2,717 image-present. The difference
  is the 40 frames annotated in a ``Trans-*`` export without ever receiving a Brain polygon, and
  it is checked per scanner because the split is lopsided: Aloka carries 35 of the 40, which is
  6.7 per cent of its masked frames, in the arm that is already weakest;
* **no decode failures and one declared grid.** All 2,833 annotations declare 959 x 661. A second
  grid appearing would make a single resize transform wrong for part of the data, silently;
* **the identity case.** Voluson E6's native size is the annotation grid, so its resize scale is
  1.0 and its millimetre circumference must not move between the two grids. If that ratio drifts
  from 1, the warp is wrong for the one machine where it is supposed to do nothing, and every
  other machine's number is then unsafe;
* **Aloka's anisotropy.** 1.125, the figure the source dataset's own resize implies. This is the
  number that makes one scalar millimetre figure insufficient for Aloka, and it is quoted in the
  Methods, so it is pinned rather than recomputed each time it is cited.

The warp's geometric correctness is NOT asserted here, because it cannot be: ``warp_to_native``
indexes rows and columns independently, so a transposed or axis-swapped native size yields a
plausible area, ellipse and anisotropy and would pass every assertion in this file. That check is
``scripts/run_head_overlays.py``, which draws the warped boundary on the native frame and is
reviewed by looking at it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import stamp  # noqa: E402

EXPECTED = {
    "mask_bearing": {"total": 2677,
                     "by_scanner": {"Aloka": 490, "Voluson E6": 1945, "Voluson S10": 242}},
    "image_present": {"total": 2717,
                      "by_scanner": {"Aloka": 525, "Voluson E6": 1949, "Voluson S10": 243}},
    "maskless": {"total": 40,
                 "by_scanner": {"Aloka": 35, "Voluson E6": 4, "Voluson S10": 1},
                 "by_sub_plane": {"Trans-thalamic": 8, "Trans-cerebellum": 3,
                                  "Trans-ventricular": 29}},
    "images_in_exports": 2833,
    "with_brain_mask": 2793,
    "identity_case_machines": ["Voluson E6"],
    "aloka_anisotropy": 1.1253,
    "identity_case_mm_ratio_tolerance": 0.005,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", default="checks/reports/head_masks.json")
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.inputs import FrameSource
    from representation_analysis.experiments.frames.head_masks import HeadMasks

    config = Config()
    config.apply_threads()
    cohort = FrameSource(config).cohort(
        "FETAL_PLANES", labels_path=config.paths.data / "fp_emb" / "fp_labels.npz")
    cache = config.paths.cohort_cache("FETAL_PLANES")
    with np.load(cache / "frames.npz", allow_pickle=True) as stored:
        paths = np.array([str(p) for p in stored["path"]])[cohort.keep]
    row_of_name = {Path(p).stem: i for i, p in enumerate(paths.tolist())}
    scanner_of_row = np.array([cohort.machine_names[m] for m in cohort.machine])

    heads = HeadMasks(config, args.annotations)
    found, annotations = heads.read(row_of_name, heads.fetal_planes_csv())
    rows = heads.rows(found, scanner_of_row)
    geometry = heads.geometry(found)

    comparisons = []

    def compare(label, got, want, tolerance=0.0):
        ok = (abs(got - want) <= tolerance) if isinstance(want, (int, float)) else (got == want)
        comparisons.append({"what": label, "got": got, "want": want, "ok": bool(ok)})
        print("  %-4s %-46s got=%s want=%s" % ("ok" if ok else "FAIL", label, got, want),
              flush=True)

    for definition in ("mask_bearing", "image_present"):
        want = EXPECTED[definition]
        compare("%s rows" % definition, int(rows[definition]["n"]), want["total"])
        compare("%s by scanner" % definition, dict(rows[definition]["by_scanner"]),
                want["by_scanner"])

    maskless = rows["maskless_rows_in_image_present"]
    compare("maskless rows in image_present", int(maskless["n"]), EXPECTED["maskless"]["total"])
    compare("maskless by scanner", dict(maskless["by_scanner"]),
            EXPECTED["maskless"]["by_scanner"])
    compare("maskless by sub-plane", dict(annotations["without_brain_mask_by_sub_plane"]),
            EXPECTED["maskless"]["by_sub_plane"])
    compare("images in exports", int(annotations["images_in_exports"]),
            EXPECTED["images_in_exports"])
    compare("images with a Brain mask", int(annotations["with_brain_mask"]),
            EXPECTED["with_brain_mask"])
    compare("decode failures", len(annotations["decode_failures"]), 0)
    compare("declared annotation grids", sorted(annotations["declared_image_grids"]),
            ["(959, 661)"])
    compare("identity-case machines", list(geometry["identity_case_machines"]),
            EXPECTED["identity_case_machines"])

    aloka = geometry["per_machine"]["Aloka"]
    compare("Aloka anisotropy x/y", round(float(aloka["anisotropy_x_over_y"]), 4),
            EXPECTED["aloka_anisotropy"], tolerance=5e-4)

    e6 = geometry["per_machine"]["Voluson E6"]
    ratio = (e6["circumference_mm_on_native_grid_median"]
             / e6["circumference_mm_on_annotation_grid_median"])
    compare("identity case mm ratio (native/annotation)", round(float(ratio), 4), 1.0,
            tolerance=EXPECTED["identity_case_mm_ratio_tolerance"])

    failures = [c for c in comparisons if not c["ok"]]
    report = {"design": __doc__, "stamp": stamp(), "expected": EXPECTED,
              "provenance": config.provenance(),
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
