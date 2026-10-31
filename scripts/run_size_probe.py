#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Can a probe read the NATIVE FRAME SIZE, within one scanner? The geometry test.

Run::

    PYTHONPATH=src:scripts python scripts/run_size_probe.py \\
        --means out/<commit>/results/radial_means --sizes <native_sizes.npy> \\
        --scanner "Voluson E6" --commit <hash> --out <folder>/size_probe.json

Why within one scanner, and why this scanner. Across scanners the frame size and the machine are
the same variable -- Aloka is 640 x 392 on all 469 of its rows, Voluson S10 is 1137 x 787 on all
236 -- so a cross-scanner size probe would only restate the scanner probe. Voluson E6 is the one
cohort that carries two sizes, 959 x 661 on 1,423 frames and 961 x 663 on 433, and crucially the
two are **indistinguishable to the cue already identified**: both resize to a SAM visible extent
of (706, 1024), identical integers, so whatever separates them is finer than which token cells
survive the padding.

That makes this a discriminating test rather than a confirmatory one. Two mechanisms predict the
untrained SAM result and this separates them:

* *cell selection* -- the padded cells differ by scanner, so the bin mean is taken over a
  scanner-determined subset. Predicts near-chance here, because the surviving cells are the same.
* *edge propagation* -- SAM's global attention spreads the padding boundary into every token, so
  even an interior token carries the frame geometry. Predicts near-perfect here, because the
  boundary sits two pixels differently.

Two classes, so chance is 1/2 and the correction divides by 1/2. Patient-grouped folds, as
everywhere. The two groups are very unequal (523 patients against 114), so the balanced arm is the
one to read: an unbalanced probe can reach 0.77 raw by answering "959 x 661" every time, which is
chance-corrected 0.0 on balanced accuracy but is worth not having to explain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SIZE_CLASSES = 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--means", required=True, help="directory of <model>.npz bin means")
    ap.add_argument("--sizes", required=True, help="npy of (width, height) per shared row")
    ap.add_argument("--scanner", default="Voluson E6")
    ap.add_argument("--min-frames", type=int, default=60)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial, radial_decoding
    from representation_analysis.probes import ProbeSuite
    from representation_analysis.resampling import Resampler

    config = Config()
    config.apply_threads()
    suite = ProbeSuite(config)
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    sizes = np.load(args.sizes)
    labels = radial.bin_labels()

    out: dict = {"design": __doc__, "commit": args.commit, "scanner": args.scanner,
                 "classes": SIZE_CLASSES, "provenance": config.provenance(), "models": {}}

    for path in sorted(Path(args.means).glob("*.npz")):
        stem = path.stem
        with np.load(path, allow_pickle=True) as stored:
            means = stored["means"]
            counts = stored["counts"]
            scanner = np.array([str(s) for s in stored["scanner"]])
            patient = stored["patient"]
        mine = scanner == args.scanner
        if mine.sum() < args.min_frames:
            continue
        # The size label, restricted to this scanner and to its two majority sizes: a third size
        # present on two frames cannot carry a patient-grouped fold and would turn a clean two-
        # class question into a three-class one whose third class is noise.
        pairs = sizes[mine]
        keys = np.array(["%dx%d" % (w, h) for w, h in pairs])
        names, totals = np.unique(keys, return_counts=True)
        keep_names = names[np.argsort(-totals)][:SIZE_CLASSES]
        usable = mine.copy()
        usable[mine] = np.isin(keys, keep_names)

        per_bin = {}
        for position, label in enumerate(labels):
            present = usable & (counts[:, position] > 0)
            if present.sum() < radial_decoding.MIN_FRAMES_FOR_PROBE:
                per_bin[label] = {"measured": False, "n_frames": int(present.sum())}
                continue
            rows = means[present, position].astype(np.float64)
            size_label = np.array(["%dx%d" % (w, h) for w, h in sizes[present]])
            # Raw bin means: the reduction is refitted inside each fold by probe_with_interval,
            # on that fold's training patients only.
            block = radial_decoding.probe_with_interval(
                rows, size_label, patient[present], SIZE_CLASSES, suite, resampler)
            per_bin[label] = {"measured": True, "n_frames": int(present.sum()),
                              "size": block,
                              "per_class": {name: int((size_label == name).sum())
                                            for name in np.unique(size_label)}}
        out["models"][stem] = {"per_bin": per_bin,
                               "classes_used": [str(n) for n in keep_names]}
        values = [per_bin[l]["size"]["point"] for l in labels if per_bin[l].get("measured")]
        print("%-26s size decodability: min %.3f  median %.3f  max %.3f  over %d bins"
              % (stem, min(values), float(np.median(values)), max(values), len(values)),
              flush=True)

    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1, default=str))
    print("\nwrote %s" % target, flush=True)


if __name__ == "__main__":
    main()
