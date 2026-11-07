#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""Does AE2 stay above every panel encoder across the width the crossing cannot pin down?

The majority crossing moved 37 -> 38 on the cache swap, and the curve is nearly flat where it meets
the threshold -- sharedness falls about 0.006 per direction there, so a 1% change in one eigenvalue
moves the reported width by one. A main claim rests on inside-share computed at that width, so the
claim has to be shown to survive the uncertainty rather than to sit at one point inside it.

Widths 34, 36, 38, 40 and 42 span it generously. At each: AE2's inside-share against the basis built
from all sixteen encoders, and every panel encoder's inside-share against the LEAVE-ONE-OUT basis
built from the other fifteen. The leave-one-out is not a refinement -- an encoder's share of a basis
it helped build is inflated by its own contribution, and AE2 never contributed to any basis here, so
comparing AE2's share against panel encoders' self-inclusive shares would be the comparison rigged
in AE2's favour.

**The width is DERIVED, never hard-coded.** The crossing is recomputed from the spectrum in this
run and printed; swapping the constant 37 for the constant 38 would recreate the same fault at the
next cache change, which is the silent-default class already in the ledger.

**Pre-registered: if AE2's ordering flips anywhere in 34-42, that is reported immediately as a
problem with the claim, not with the figure.**
"""

from __future__ import annotations

import gc
import argparse
import json
from pathlib import Path

import numpy as np

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
VIEW_WIDTH = 150
WIDTHS = (34, 36, 38, 40, 42)


def inside_share(view: np.ndarray, basis: np.ndarray) -> float:
    centred = view - view.mean(0, keepdims=True)
    total = float(np.sum(centred ** 2))
    if total <= 0:
        return float("nan")
    return float(np.sum((basis.T @ centred) ** 2) / total)


def basis_from(views: list, width: int) -> np.ndarray:
    block = np.concatenate(views, axis=1)
    centred = block - block.mean(0, keepdims=True)
    left, _, _ = np.linalg.svd(centred, full_matrices=False)
    del block, centred
    return np.ascontiguousarray(left[:, :width])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="0 means ALL 12,058 analysis rows, which is the canonical cohort "
                         "for a panel-only quantity. The old default of 4878 is what made "
                         "this sweep report a crossing of 42 against gcca_spectrum's 38: "
                         "same cache, same convention, different cohort.")
    ap.add_argument("--pooling", choices=("native", "mean"), default="native",
                    help="NATIVE is canonical -- CLS for the ViT families, attention pooling for "
                         "CLIP, GAP for the convnets. It is what each model emits and what the "
                         "panel's headline numbers use. MEAN pools the patch grid, which is a "
                         "DIFFERENT OBJECT rather than a smoothing of the same one: the CLS token "
                         "is not in that grid. The first run of this sweep used mean-pooled bases "
                         "and so checked AE2's ordering at the right widths against the wrong "
                         "bases.")
    ap.add_argument("--cache", default="", help="E_*.npy directory, required for native")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.space import ReleaseSpace
    from dense_mask_probe import pool_feature_grid

    config = Config()
    config.apply_threads()
    builder = ReleaseSpace(config, width=VIEW_WIDTH, prescale="standardise")
    source = FrameSource(config, condition="no-text")
    cohort = source.cohort("FETAL_PLANES", labels_path=Path(args.labels))
    keep = np.asarray(cohort.keep)
    # A plain [:args.max_rows] would slice to EMPTY when max-rows is 0, which is why the
    # sentinel is handled rather than passed through.
    rows = (np.arange(int(keep.sum())) if not args.max_rows
            else np.arange(int(keep.sum()))[:args.max_rows])

    views = {}
    for name in PANEL:
        if args.pooling == "native":
            if not args.cache:
                raise SystemExit("REFUSING: --pooling native needs --cache, and defaulting to "
                                 "mean-pooled would silently answer a different question")
            block = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep][rows]
            views[name] = builder.build(name, block.astype(np.float64)).unwhitened
            del block
        else:
            block = np.load(Path(args.dense) / ("%s_final.npy" % name), mmap_mode="r")
            chunk = np.asarray(block[rows], dtype=np.float32)
            del block
            pooled = pool_feature_grid(chunk, 1, 1).reshape(len(rows), -1).astype(np.float64)
            del chunk
            views[name] = builder.build(name, pooled).unwhitened
            del pooled
        gc.collect()
    print("pooling convention: %s" % args.pooling.upper(), flush=True)
    ae2 = builder.build("AE2", np.load(Path(args.ladder) / "E_AE2.npy")[rows]
                        .astype(np.float64)).unwhitened
    print("%d rows, %d encoders, AE2 width %d" % (len(rows), len(views), ae2.shape[1]),
          flush=True)

    # ---- the crossing, DERIVED here and printed ----
    block = np.concatenate([views[n] for n in PANEL], axis=1)
    centred = block - block.mean(0, keepdims=True)
    left, singular, _ = np.linalg.svd(centred, full_matrices=False)
    bases = []
    for name in PANEL:
        view = views[name]
        c = view - view.mean(0, keepdims=True)
        u, s, _ = np.linalg.svd(c, full_matrices=False)
        bases.append(u[:, s > s[0] * 1e-8])
    stacked = np.concatenate(bases, axis=1)
    eigen = np.clip(np.linalg.eigvalsh(stacked.T @ stacked)[::-1], 0.0, None)
    sharedness = eigen / len(PANEL)
    crossing = int(np.argmax(sharedness < 0.5)) if (sharedness < 0.5).any() else len(sharedness)
    del block, centred, left, bases, stacked
    gc.collect()
    print("DERIVED majority crossing = %d (sharedness at %d,%d,%d = %.4f, %.4f, %.4f)"
          % (crossing, crossing - 1, crossing, crossing + 1,
             sharedness[crossing - 2], sharedness[crossing - 1], sharedness[crossing]),
          flush=True)

    record = {"design": __doc__, "n_rows": int(len(rows)),
              "derived_crossing": crossing,
              "sharedness_near_crossing": {str(i + 1): float(sharedness[i])
                                           for i in range(crossing - 4, crossing + 3)
                                           if 0 <= i < len(sharedness)},
              "widths": list(WIDTHS), "by_width": {}}

    print("\n%-7s %10s %12s %12s %10s %s"
          % ("width", "AE2", "panel max", "panel median", "margin", "AE2 above all 16?"))
    for width in WIDTHS:
        full_basis = basis_from([views[n] for n in PANEL], width)
        ae2_share = inside_share(ae2, full_basis)
        del full_basis
        gc.collect()
        panel = {}
        for name in PANEL:
            others = [views[o] for o in PANEL if o != name]
            loo = basis_from(others, width)
            panel[name] = inside_share(views[name], loo)
            del loo
            gc.collect()
        values = np.array([panel[n] for n in PANEL])
        above_all = bool(ae2_share > values.max())
        record["by_width"][str(width)] = {
            "ae2_inside_share": ae2_share,
            "panel_leave_one_out": panel,
            "panel_max": float(values.max()),
            "panel_max_encoder": PANEL[int(np.argmax(values))],
            "panel_median": float(np.median(values)),
            "panel_min": float(values.min()),
            "margin_over_panel_max": float(ae2_share - values.max()),
            "ae2_above_every_encoder": above_all}
        print("%-7d %10.4f %12.4f %12.4f %10.4f %s  (max: %s)"
              % (width, ae2_share, values.max(), np.median(values),
                 ae2_share - values.max(), "YES" if above_all else "*** NO ***",
                 PANEL[int(np.argmax(values))]), flush=True)

    holds = all(record["by_width"][str(w)]["ae2_above_every_encoder"] for w in WIDTHS)
    margins = [record["by_width"][str(w)]["margin_over_panel_max"] for w in WIDTHS]
    record["ordering_holds_throughout"] = holds
    record["smallest_margin"] = float(min(margins))
    record["verdict"] = (
        "AE2 stays above every panel encoder at all of %s; the smallest margin over the strongest "
        "panel encoder is %.4f. The width question is CLOSED: the claim does not depend on where "
        "the crossing falls inside its uncertainty."
        % (list(WIDTHS), min(margins)) if holds else
        "ORDERING FLIPS at width %s. This is a problem with the CLAIM, not with the figure, and "
        "needs reporting immediately."
        % [w for w in WIDTHS if not record["by_width"][str(w)]["ae2_above_every_encoder"]])
    print("\n  VERDICT: %s" % record["verdict"])

    record["provenance"] = config.provenance()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1, default=str))
    print("\nwrote %s" % args.out)
    print("WIDTH_SWEEP_DONE")


if __name__ == "__main__":
    main()
