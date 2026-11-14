# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>
"""E21: a PIXEL REFERENCE, and the four agreement measures between it and each of the 16 encoders.

Signed off 5 November 2026, order 3. The question it answers: how much of the measured
between-encoder agreement is already present in the raw image at the same resolution? A pixel
representation is not a model, so it carries no training, no architecture and no objective -- it
is the stimulus set itself, expressed in the same analysis space as everything else.

Construction, each step matching what the encoders receive:
  - the SAME preprocessing as the encoders' inputs, including the text inpainting: the frames pass
    through the cohort's masking transform under the `no-text` condition, via the library's
    pixel_matrices, which is the one implementation of that step in the pass;
  - greyscale, bilinear resize to 64 x 64, flattened to 4,096 features;
  - through ReleaseSpace like every other view: standardised, then the frozen 150 principal
    components, unwhitened;
  - the row set comes from frame_lists, the single interface, so the pixel rows are the encoder
    rows in the same order.

IT IS A REFERENCE ROW, NEVER A SEVENTEENTH ENCODER. Nothing here enters a panel mean, a pair
count, an encoder bootstrap over the panel, or any 16x16 matrix. The output records that with
`reference_row_only` and a pair count of 16, not 136.

Measures come from the same implementations E2 uses: cka_fast for debiased CKA, the vendored
AlignmentMetrics for mutual k-NN and CKNNA, and procrustes_calibrated's nuclear-norm Procrustes.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

import cka_fast
import frame_lists
import frozen

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")

SIDE = 64
"""Pixel side. 64 x 64 greyscale gives 4,096 features, above the 150 components taken from them."""


def reference_interval(values, names, draws: int, seed: int = 0) -> dict:
    """Bootstrap over the SIXTEEN ENCODERS of a reference row.

    Not frozen.encoder_bootstrap: that resamples encoder labels to form PAIRS, and a reference row
    has one value per encoder rather than one per pair. Here the sixteen values are resampled
    directly, which is the matching unit for "how much would this row move with another panel".
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return {"interval": [None, None], "unit": "bootstrap over the 16 encoders",
                "draws": int(draws), "n_finite": int(finite.size),
                "reason": "fewer than two finite values"}
    rng = np.random.default_rng(seed)
    means = np.array([float(np.mean(rng.choice(finite, size=finite.size, replace=True)))
                      for _ in range(int(draws))])
    return {"interval": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "unit": "bootstrap over the 16 encoders, one value each, NOT over pairs",
            "draws": int(draws), "n_finite": int(finite.size)}



def _l2t(x, normalise):
    """L2-normalise a torch tensor row-wise when normalise == 'l2'."""
    if normalise != "l2":
        return x
    import torch
    return torch.nn.functional.normalize(x.float(), p=2, dim=1)

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--frame-list", required=True,
                    help="npz from frame_lists.py: the ONLY way the frame set enters")
    ap.add_argument("--cache", required=True, help="encoder cache directory holding E_<name>.npy")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--frame-cache", required=True,
                    help="where the 64x64 pixel pass is cached, so a rerun does not redo it")
    ap.add_argument("--k", type=int, default=0,
                    help="pin the neighbourhood k for BOTH measures (the k=5 cross-cohort arm). "
                         "0 keeps the frozen n-derived k. Recorded in the stamp.")
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="L2-normalise before mutual_knn/cknna (decision A); none reproduces v1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")
    frozen.sanction(args)

    from representation_analysis.config import Config
    from representation_analysis.data import FrameSource
    from representation_analysis.experiments.detector_masks import masking_transform
    from representation_analysis.space import ReleaseSpace

    from representation_analysis.pixels import detector_transform, pixel_matrices
    from procrustes_calibrated import procrustes_similarity
    from reference_metrics import AlignmentMetrics

    components = int(frozen.axis("analysis_space", "components"))
    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    spec, paths, rows, patient, plane = frame_lists.read(args.frame_list)
    n_rows = len(paths)
    # The cohort comes from the frame list's own record, so the frames, the mask store and the
    # frame index cannot disagree. Omitting it would open the FETAL PLANES index for every cohort.
    cohort_name = frozen.cohort_of(args.frame_list)
    print("cohort record: %s" % cohort_name, flush=True)
    print("COHORT %s | %d frames | %d patients" % (args.cohort, n_rows,
                                                   len(np.unique(patient))), flush=True)

    hood = frozen.neighbourhood(n_rows, "mutual_knn")
    hood_cknna = frozen.neighbourhood(n_rows, "cknna")
    k_override = None
    if args.k:
        k_override = {"requested_k": int(args.k),
                      "frozen_k": int(hood["k"]) if hood["k"] else None,
                      "frozen_k_cknna": int(hood_cknna["k"]) if hood_cknna["k"] else None,
                      "method": "k pinned by --k for both measures (the k=5 cross-cohort arm); "
                                "chance recomputed as k/(n-1); the frozen neighbourhood is recorded"}
        hood = dict(hood); hood["k"] = int(args.k); hood["chance"] = float(args.k) / float(n_rows - 1)
        hood_cknna = dict(hood_cknna); hood_cknna["k"] = int(args.k)
        hood_cknna["chance"] = float(args.k) / float(n_rows - 1)
    print("k %s (%s) chance %s | cknna k %s (%s)"
          % (hood["k"], hood["category"], hood["chance"], hood_cknna["k"],
             hood_cknna["category"]), flush=True)

    # ---- the pixel view: same masking transform the encoders saw, then greyscale 64x64
    store = source.masks(Path(args.masks), cohort_name)
    index_of = source.frame_index(args.listing, cohort_name)
    # pixel_matrices converts to greyscale first and hands prepare a greyscale ARRAY, so the
    # matched callable is pixels.detector_transform, not masking_transform, which takes a PIL RGB
    # image. The library documents detector_transform as matching masking_transform's filling.
    prepare = detector_transform(store, index_of, "no-text")
    flat = pixel_matrices([str(p) for p in paths], [SIDE], prepare=prepare)[SIDE]
    print("pixel matrix %s from the library's pixel_matrices" % (flat.shape,), flush=True)
    pixel_view = builder.build("pixels", flat).unwhitened
    print("pixel view %s" % (pixel_view.shape,), flush=True)

    def measures(left, right, k, k_cknna):
        import torch
        a = torch.from_numpy(np.ascontiguousarray(left))
        b = torch.from_numpy(np.ascontiguousarray(right))
        na, nb = _l2t(a, args.normalise), _l2t(b, args.normalise)
        out = {"debiased_cka": float(cka_fast.debiased_cka_features(left, right)),
               "procrustes": float(procrustes_similarity(left, right))}
        out["mutual_knn"] = (float(AlignmentMetrics.mutual_knn(na, nb, topk=k))
                             if k else None)
        # The frozen rule: never clamp k. Below CKNNA's minimum the measure is NOT ESTIMABLE.
        out["cknna"] = (float("nan")
                        if int(k_cknna) < int(frozen.K_MIN.get("cknna", 2))
                        else float(AlignmentMetrics.cknna(na, nb, topk=k_cknna))
                        if k_cknna else None)
        return out

    per_encoder, failures = {}, []
    for name in PANEL:
        path = Path(args.cache) / ("E_%s.npy" % name)
        if not path.exists():
            failures.append("%s: no cache at %s" % (name, path))
            continue
        raw = np.load(path)
        if len(raw) != n_rows:
            raw = raw[np.asarray(rows, dtype=int)]
        if len(raw) != n_rows:
            failures.append("%s: %d rows against %d in the frame list" % (name, len(raw), n_rows))
            continue
        view = builder.build(name, raw).unwhitened
        per_encoder[name] = measures(pixel_view, view, hood["k"], hood_cknna["k"])
        print("  %-14s cka %.6f  procrustes %.6f  mknn %s  cknna %s"
              % (name, per_encoder[name]["debiased_cka"], per_encoder[name]["procrustes"],
                 per_encoder[name]["mutual_knn"], per_encoder[name]["cknna"]), flush=True)

    draws = int(frozen.axis("intervals", "encoder_bootstrap_draws"))
    summary = {}
    for measure in ("debiased_cka", "procrustes", "mutual_knn", "cknna"):
        values = [per_encoder[name][measure] for name in per_encoder
                  if per_encoder[name][measure] is not None]
        summary[measure] = {
            "mean_over_encoders": float(np.mean(values)) if values else None,
            # a RANGE over the 16 per-encoder values, not a bound on the mean. The bootstrap
            # interval below is the only interval here.
            "range_min": float(np.min(values)) if values else None,
            "range_max": float(np.max(values)) if values else None,
            "range_over_encoders": [float(np.min(values)), float(np.max(values))] if values
            else None,
            "n_encoders": len(values),
            "interval": reference_interval(values, list(per_encoder), draws),
            "chance": (hood["chance"] if measure == "mutual_knn"
                       else hood_cknna["chance"] if measure == "cknna" else None),
        }
        if values:
            print("%-14s mean %.6f over %d encoders, range [%.6f, %.6f], chance %s"
                  % (measure, summary[measure]["mean_over_encoders"], len(values),
                     summary[measure]["range_min"], summary[measure]["range_max"],
                     summary[measure]["chance"]), flush=True)

    record = {
        "reference_row_only": True,
        "enters_panel_mean": False,
        "enters_pair_counts": False,
        "enters_encoder_bootstrap_over_panel": False,
        "enters_any_16x16_matrix": False,
        "n_values_in_this_row": len(per_encoder),
        "n_pairs": None,
        "pixel_construction": {
            "side": SIDE, "features_before_space": SIDE * SIDE, "colour": "greyscale",
            "resize": "bilinear", "implementation": "representation_analysis.pixels."
                                                    "pixel_matrices",
            "value_scale": "divided by 255.0 by the library",
            "prepare_callable": "representation_analysis.pixels.detector_transform, which fills "
                                "detector-excluded pixels with the mean of the kept pixels and "
                                "matches embed_masked.masking_transform",
            "cohort_record": cohort_name,
            "preprocessing": "the cohort mask store and frame index for this cohort, under the "
                             "no-text condition, i.e. the same inpainted input the encoders "
                             "receive",
            "space": "standardise -> %d components -> unwhitened, through ReleaseSpace"
                     % components,
        },
        "n_rows": n_rows, "n_patients": int(len(np.unique(patient))),
        "neighbourhood": hood, "neighbourhood_cknna": hood_cknna,
        "per_encoder": per_encoder, "summary": summary,
        "failures": failures,
        # keyed by `measure` with the path under `source`, so the long text sits under a key
        # that describes the method rather than under the measure's own name
        "measure_sources": [
            {"measure": "debiased_cka", "source": "cka_fast.debiased_cka_features"},
            {"measure": "procrustes", "source": "procrustes_calibrated.procrustes_similarity"},
            {"measure": "mutual_knn", "source": "reference_metrics.AlignmentMetrics.mutual_knn"},
            {"measure": "cknna", "source": "reference_metrics.AlignmentMetrics.cknna"},
        ],
    }
    if k_override is not None:
        record["k_override"] = k_override
    frozen.stamp(record, args.cohort, n_rows, pooling=frozen.axis("pooling", "canonical"),
                 width=components, k=hood["k"], chance=hood["chance"],
                 encoder_order=list(per_encoder))
    record["normalise_method"] = ("mutual_knn and cknna on L2-normalised features (decision A)"
                                  if args.normalise == "l2" else "inner product, unnormalised (v1)")
    record["outlier_removal_method"] = "we do NOT remove outliers (Huh et al. remove at q=0.95)"
    record["space_fit_rows"] = frozen.space_fit(np.arange(len(flat)), "this frame list's rows")
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record)
    print("wrote %s" % args.out)
    if failures:
        print("FAILURES: %s" % "; ".join(failures))
        raise SystemExit(1)
    print("E21_PIXEL_REFERENCE_DONE")


if __name__ == "__main__":
    main()
