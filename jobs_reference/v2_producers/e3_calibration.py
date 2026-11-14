#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E3: permutation calibration of all four measures on the pinned one-frame-per-patient rows.

Fresh producer, written from the frozen specification and the producer table of 7 November 2026.
Nothing is copied from procrustes_calibrated.py; the tested pieces are IMPORTED:

  calibrated_similarity.calibrate              tau as the (1-alpha) order statistic, then
                                               clamp((s_obs - tau) / (smax - tau), 0, 1)
  fast_calibrate.PermutationCapture
  fast_calibrate.make_cached_cka               the cached-Gram route for CKA: exact, not an
                                               approximation, and the reason this is minutes
  pair_sets.all_120 / lineage                  the pair-set layer
  frozen.neighbourhood                         k and the chance level at the subsample's n
  frozen.stamp / frozen.realised / write_json  the configuration block and the gate
  reference_metrics.AlignmentMetrics           vendored mutual k-NN and CKNNA
  procrustes_calibrated.procrustes_similarity  the nuclear-norm Procrustes similarity

**Why these rows.** `patient_subsample_20261106.json` records its own purpose: "calibrate permutes
rows freely; on one frame per patient that is a patient-level null". A free row permutation on rows
that repeat patients destroys only frame correspondence, leaving patient-level structure in the
null; on one frame per patient it destroys the thing the measure is about. So the pinned set is not
a convenience, it is what makes the null the right null. The digest is verified and a mismatch
refuses the run.

**What it writes.** Per measure and per pair: the raw value, tau and the calibrated value, each
carrying the subsample's n, k and chance; the four raw and four calibrated 16x16 matrices with the
encoder order; the count of pairs calibrating to zero; d/n. HC18 carries "no patient-level arm"
because it has no patient grouping, so a one-frame-per-patient subsample does not exist for it.

**Scope.** Calibration is a statement about these rows. The raw value is reported at this n only --
a raw value at full n belongs to E2 and is not restated here, so the two cannot be read as a
before-and-after of the same number.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import calibrated_similarity as cs
import frozen
import pair_sets
from fast_calibrate import PermutationCapture, make_cached_cka
from procrustes_calibrated import procrustes_similarity
from reference_metrics import AlignmentMetrics
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
MEASURES = ("debiased_cka", "procrustes", "mutual_knn", "cknna")


def build_args():
    ap = argparse.ArgumentParser(description="E3: permutation calibration, four measures")
    ap.add_argument("--cohort", default="FETAL_PLANES")
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--labels", default=str(D / "fp_emb" / "fp_labels.npz"))
    ap.add_argument("--frame-list", default=None,
                    help="load the cohort rows from this npz frame list instead of source.cohort; "
                         "required for the external cohorts whose labels source.cohort cannot read")
    ap.add_argument("--rows-from", default=str(S / "patient_subsample_20261106.json"))
    ap.add_argument("--rows-label", default="FETAL_PLANES")
    ap.add_argument("--draws", type=int, default=200, help="K for calibrate()")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--measures", nargs="*", default=list(MEASURES))
    ap.add_argument("--max-pairs", type=int, default=0,
                    help="smoke only: cap the pairs. A capped run is marked and must not be quoted")
    ap.add_argument("--no-patient-arm", action="store_true",
                    help="declare this cohort as having no patient-level arm, as HC18 does")
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2",
                    help="L2-normalise before mutual_knn/cknna (decision A); none reproduces v1")
    ap.add_argument("--out", required=True)
    return ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")


def pinned_rows(path: str, label: str) -> tuple:
    pinned = json.loads(Path(path).read_text())
    entry = (pinned.get("cohorts") or {}).get(label)
    if entry is None or not entry.get("subsample"):
        raise SystemExit("E3: %s has no pinned subsample in %s" % (label, path))
    take = np.asarray(entry["subsample"], dtype=int)
    digest = hashlib.sha256(",".join(str(int(i)) for i in take).encode()).hexdigest()
    if digest != entry["indices_sha256"]:
        raise SystemExit("E3: the pinned subsample does not match its own digest")
    return np.sort(take), digest, pinned.get("seed"), entry


def matrix_for(cells: dict, key: str, order) -> list:
    size = len(order)
    out = np.full((size, size), np.nan)
    position = {name: i for i, name in enumerate(order)}
    for pair, values in cells.items():
        a, b = pair.split("|")
        i, j = position[a], position[b]
        out[i, j] = out[j, i] = values[key]
    np.fill_diagonal(out, 1.0)
    return out.tolist()



def _l2t(x, normalise):
    """L2-normalise a torch tensor row-wise when normalise == 'l2'."""
    if normalise != "l2":
        return x
    import torch
    return torch.nn.functional.normalize(x.float(), p=2, dim=1)

def main() -> None:
    args = build_args()
    config = Config()
    config.apply_threads()
    source = FrameSource(config, condition="no-text")
    components = int(frozen.axis("analysis_space", "components"))
    builder = ReleaseSpace(config, width=components, prescale="standardise")

    if args.frame_list:
        import frame_lists as _fl
        _spec, _paths2, _rows, _pat, _pl = _fl.read(args.frame_list)
        keep = np.asarray(_rows, dtype=int)
        cohort_name = frozen.cohort_of(args.frame_list)
        n_full = int(len(keep))
    else:
        cohort = source.cohort(args.cohort, labels_path=Path(args.labels))
        keep = np.asarray(cohort.keep)
        cohort_name = args.cohort
        n_full = int(keep.sum())
    take, digest, pinned_seed, entry = pinned_rows(args.rows_from, args.rows_label)
    if int(take.max()) >= n_full:
        raise SystemExit("E3: pinned row %d is outside the cohort's %d rows"
                         % (int(take.max()), n_full))

    n_rows = int(len(take))
    hood = frozen.neighbourhood(n_rows, "mutual_knn")
    k, chance = int(hood["k"]), float(hood["chance"])

    print("E3 CONFIGURATION", flush=True)
    print("  cohort        %s | pinned rows %d of %d | digest %s"
          % (args.cohort, n_rows, n_full, digest[:16]), flush=True)
    print("  pinned seed   %s | rule: one frame per patient" % pinned_seed, flush=True)
    print("  K / alpha     %d / %.3f" % (args.draws, args.alpha), flush=True)
    print("  k / chance    %d / %.6f  (%s)" % (k, chance, hood.get("category")), flush=True)
    print("  d/n           %.6f" % (components / float(n_rows)), flush=True)
    print("  space         standardise -> %d -> unwhitened" % components, flush=True)

    views = {}
    for name in PANEL:
        block = np.load(Path(args.cache) / ("E_%s.npy" % name))[keep]
        # Own-rows fit (7 Nov 2026): the space is fitted on the pinned rows themselves.
        # Building on all 12,058 and slicing afterwards put these values in a different
        # space from E1's on the same rows.
        views[name] = builder.build(
            name, block[take].astype(np.float64)).unwhitened
        del block
        gc.collect()

    pairs = [tuple(p) for p in pair_sets.all_120()]
    lineage = {tuple(p) for p in pair_sets.lineage()}
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
        print("SMOKE: pairs capped at %d. Marked capped; must not be quoted." % len(pairs),
              flush=True)

    record = {
        "cohort": cohort_name,
        "n_rows_calibration": n_rows,
        "n_rows_full": n_full,
        "k": k,
        "chance_level": chance,
        "k_category": hood.get("category"),
        "components": components,
        "d_over_n": components / float(n_rows),
        "draws_K": args.draws,
        "alpha": args.alpha,
        "pairs_capped_for_smoke": bool(args.max_pairs),
        "calibration_rows": {
            "source_path": str(args.rows_from), "label": args.rows_label,
            "n_rows": n_rows, "indices_sha256": digest, "seed": pinned_seed,
            "arm_method": "PINNED one frame per patient: the rows on which calibrate's free row "
                          "permutation is a patient-level null, and the rows E1's sensitivity arm "
                          "uses"},
        # `_method` declares the contents as method description, which the gate exempts. HC18
        # must read exactly "no patient-level arm", so the string itself is unchanged.
        "patient_level_arm_method": ("no patient-level arm" if args.no_patient_arm
                                     else "one frame per patient, so the rows ARE the patient "
                                          "level"),
        "calibrator_method": "calibrated_similarity.calibrate: tau is the (1-alpha) order "
                             "statistic of the observed-plus-null distribution, the calibrated "
                             "value is clamp((s_obs - tau)/(smax - tau), 0, 1), smax = 1",
        "measures": {},
    }

    for measure in args.measures:
        began = time.time()
        cells = {}
        zero_count = 0
        for index, (left, right) in enumerate(pairs):
            generator = torch.Generator().manual_seed(args.seed * 100003 + index)
            left_matrix = np.ascontiguousarray(views[left])
            right_matrix = np.ascontiguousarray(views[right])
            left_tensor = torch.from_numpy(left_matrix)
            right_tensor = torch.from_numpy(right_matrix)

            if measure == "debiased_cka":
                capture = PermutationCapture(generator)
                sim = make_cached_cka(left_matrix, right_matrix, capture)
                scal, p_value, tau = cs.calibrate(
                    left_tensor, right_tensor, sim, K=args.draws, alpha=args.alpha, smax=1.0,
                    generator=generator, perm_fn=capture)
                capture.assert_empty("pair %s|%s" % (left, right))
                raw = float(sim(left_tensor, right_tensor))
            else:
                if measure == "procrustes":
                    def sim(a, b):
                        return float(procrustes_similarity(np.asarray(a), np.asarray(b)))
                elif measure == "mutual_knn":
                    def sim(a, b):
                        return float(AlignmentMetrics.mutual_knn(_l2t(a, args.normalise),
                                                                 _l2t(b, args.normalise), topk=k))
                else:
                    def sim(a, b):
                        # The frozen rule: never clamp k. Below CKNNA's minimum the
                        # measure is NOT ESTIMABLE, and the caller records that rather
                        # than receiving a clamped number or an exception.
                        if int(k) < int(frozen.K_MIN.get("cknna", 2)):
                            return float("nan")
                        return float(AlignmentMetrics.cknna(_l2t(a, args.normalise),
                                                            _l2t(b, args.normalise), topk=k))
                scal, p_value, tau = cs.calibrate(
                    left_tensor, right_tensor, sim, K=args.draws, alpha=args.alpha, smax=1.0,
                    generator=generator)
                raw = float(sim(left_tensor, right_tensor))

            calibrated = float(scal)
            if calibrated <= 0.0:
                zero_count += 1
            cells["%s|%s" % (left, right)] = {
                "raw": raw, "tau": float(tau), "calibrated": calibrated,
                "p_value": float(p_value), "n": n_rows, "k": k, "chance_level": chance,
                "in_lineage_stratum": (left, right) in lineage or (right, left) in lineage}
            if index < 2 or (index + 1) % 40 == 0:
                each = (time.time() - began) / (index + 1)
                print("    %-14s %3d/%d pairs  %.2f s each  projected %.1f min"
                      % (measure, index + 1, len(pairs), each, each * len(pairs) / 60.0),
                      flush=True)

        raws = np.asarray([cell["raw"] for cell in cells.values()], dtype=float)
        cals = np.asarray([cell["calibrated"] for cell in cells.values()], dtype=float)
        record["measures"][measure] = {
            "cells": cells,
            "encoder_order": list(PANEL),
            "raw_matrix_16x16": matrix_for(cells, "raw", PANEL),
            "calibrated_matrix_16x16": matrix_for(cells, "calibrated", PANEL),
            "mean_raw": float(np.mean(raws)),
            "mean_calibrated": float(np.mean(cals)),
            "mean_tau": float(np.mean([cell["tau"] for cell in cells.values()])),
            "n_pairs": len(cells),
            "n_calibrating_to_zero": int(zero_count),
            "n": n_rows, "k": k, "chance_level": chance,
            "seconds": time.time() - began,
        }
        block = record["measures"][measure]
        print("  %-14s raw %.6f -> calibrated %.6f  (tau %.6f)  zero %d/%d  [%.1f s]"
              % (measure, block["mean_raw"], block["mean_calibrated"], block["mean_tau"],
                 block["n_calibrating_to_zero"], block["n_pairs"], block["seconds"]), flush=True)
        # The partial goes through the same gate as the final write, so it carries the same
        # stamp. Flushing an unstamped record was refused, correctly: a file without its
        # configuration cannot say which rows or k produced it.
        frozen.stamp(record, cohort_name, n_rows, width=components, k=k, chance=chance,
                     width_criterion="analysis_space_components",
                     encoder_order=list(PANEL),
                     extra={"draws_K": args.draws, "alpha": args.alpha, "rows_pinned": True,
                            "indices_sha256": digest, "stage": "partial",
                            "measures_done": sorted(record["measures"])})
        frozen.write_json(str(Path(args.out).with_suffix(".partial.json")), record)

    frozen.stamp(record, cohort_name, n_rows, width=components, k=k, chance=chance,
                 width_criterion="analysis_space_components",
                 encoder_order=list(PANEL),
                 extra={"draws_K": args.draws, "alpha": args.alpha,
                        "rows_pinned": True, "indices_sha256": digest,
                        "measures": list(args.measures)})
    record["realised"] = frozen.realised(cohort=cohort_name, cache=args.cache, n_rows=n_rows,
                                         extra={"pinned_rows_sha256": digest,
                                                "draws_K": args.draws, "alpha": args.alpha})
    record["normalise_method"] = ("mutual_knn and cknna on L2-normalised features (decision A)"
                                  if args.normalise == "l2" else "inner product, unnormalised (v1)")
    record["outlier_removal_method"] = "we do NOT remove outliers (Huh et al. remove at q=0.95)"
    record["space_fit_rows"] = frozen.space_fit(take, "the pinned rows themselves")
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record)
    print("\nwrote %s" % args.out, flush=True)
    print("E3_CALIBRATION_DONE", flush=True)


if __name__ == "__main__":
    main()
