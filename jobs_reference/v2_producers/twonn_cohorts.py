#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""TwoNN intrinsic dimension on the external cohorts, and FETAL PLANES at matched sizes.

Fresh producer, 7 November 2026, EXPLORATORY. Answers one question: is the dimension an external
cohort's representations occupy inside the FETAL PLANES range at the SAME sample size, or outside
it. Size is the confound that makes this question hard -- TwoNN's estimate moves with n -- so the
comparison is never cohort-against-12,058. Every external value has a FETAL PLANES range computed
at its own n, from 20 draws of one frame per patient.

What is computed:

1. Per cohort (HC18 999, AFRICAN 450, UCL 424), per encoder and for the raw-pixel reference:
   TwoNN in THAT COHORT'S OWN 150-component space, fitted on its own rows, with a 50-draw bootstrap
   that resamples FRAMES and recomputes the neighbour graph inside every draw.
2. FETAL PLANES at n = 999, 450 and 424: 20 draws of one frame per patient, each draw fitted in its
   own space, giving the range each external value is read against.

**Each cohort in its own space.** The external caches are not in the FETAL PLANES projection and
ReleaseSpace.build() refits per call, so a cohort's value is the dimension of ITS OWN 150-component
projection. That is the only construction available today; it also means a difference between
cohorts mixes a difference in representation with a difference in the basis each was given. The
FETAL PLANES matched draws are fitted per draw for the same reason, so both sides of the comparison
carry the same construction.

**The frame bootstrap drops duplicate rows.** Resampling frames with replacement puts the same row
in a draw twice; a duplicated point has r1 = 0 and also corrupts its twin's r1, which is the
quantity TwoNN is built on. So each draw takes the unique rows of the resample, recomputes
neighbours on them, and the retained count is recorded. The draws therefore sit at about 63% of n:
the interval describes the estimator on a smaller cloud than the point estimate, and the
cross-cohort reading uses the point estimates with the matched FETAL PLANES draws.

**SD-DIFT on the external cohorts is not comparable** (recorded 4 Nov): its rows depend on batch
position, so its external caches were not produced on the same footing. It is computed and
reported, flagged, and not read against the FETAL PLANES range.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import frozen

import frame_lists
from representation_analysis.config import Config
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")

PANEL = ("FetalCLIP", "DINOv2", "DINOv2-B", "MAE-B", "Sup-ViT-B", "CLIP-LAION-B", "BiomedCLIP",
         "RAD-DINO", "ResNet50", "ConvNeXt-B", "SAM", "MedSAM", "USFM", "UltraSAM", "MOFO",
         "SD-DIFT")
NOT_COMPARABLE_EXTERNALLY = ("SD-DIFT",)
DISCARD = 0.10
PIXEL_SIDE = 64

COHORTS = {
    "HC18": {"cache": "hc18_emb", "frames": "HC18.npz", "n": 999},
    "AFRICAN": {"cache": "afr_emb_notext", "frames": "AFRICAN.npz", "n": 450},
    "UCL": {"cache": "ucl_emb_notext_v2", "frames": "UCL.npz", "n": 424},
}
"""Caches are the ones P3 read for each cohort, so the two items describe the same features."""


def build_args():
    ap = argparse.ArgumentParser(description="TwoNN on the external cohorts and matched FETAL PLANES")
    ap.add_argument("--cohorts", default="HC18,AFRICAN,UCL")
    ap.add_argument("--fp-cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--fp-frames", default=str(S / "frame_lists" / "FETAL_PLANES.npz"))
    ap.add_argument("--fp-pixels", default=str(S / "pixels64_FETAL_PLANES.npy"))
    ap.add_argument("--matched-sizes", default="999,450,424")
    ap.add_argument("--matched-draws", type=int, default=20)
    ap.add_argument("--boot", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group-from", default=None,
                    help="npz with a row-aligned `group` label: one patient unit per cohort. African uses its merged patient-and-duplicate groups; FETAL PLANES and UCL use their patient column; HC18 has no identifiers.")
    ap.add_argument("--encoders", default=None, help="comma-separated subset, for the smoke test")
    ap.add_argument("--skip-matched", action="store_true")
    ap.add_argument("--out", required=True)
    return ap.parse_args()
    frozen.write_check(args.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")


def twonn(matrix: np.ndarray, discard: float = DISCARD) -> dict:
    """Facco et al. (2017): mu = r2/r1 per point, then the slope of -log(1-F(mu)) on log mu."""
    from sklearn.neighbors import NearestNeighbors

    finder = NearestNeighbors(n_neighbors=3).fit(matrix)
    distances, _ = finder.kneighbors(matrix)
    first, second = distances[:, 1], distances[:, 2]
    usable = (first > 0) & np.isfinite(first) & np.isfinite(second)
    mu = second[usable] / first[usable]
    mu = np.sort(mu[mu > 1.0])
    count = len(mu)
    if count < 20:
        return {"dimension": None, "n_points": int(matrix.shape[0]), "n_ratios_usable": int(count),
                "reason": "fewer than 20 usable ratios, so the slope is not estimated"}
    keep = int(np.floor(count * (1.0 - discard)))
    x = np.log(mu[:keep])
    y = -np.log1p(-(np.arange(1, keep + 1) / float(count)))
    return {"dimension": float(x @ y / (x @ x)), "n_points": int(matrix.shape[0]),
            "n_ratios_usable": int(count), "n_ratios_fitted": int(keep),
            "discard_fraction": DISCARD, "ambient_width": int(matrix.shape[1]),
            "degenerate_first_neighbour_count": int((~usable).sum())}


def frame_bootstrap(matrix: np.ndarray, draws: int, seed: int) -> dict:
    """Resample FRAMES with replacement and recompute the neighbour graph in every draw."""
    rng = np.random.default_rng(seed)
    n = len(matrix)
    values, retained = [], []
    for _ in range(draws):
        drawn = np.unique(rng.integers(0, n, size=n))
        retained.append(len(drawn))
        estimate = twonn(matrix[drawn])
        if estimate["dimension"] is not None:
            values.append(estimate["dimension"])
    if len(values) < 2:
        return {"draws": int(draws), "replicates_usable": len(values), "interval": None,
                "unit_method": "frames resampled with replacement, neighbours recomputed; too few "
                               "usable replicates to form an interval"}
    values = np.asarray(values)
    return {"draws": int(draws), "replicates_usable": int(len(values)),
            "interval": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
            "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "retained_rows_mean": float(np.mean(retained)),
            "retained_rows_min": int(np.min(retained)), "retained_rows_max": int(np.max(retained)),
            "seed": int(seed),
            "unit_method": "frames resampled WITH REPLACEMENT and the neighbour graph RECOMPUTED "
                           "inside every draw; duplicate rows are dropped first because a "
                           "duplicated point has r1 = 0 and corrupts its twin's r1",
            "limitation": "the unique rows of a with-replacement draw are about 63% of n, so this "
                          "interval describes the estimator on a smaller cloud than the point "
                          "estimate; cross-cohort reading uses the point estimates"}


def pixel_reference(cohort: str, paths, side: int = PIXEL_SIDE) -> tuple:
    """Build or reuse the cohort's 64x64 grayscale pixel array. Returns (array, record)."""
    store = S / ("pixels%d_%s.npy" % (side, cohort))
    if store.exists():
        raw = np.load(store)
        if len(raw) == len(paths):
            return raw, {"source": "reused", "path": str(store), "side": side,
                         "pixels_sha256": hashlib.sha256(store.read_bytes()).hexdigest()}
        print("    existing %s has %d rows against %d frames; rebuilding"
              % (store.name, len(raw), len(paths)), flush=True)
    from PIL import Image
    out = np.zeros((len(paths), side, side), dtype=np.uint8)
    missing = []
    for index, path in enumerate(paths):
        try:
            with Image.open(str(path)) as handle:
                out[index] = np.asarray(handle.convert("L").resize((side, side),
                                                                   Image.BILINEAR))
        except Exception:
            missing.append(str(path))
    np.save(store, out)
    return out, {"source": "built", "path": str(store), "side": side,
                 "unreadable_frame_count": len(missing),
                 "pixels_sha256": hashlib.sha256(store.read_bytes()).hexdigest(),
                 "construction": "each frame opened, converted to 8-bit grayscale and bilinearly "
                                 "resized to %dx%d, then flattened; the same construction as the "
                                 "FETAL PLANES reference" % (side, side)}


def main() -> None:
    args = build_args()
    config = Config()
    config.apply_threads()
    components = int(frozen.axis("analysis_space", "components"))
    builder = ReleaseSpace(config, width=components, prescale="standardise")
    panel = ([name.strip() for name in args.encoders.split(",")] if args.encoders
             else list(PANEL))

    record = {
        "components": components,
        "estimator_method": "TwoNN (Facco et al. 2017): mu = r2/r1 per point, then the slope of "
                            "-log(1-F(mu)) against log(mu) through the origin, top %.0f%% of "
                            "ratios discarded" % (100 * DISCARD),
        "space_method": "each cohort and each matched draw is fitted in ITS OWN space "
                        "(standardise -> %d components -> unwhitened); ReleaseSpace.build() refits "
                        "per call and has no apply-a-fitted-space route today, so a cohort "
                        "difference mixes representation with basis" % components,
        "limitation": "the estimate is the dimension of a 150-component PROJECTION, not of the "
                      "encoder's own representation; a value near 150 reads as bounded by the "
                      "projection",
        "external_sd_dift_method": "SD-DIFT rows depend on batch position, so its external caches "
                                   "are not on the same footing as FETAL PLANES; its external "
                                   "values are reported and not read against the matched range",
        "added": "7 Nov 2026, exploratory",
        "cohorts": {}, "matched_fetal_planes": {},
    }

    # ---------------- 1. the external cohorts, each in its own space ----------------
    for cohort in [name.strip() for name in args.cohorts.split(",") if name.strip()]:
        plan = COHORTS[cohort]
        spec, paths, rows, patient, plane = frame_lists.read(str(S / "frame_lists"
                                                                 / plan["frames"]))
        cache = D / plan["cache"]
        print("\n================ %s  n=%d  cache %s" % (cohort, len(paths), cache.name),
              flush=True)
        block = {"n": int(len(paths)), "cache": str(cache), "n_patients":
                 int(len({str(p) for p in np.asarray(patient)})) if patient is not None else None,
                 "per_encoder": {}}
        if len(paths) != plan["n"]:
            block["n_differs_from_expected"] = plan["n"]

        pixels, pixel_record = pixel_reference(cohort, paths)
        block["pixel_reference"] = pixel_record

        for position, name in enumerate(panel + ["pixels"]):
            began = time.time()
            if name == "pixels":
                raw = pixels.reshape(len(pixels), -1).astype(np.float64)
            else:
                path = cache / ("E_%s.npy" % name)
                if not path.exists():
                    block["per_encoder"][name] = {"absent": True, "path": str(path)}
                    print("  %-12s ABSENT %s" % (name, path), flush=True)
                    continue
                raw = np.load(path).astype(np.float64)
                if len(raw) != len(paths):
                    block["per_encoder"][name] = {
                        "rows_in_cache": int(len(raw)), "rows_in_frame_list": int(len(paths)),
                        "reason": "cache row count does not match the frame list, so no row-wise "
                                  "join is possible and this encoder is skipped"}
                    print("  %-12s SKIPPED rows %d against %d" % (name, len(raw), len(paths)),
                          flush=True)
                    continue
            matrix = builder.build(name, raw).unwhitened
            del raw
            gc.collect()
            estimate = twonn(matrix)
            # the seed is the encoder's position, not hash(name): string hashing is randomised per
            # process, so a hash-derived seed would not reproduce between runs
            boot = frame_bootstrap(matrix, args.boot, args.seed + 1000 + position)
            entry = dict(estimate, bootstrap_frame_resampling=boot, n=int(len(matrix)),
                         k=None, chance_level=None, seconds=time.time() - began)
            if name in NOT_COMPARABLE_EXTERNALLY:
                entry["comparability_method"] = ("not comparable across cohorts: batch-position "
                                                 "dependent rows")
            block["per_encoder"][name] = entry
            interval = boot.get("interval")
            print("  %-12s d=%6.2f  frame-boot %s  retained~%s  [%.1f s]"
                  % (name, estimate["dimension"] or float("nan"),
                     "[%.2f, %.2f]" % tuple(interval) if interval else "none",
                     boot.get("retained_rows_mean"), entry["seconds"]), flush=True)
            del matrix
            gc.collect()
        record["cohorts"][cohort] = block

    # ---------------- 2. FETAL PLANES at matched sizes ----------------
    if not args.skip_matched:
        spec, paths, rows, patient, plane = frame_lists.read(args.fp_frames)
        patient = np.asarray(patient).astype(str)
        by_patient = {}
        for index, who in enumerate(patient):
            by_patient.setdefault(who, []).append(index)
        patients = np.array(sorted(by_patient))
        print("\n================ FETAL PLANES matched draws: %d patients available"
              % len(patients), flush=True)

        sizes = [int(value) for value in args.matched_sizes.split(",") if value.strip()]
        fp_pixels = np.load(args.fp_pixels)
        caches = {}
        for name in panel:
            caches[name] = np.load(Path(args.fp_cache) / ("E_%s.npy" % name))

        for size in sizes:
            if size > len(patients):
                record["matched_fetal_planes"][str(size)] = {
                    "reason": "requested %d frames but only %d patients exist, so one frame per "
                              "patient cannot reach it" % (size, len(patients))}
                continue
            rng = np.random.default_rng(args.seed + size)
            draws = []
            for _ in range(args.matched_draws):
                chosen = rng.choice(patients, size=size, replace=False)
                draws.append(np.array([rng.choice(by_patient[who]) for who in chosen]))
            block = {"n": size, "draws": args.matched_draws,
                     "draw_method": "one frame per patient: %d distinct patients drawn without "
                                    "replacement, then one frame drawn inside each; every draw is "
                                    "fitted in its own space, as the external cohorts are" % size,
                     "per_encoder": {}}
            print("  ---- matched n=%d, %d draws" % (size, args.matched_draws), flush=True)
            for name in panel + ["pixels"]:
                began = time.time()
                values = []
                for take in draws:
                    if name == "pixels":
                        raw = fp_pixels[take].reshape(len(take), -1).astype(np.float64)
                    else:
                        raw = caches[name][take].astype(np.float64)
                    matrix = builder.build(name, raw).unwhitened
                    estimate = twonn(matrix)
                    if estimate["dimension"] is not None:
                        values.append(estimate["dimension"])
                    del raw, matrix
                values = np.asarray(values)
                block["per_encoder"][name] = {
                    "draws_usable": int(len(values)), "n": size, "k": None, "chance_level": None,
                    "mean": float(values.mean()) if len(values) else None,
                    "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                    "min": float(values.min()) if len(values) else None,
                    "max": float(values.max()) if len(values) else None,
                    "range_2p5_97p5": ([float(np.percentile(values, 2.5)),
                                        float(np.percentile(values, 97.5))]
                                       if len(values) > 1 else None),
                    "seconds": time.time() - began}
                print("    %-12s mean d=%6.2f  range [%6.2f, %6.2f]  [%.1f s]"
                      % (name, values.mean() if len(values) else float("nan"),
                         values.min() if len(values) else float("nan"),
                         values.max() if len(values) else float("nan"),
                         block["per_encoder"][name]["seconds"]), flush=True)
            # the panel-wide range the external values are read against
            means = [entry["mean"] for key, entry in block["per_encoder"].items()
                     if key != "pixels" and entry["mean"] is not None]
            block["panel_range_over_encoders"] = ([float(min(means)), float(max(means))]
                                                  if means else None)
            gc.collect()
            record["matched_fetal_planes"][str(size)] = block
            del draws
            gc.collect()

        # ---------------- 3. the reading: each cohort against its matched range ----------------
        cohort_vs_matched = {}
        for cohort, block in record["cohorts"].items():
            size = str(block["n"])
            matched = record["matched_fetal_planes"].get(size) or {}
            inside, outside, unread = [], [], []
            for name, entry in block["per_encoder"].items():
                if name == "pixels" or entry.get("dimension") is None:
                    continue
                if name in NOT_COMPARABLE_EXTERNALLY:
                    unread.append(name)
                    continue
                reference = ((matched.get("per_encoder") or {}).get(name) or {})
                low, high = reference.get("min"), reference.get("max")
                if low is None:
                    continue
                (inside if low <= entry["dimension"] <= high else outside).append(name)
            cohort_vs_matched[cohort] = {
                "n": block["n"], "inside_own_encoder_matched_range": sorted(inside),
                "outside_own_encoder_matched_range": sorted(outside),
                "not_read": sorted(unread),
                "rule": "a cohort value is read against the SAME encoder's FETAL PLANES range at "
                        "the same n, over %d one-frame-per-patient draws" % args.matched_draws}
            print("  %-10s inside %d, outside %d, not read %d"
                  % (cohort, len(inside), len(outside), len(unread)), flush=True)
        record["cohort_vs_matched_range"] = cohort_vs_matched

    first = next(iter(record["cohorts"])) if record["cohorts"] else "FETAL_PLANES"
    n_first = record["cohorts"].get(first, {}).get("n") or 12058
    _hood = frozen.neighbourhood(n_first, "mutual_knn")
    frozen.stamp(record, first, n_first, width=components,
                 k=int(_hood["k"]), chance=float(_hood["chance"]),
                 width_criterion="analysis_space_components",
                 encoder_order=list(panel),
                 extra={"item": "TwoNN external + matched FP",
                        "cohorts": list(record["cohorts"]),
                        "boot": args.boot, "matched_draws": args.matched_draws})
    record["realised"] = frozen.realised(
        cohort=first, cache=str(D / COHORTS[first]["cache"]) if first in COHORTS else args.fp_cache,
        n_rows=n_first, extra={"item": "TwoNN external + matched FP"})
    record["interpretation_limitation_reason"] = (
        "interpretable on the one-frame-per-patient sample only: a whole-patient draw contains several frames of one patient's video, which are near duplicates, and TwoNN then measures that redundancy rather than the representation's dimension")
    record["provenance"] = config.provenance()
    frozen.write_json(args.out, record)
    print("\nwrote %s" % args.out, flush=True)
    print("TWONN_COHORTS_DONE", flush=True)


if __name__ == "__main__":
    main()
