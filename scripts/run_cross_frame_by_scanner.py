#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>, <tiago.cortinhal@icloud.com>

"""R3b, within scanner: the across-frame agreement with the scanner held fixed.

Run::

    PYTHONPATH=src:scripts python scripts/run_cross_frame_by_scanner.py \\
        --means out/task2_v100s/results/radial_means \\
        --pairs all-clean --reports out/task2_v100s/reports/radial_decoding \\
        --commit <hash> --out out/task2_v100s/reports/cross_frame_by_scanner.json

**The defect this repairs.** R3b compares two arms' arrangements of the 2,563 frames inside a
ring. In eleven of twelve rings the trained scanner probe is above 0.95 raw balanced accuracy, so
the dominant axis of BOTH arms' frame arrangement is which machine took the frame -- and a
randomly initialised network reads the scanner nearly as well as a trained one, because scanner
signature is low-level. Both arms therefore sort frames by scanner first, both agree about that
sorting, and the trained-minus-floor difference is compressed into whatever is left. That is why
the global R3b shows the untrained floor at or above the encoders in 6 of 12 rings while 11 of 12
rings are flagged `above_ceiling`: the flag and the floor inversion are the same fact.

**The repair is stratification, not correction.** Computed inside one scanner, the between-machine
axis is absent by construction, so what remains is arrangement by anatomy and by whatever else
varies within a machine. The estimator, the space, the patient-disjoint pairing and the split-half
ceiling are **unchanged and imported from the global script** -- ``run_cross_frame_agreement``:
:func:`debiased_cka`, :func:`dissimilarity`, :func:`spearman`, :func:`choose_pairs`, with
``Resampler.jackknife`` for the intervals. Importing rather than restating is deliberate; a second
copy of an estimator is a second thing to keep in step.

**Combining, and why the per-scanner values are the result.** The combined figure is a
frame-weighted mean over the scanners that could be measured, which weights each machine by the
evidence it carries. It is reported second. The per-scanner values are reported first and in full,
because the three cohorts are not interchangeable: Voluson E6 carries most frames, Aloka is
anisotropically resized, and S10 has 236 frames in the shared set, so its interval is wide and
must be read as wide rather than averaged into a figure that hides it.

**What this does not fix.** Within a machine, magnification still varies -- the crop-geometry
finding measured 655 distinct ``px_to_mm_rate`` values spanning a 4.08x range, varying within
device as well as between -- so a within-scanner agreement is not a within-acquisition-geometry
agreement. Stratifying by scanner removes the machine axis and nothing else.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CLEAN = ("ConvNeXt-B_third", "DINOv2-B_final", "DINOv2_final", "MAE-B_final", "MedSAM_neck",
         "RAD-DINO_final", "ResNet50_third", "SAM_neck", "Sup-ViT-B_final")
"""The nine trained arms carried forward. `pixels` is not an encoder and is paired separately.

``ResNet50_final`` is **excluded**, by ruling, and the reason is granularity rather than anything
about the model: its stage is a 7 x 7 grid, so it resolves 49 distinct tokens for the 256 sample
points -- measured at 49 on every one of the 2,563 frames -- and a similarity row with at most 49
distinct values cannot answer a within-frame ordering question. ResNet50 is still represented, by
its third stage at 14 x 14. The granularity record and the mixed-granularity flag stay in place for
the rest, which still span 192 to 252 distinct tokens.
"""

TWIN = {"ConvNeXt-B_third": "random_ConvNeXt-B_s0_third",
        "DINOv2-B_final": "random_DINOv2-B_s0_final",
        "DINOv2_final": "random_DINOv2_s0_final",
        "MAE-B_final": "random_MAE-B_s0_final",
        "MedSAM_neck": "random_SAM_s0_neck",
        "RAD-DINO_final": "random_RAD-DINO_s0_final",
        "ResNet50_third": "random_ResNet50_s0_third",
        "SAM_neck": "random_SAM_s0_neck",
        "Sup-ViT-B_final": "random_MAE-B_s0_final"}
"""Each trained arm's matched untrained floor. **A twin is the same ARCHITECTURE, not the same
source or seed** -- the ruling that closes the two gaps this table used to carry.

``MedSAM_neck`` and ``Sup-ViT-B_final`` have no counterpart built from their own weights, so they
borrow one: MedSAM is a fine-tuned SAM ViT-B at 1024 and takes ``random_SAM_s0_neck``;
``Sup-ViT-B`` and ``MAE-B`` are both ViT-B/16 at 224 and it takes ``random_MAE-B_s0_final``. Two
arms therefore share a floor with another arm, which is not new here -- ``run_onframe_blocks``
already records seven encoders carrying six distinct twins.

**Both substitutions were fingerprint-checked before being used**, by
``checks/check_cross_twins.py`` at ``bcbc308``, job 5526994 on an HPC compute node: identical parameter
count, ordered module classes, ordered parameter shapes and buffer shapes in each case
(Sup-ViT-B/MAE-B 85,798,656 parameters over 150 tensors; MedSAM/SAM 89,670,912 over 177). The same
job ran ``Sup-ViT-B`` against ``random_DINOv2-B_s0`` as a negative control and it correctly
FAILED, which is what shows the check discriminates: DINOv2-B is also ViT-B/16 and also 768 wide,
so a width check would have accepted it.

With these two, every arm in :data:`CLEAN` has a floor and ``pairs_without_floor`` is empty.
"""

SAM_FAMILY = ("SAM_neck", "MedSAM_neck", "random_SAM_s0_neck", "random_SAM_s1_neck")
"""Arms built on SAM's ViT-B at 1024 with longest-edge padding.

Flagged, not excluded. A pad-transform arm's *across-frame* behaviour is confounded by aspect
ratio, which is the scanner -- but R3 is within-frame, where the scanner is constant and the
padding is never sampled at all, because a grid defined over the frame cannot land on it
(``check_radial``: *"no point of the frame falls in SAM's padding"*). So these belong in R3; the
flag is there so a reader moving from an across-frame table does not have to re-derive why.
"""


SECOND_SEED = {"random_SAM_s0_neck": "random_SAM_s1_neck",
               "random_ResNet50_s0_third": "random_ResNet50_s1_third",
               "random_MAE-B_s0_final": "random_MAE-B_s1_final"}
"""A twin's independently initialised second seed, where one was extracted.

Needed because two arms now SHARE a floor. ``MedSAM_neck`` and ``SAM_neck`` both map to
``random_SAM_s0_neck``, so the naive floor for that encoder pair would compare an arm **with
itself** -- agreement 1 by construction, not a floor, and a trained-minus-floor that is hugely
negative for a reason that has nothing to do with representation. The ruling that a twin is
architecture rather than seed is what makes the repair available: the floor for two SAM-family
arms is two independently initialised SAMs, ``s0`` against ``s1``.

``random_MAE-B_s1_final`` was extracted on 29 October (job 5527045, V100S, at 4cfbe97 -- the
settings, TF32 flags and determinism block of ``random_MAE-B_s0_final`` with the seed moved to
1, architecture fingerprint identical). So ``MAE-B_final`` x ``Sup-ViT-B_final`` -- the other
shared-floor pair -- is floored ``s0`` against ``s1`` as well, and every pair whose both arms
are in ``TWIN`` now has a non-degenerate floor.
"""


def floor_for(left: str, right: str):
    """The matched floor for one encoder pair, or ``None`` where it would be degenerate.

    Returns ``(left_arm, right_arm)``. Where both encoders map to the same twin the second seed is
    substituted on one side; where no second seed exists the pair gets no floor.
    """
    if left not in TWIN or right not in TWIN:
        return None
    left_arm, right_arm = TWIN[left], TWIN[right]
    if left_arm != right_arm:
        return left_arm, right_arm
    other = SECOND_SEED.get(left_arm)
    return (left_arm, other) if other else None


def build_pairs(selection: str) -> list:
    """The pair list: ``all-clean`` is the full item-2 set, ``r3b`` the original five."""
    import run_cross_frame_agreement as r3b

    if selection == "r3b":
        return [(name, left, right, "legacy") for name, left, right in r3b.PAIRS]
    pairs = []
    for index, left in enumerate(CLEAN):
        for right in CLEAN[index + 1:]:
            pairs.append(("%s__%s" % (left, right), left, right, "encoders"))
            floor = floor_for(left, right)
            if floor:
                pairs.append(("floor__%s__%s" % (left, right), floor[0], floor[1],
                              "untrained_floor"))
    for left in CLEAN:
        pairs.append(("pixels__%s" % left, left, "pixels", "vs_pixels"))
    # Two seeds of the same untrained architecture: the same-architecture reference. Only the
    # third stage, since ResNet50's final stage is out of the encoder set.
    pairs.append(("same_architecture__ResNet50_third",
                  "random_ResNet50_s0_third", "random_ResNet50_s1_third", "same_architecture"))
    return pairs


def measure(block: dict, patient: np.ndarray, pairs: list, resampler, max_pairs: int) -> dict:
    """Every pair, on one ring of one scanner. The estimator is R3b's, imported."""
    import run_cross_frame_agreement as r3b

    pair_i, pair_j = r3b.choose_pairs(patient, max_pairs)
    if pair_i.size < 3:
        return {"measured": False, "why": "fewer than three patient-disjoint frame pairs"}

    grams, rdms, reliability = {}, {}, {}
    for stem, features in block.items():
        grams[stem] = r3b.gram(features)
        rdms[stem] = r3b.dissimilarity(features)
        reliability[stem] = r3b.spearman(
            r3b.dissimilarity(features[:, 0::2])[pair_i, pair_j],
            r3b.dissimilarity(features[:, 1::2])[pair_i, pair_j])

    deletions = list(resampler.leave_one_group_out(patient))
    from representation_analysis.resampling import Resampler

    out = {"measured": True, "n_frames": int(len(patient)),
           "n_patients": int(np.unique(patient).size), "n_pairs_used": int(pair_i.size),
           "split_half_reliability": {k: float(v) for k, v in reliability.items()},
           "pairs": {}}
    # Replicates are retained per pair, not discarded once an interval is built, because the
    # quantity that gets read is trained MINUS matched floor and its interval has to be
    # jackknifed as a difference over the SAME deletions. Differencing two finished intervals
    # throws away the cancellation that is most of the precision -- the ruling at 9e83533.
    held_replicates: dict = {}
    for name, left, right, kind in pairs:
        if left not in block or right not in block:
            continue
        cka_point = r3b.debiased_cka(grams[left], grams[right])
        rsa_point = r3b.spearman(rdms[left][pair_i, pair_j], rdms[right][pair_i, pair_j])
        cka_replicates, rsa_replicates = [], []
        for keep in deletions:
            mask = np.zeros(len(patient), dtype=bool)
            mask[keep] = True
            cka_replicates.append(r3b.debiased_cka(grams[left][np.ix_(keep, keep)],
                                                   grams[right][np.ix_(keep, keep)]))
            held = mask[pair_i] & mask[pair_j]
            # Appended on every deletion, nan included, so that the two pairs of a difference
            # stay index-aligned; `paired` drops a replicate where either side is not finite.
            if held.sum() >= 3:
                rsa_replicates.append(r3b.spearman(rdms[left][pair_i[held], pair_j[held]],
                                                   rdms[right][pair_i[held], pair_j[held]]))
            else:
                rsa_replicates.append(float("nan"))
        ceiling = float(np.sqrt(max(reliability[left], 0.0) * max(reliability[right], 0.0)))
        held_replicates[name] = {"cka": (cka_point, cka_replicates),
                                 "rsa": (rsa_point, rsa_replicates)}
        out["pairs"][name] = {
            "left": left, "right": right, "kind": kind,
            "cka_debiased": Resampler.jackknife(cka_point, cka_replicates).as_dict(),
            "rsa_patient_disjoint": Resampler.jackknife(rsa_point, rsa_replicates).as_dict(),
            "reliability_ceiling": ceiling,
            "rsa_over_ceiling": float(rsa_point / ceiling) if ceiling > 0 else float("nan")}

    # trained minus its own matched floor, paired on the shared deletions. Only where the floor
    # exists: the 17 clean pairs involving MedSAM_neck or Sup-ViT-B_final have none, and a pair
    # without a floor gets no difference rather than a difference against a stand-in.
    out["trained_minus_floor"] = {}
    for name, left, right, kind in pairs:
        if kind != "encoders":
            continue
        floor_name = "floor__%s__%s" % (left, right)
        if name not in held_replicates or floor_name not in held_replicates:
            continue
        record = {"encoders": name, "floor": floor_name}
        for key, label in (("cka", "cka_debiased"), ("rsa", "rsa_patient_disjoint")):
            trained_point, trained_reps = held_replicates[name][key]
            floor_point, floor_reps = held_replicates[floor_name][key]
            interval = resampler.paired(trained_point, floor_point, trained_reps, floor_reps)
            record[label] = interval.as_dict()
            record[label]["excludes_zero"] = bool(not interval.includes_zero)
        out["trained_minus_floor"][name] = record
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--means", required=True)
    ap.add_argument("--pairs", default="all-clean", choices=("all-clean", "r3b"))
    ap.add_argument("--max-pairs", type=int, default=0,
                    help="0 uses run_cross_frame_agreement.MAX_PAIRS")
    ap.add_argument("--reports", default="", help="R4 JSONs, for the >0.95 ring marks")
    ap.add_argument("--scanner-ceiling", type=float, default=0.95)
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from representation_analysis.config import Config
    from representation_analysis.experiments.maps import radial, radial_decoding
    from representation_analysis.resampling import Resampler
    import run_cross_frame_agreement as r3b

    began = time.time()
    config = Config()
    config.apply_threads()
    max_pairs = args.max_pairs or r3b.MAX_PAIRS
    resampler = Resampler(groups=config.probes.jackknife_groups, seed=config.probes.seed,
                          half_samples=config.probes.half_samples)
    labels = radial.bin_labels()
    pairs = build_pairs(args.pairs)

    wanted = sorted({stem for _, left, right, _ in pairs for stem in (left, right)})
    store, absent = {}, []
    for stem in wanted:
        path = Path(args.means) / ("%s.npz" % stem)
        if not path.exists():
            absent.append(stem)
            continue
        with np.load(path, allow_pickle=True) as got:
            store[stem] = {"means": got["means"], "counts": got["counts"],
                           "patient": got["patient"], "scanner": got["scanner"],
                           "row": got["row"]}
    if not store:
        raise SystemExit("no bin means in %s" % args.means)
    if absent:
        print("absent, pairs using them are skipped: %s" % ", ".join(absent), flush=True)

    reference = next(iter(store.values()))
    patient_all = reference["patient"]
    scanner_all = np.array([str(v) for v in reference["scanner"]])
    machines = sorted(set(scanner_all.tolist()))

    per_bin = {}
    for position, label in enumerate(labels):
        shared = np.ones(len(patient_all), dtype=bool)
        for stem in store:
            shared &= store[stem]["counts"][:, position] > 0

        entry = {"n_frames_all_scanners": int(shared.sum()), "per_scanner": {}}
        for machine in machines:
            mine = shared & (scanner_all == machine)
            if mine.sum() < radial_decoding.MIN_FRAMES_FOR_PROBE:
                entry["per_scanner"][machine] = {
                    "measured": False, "n_frames": int(mine.sum()),
                    "why": "fewer than %d frames on this scanner"
                           % radial_decoding.MIN_FRAMES_FOR_PROBE}
                continue
            block = {stem: store[stem]["means"][mine, position].astype(np.float64)
                     for stem in store}
            entry["per_scanner"][machine] = measure(block, patient_all[mine], pairs,
                                                    resampler, max_pairs)

        # Frame-weighted mean over the scanners that could be measured. Reported after the
        # per-scanner values, and never instead of them.
        combined = {}
        for name, left, right, kind in pairs:
            rows = [(machine, entry["per_scanner"][machine])
                    for machine in machines
                    if entry["per_scanner"][machine].get("measured")
                    and name in entry["per_scanner"][machine].get("pairs", {})]
            if not rows:
                continue
            record = {"kind": kind, "left": left, "right": right, "n_scanners": len(rows)}
            for measure_name in ("cka_debiased", "rsa_patient_disjoint"):
                weights, values = [], []
                for _, got in rows:
                    point = got["pairs"][name][measure_name]["point"]
                    if point is not None and point == point:
                        weights.append(float(got["n_frames"]))
                        values.append(float(point))
                if values:
                    weight = np.array(weights)
                    record[measure_name] = {
                        "frame_weighted_mean": float((weight * np.array(values)).sum()
                                                     / weight.sum()),
                        "per_scanner": {machine: got["pairs"][name][measure_name]["point"]
                                        for machine, got in rows},
                        "n_frames_per_scanner": {machine: int(got["n_frames"])
                                                 for machine, got in rows}}
            combined[name] = record
        entry["combined"] = combined

        # The same frame-weighted combination for the difference, and the per-scanner signs
        # beside it. `signs_agree` is the one field to read first: where the three machines do
        # not agree on the sign, the combined figure is an average over a disagreement and says
        # nothing about any of them.
        combined_difference = {}
        for name, left, right, kind in pairs:
            if kind != "encoders":
                continue
            rows = [(machine, entry["per_scanner"][machine])
                    for machine in machines
                    if entry["per_scanner"][machine].get("measured")
                    and name in entry["per_scanner"][machine].get("trained_minus_floor", {})]
            if not rows:
                continue
            record = {"n_scanners": len(rows)}
            for measure_name in ("cka_debiased", "rsa_patient_disjoint"):
                weights, values, signs, excludes = [], [], [], []
                for machine, got in rows:
                    block = got["trained_minus_floor"][name][measure_name]
                    point = block["point"]
                    if point is not None and point == point:
                        weights.append(float(got["n_frames"]))
                        values.append(float(point))
                        signs.append(machine)
                        excludes.append(bool(block.get("excludes_zero")))
                if values:
                    weight = np.array(weights)
                    positive = [s for s, v in zip(signs, values) if v > 0]
                    record[measure_name] = {
                        "frame_weighted_mean": float((weight * np.array(values)).sum()
                                                     / weight.sum()),
                        "per_scanner": dict(zip(signs, [float(v) for v in values])),
                        "n_frames_per_scanner": {m: int(g["n_frames"]) for m, g in rows},
                        "scanners_positive": positive,
                        "signs_agree": bool(len(positive) in (0, len(values))),
                        "n_scanners_excluding_zero": int(sum(excludes))}
            combined_difference[name] = record
        entry["combined_trained_minus_floor"] = combined_difference
        per_bin[label] = entry

        measured = [m for m in machines if entry["per_scanner"][m].get("measured")]
        print("%-14s %5d frames  measured on %s  %.1fs"
              % (label, int(shared.sum()), ",".join(measured) or "none", time.time() - began),
              flush=True)

    marks = {}
    if args.reports:
        trained = [p for p in sorted(Path(args.reports).glob("*.json"))
                   if not p.stem.startswith("random") and p.stem != "pixels"]
        for label in labels:
            values = []
            for path in trained:
                got = json.loads(path.read_text())["per_bin"].get(label, {})
                if got.get("measured") and got.get("scanner", {}).get("point") is not None:
                    point = got["scanner"]["point"]
                    if point == point:
                        values.append(point * (1.0 - 1.0 / 3.0) + 1.0 / 3.0)
            if values:
                marks[label] = {
                    "median_scanner_balanced_accuracy": round(float(np.median(values)), 4),
                    "n_trained_arms": len(values),
                    "above_ceiling": bool(np.median(values) > args.scanner_ceiling)}

    without_floor = ["%s__%s" % (left, right)
                     for index, left in enumerate(CLEAN) for right in CLEAN[index + 1:]
                     if floor_for(left, right) is None]
    shared_floors = sorted({twin for twin in TWIN.values()
                            if list(TWIN.values()).count(twin) > 1})
    second_seed_used = ["%s__%s" % (left, right)
                        for index, left in enumerate(CLEAN) for right in CLEAN[index + 1:]
                        if (floor_for(left, right) or (None, None))[1]
                        in SECOND_SEED.values()]
    report = {
        "design": __doc__, "commit": args.commit, "provenance": config.provenance(),
        "estimator_code_path": ("scripts/run_cross_frame_agreement.py: debiased_cka, "
                                "dissimilarity, spearman, choose_pairs; "
                                "src/representation_analysis/resampling.py: "
                                "Resampler.leave_one_group_out, Resampler.jackknife"),
        "means_dir": str(args.means),
        "arms": sorted(store), "arms_absent": absent,
        "scanners": machines,
        "pairs_defined": [{"name": n, "left": l, "right": r, "kind": k} for n, l, r, k in pairs],
        "encoders_excluded": {
            "ResNet50_final": ("7 x 7 grid, 49 distinct tokens for 256 sample points on every "
                               "frame; a similarity row with at most 49 distinct values cannot "
                               "answer a within-frame ordering question. ResNet50 is carried by "
                               "its third stage at 14 x 14.")},
        "sam_family_arms": list(SAM_FAMILY),
        "sam_family_note": ("flagged, not excluded: R3 is within-frame, the scanner is constant "
                            "inside a frame, and a grid defined over the frame never samples "
                            "SAM's padding at all"),
        "matched_floor": {
            "twin_of": dict(sorted(TWIN.items())),
            "pairs_without_floor": without_floor,
            "n_pairs_without_floor": len(without_floor),
            "floors_shared_by_two_arms": shared_floors,
            "second_seed_substituted": second_seed_used,
            "degeneracy_guard": ("where both encoders of a pair map to the SAME twin, the naive "
                                 "floor compares an arm with itself and is 1 by construction. "
                                 "The second seed is substituted on one side: SAM-family "
                                 "pairs take random_SAM_s0 against s1, and MAE-B against "
                                 "Sup-ViT-B takes random_MAE-B_s0 against s1, extracted "
                                 "29 October in job 5527045. No pair is ever floored "
                                 "against itself."),
            "rule": ("a twin is the same ARCHITECTURE, not the same source or seed. MedSAM_neck "
                     "borrows random_SAM_s0_neck and Sup-ViT-B_final borrows "
                     "random_MAE-B_s0_final; both substitutions were fingerprint-checked at "
                     "bcbc308 (job 5526994) on parameter count, ordered module classes, ordered "
                     "parameter shapes and buffer shapes, with Sup-ViT-B against "
                     "random_DINOv2-B_s0 as a negative control that correctly failed")},
        "max_pairs": int(max_pairs),
        "scanner_ceiling_threshold": float(args.scanner_ceiling),
        "scanner_ceiling_per_bin": marks,
        "scanner_ceiling_note": ("carried from R3b for continuity. A ring above the threshold is "
                                 "exactly where the global R3b cannot be read, and is the reason "
                                 "this stratified version exists; the marks do not bound the "
                                 "within-scanner values below them."),
        "per_bin": per_bin,
        "seconds": round(time.time() - began, 1)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("\nwrote %s in %.1fs" % (out, time.time() - began), flush=True)


if __name__ == "__main__":
    main()
