#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""C7: agreement on frames every P3 probe gets right vs frames at least one gets wrong.

Correctness per encoder is read from P3's out-of-fold predicted labels against the frame list's
plane truth (the arrays are PREDICTIONS; truth is the frame list). all_correct = frames all 16 get
right; some_wrong = frames at least one gets wrong. Both counts are reported. The four measures over
120 pairs are computed in each set; because the sets differ in size, the larger set is sampled at
the smaller set's size with 20 patient-disjoint draws, and the smaller set is measured directly.
Encoder bootstrap for the intervals.
"""
from __future__ import annotations
import argparse, gc, itertools, json
from pathlib import Path
import numpy as np
import torch
import frozen, frame_lists, cka_fast
from reference_metrics import AlignmentMetrics
from representation_analysis.config import Config
from representation_analysis.space import ReleaseSpace

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
D = Path("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI")
PANEL = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP","RAD-DINO",
         "ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")


MEAS = ("debiased_cka", "procrustes", "mutual_knn", "cknna")


def _l2(x, normalise):
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)) if normalise == "l2" else x


def measures(fa, fb, k, normalise="l2"):
    na, nb = _l2(fa, normalise), _l2(fb, normalise)
    out = {"debiased_cka": float(cka_fast.debiased_cka_features(fa, fb)),
           "procrustes": float(__import__("procrustes_calibrated").procrustes_similarity(fa, fb)),
           "mutual_knn": float(AlignmentMetrics.mutual_knn(torch.from_numpy(na), torch.from_numpy(nb),
                                                           topk=k))}
    out["cknna"] = (float("nan") if k < int(frozen.K_MIN.get("cknna", 2))
                    else float(AlignmentMetrics.cknna(torch.from_numpy(na), torch.from_numpy(nb),
                                                      topk=k)))
    return out


def all_pairs_dict(feats, names, rows, k, normalise):
    """Per measure, a dict of per-pair values keyed 'x|y'."""
    sub = {nm: feats[nm][rows] for nm in names}
    out = {m: {} for m in MEAS}
    for x, y in itertools.combinations(names, 2):
        mv = measures(sub[x], sub[y], k, normalise)
        for m in MEAS:
            out[m]["%s|%s" % (x, y)] = mv[m]
    return out


def encoder_boot(pairdict, names, seed, draws):
    """Encoder-bootstrap 95% interval of the pair mean via frozen.encoder_bootstrap.

    Exactly e2_agreement's convention: the 16 encoder labels are resampled with replacement and
    all i<j pairs formed, self-pairs dropped, retained-pair count reported. pairdict is keyed
    'a|b' over itertools.combinations(names, 2), so pairs and values stay aligned.
    """
    pairs = list(itertools.combinations(names, 2))
    values = [pairdict["%s|%s" % (a, b)] for a, b in pairs]
    return frozen.encoder_bootstrap(pairs, values, encoders=list(names), draws=draws, seed=seed)


def patient_disjoint_draw(patient, pool_rows, target, rng):
    pats = list(dict.fromkeys(patient[pool_rows].tolist()))
    rng.shuffle(pats)
    chosen, count = [], 0
    by = {p: pool_rows[patient[pool_rows] == p] for p in set(pats)}
    for p in pats:
        if count >= target:
            break
        chosen.append(by[p]); count += len(by[p])
    return np.concatenate(chosen)[:target] if chosen else np.array([], dtype=int)


def main():
    ap = argparse.ArgumentParser(description="C7 correctness split")
    ap.add_argument("--frame-list", default=str(S / "frame_lists" / "FP_BIOMETRIC_natural.npz"))
    ap.add_argument("--cache", default=str(D / "fp_emb_notext"))
    ap.add_argument("--arrays", default=str(S / "results_biometric_v1" / "p3_arrays_FP_BIOMETRIC"))
    ap.add_argument("--k", type=int, default=19)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder-replicates", type=int, default=2000)
    ap.add_argument("--normalise", choices=("none", "l2"), default="l2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=1, width=150, k=a.k, chance=1.0,
                       width_criterion="write_check_placeholder")

    spec, paths, rows, patient, plane = frame_lists.read(a.frame_list)
    keep = np.asarray(rows, dtype=int); patient = np.asarray(patient)
    truth = np.array([str(int(c)) for c in np.asarray(plane)])
    n = len(keep)
    correct = np.ones(n, dtype=bool)
    for name in PANEL:
        pred = np.load(Path(a.arrays) / ("oof_labels_%s.npy" % name)).astype(str)
        correct &= (pred == truth)
    all_correct_rows = np.flatnonzero(correct)
    some_wrong_rows = np.flatnonzero(~correct)
    print("all-correct %d | some-wrong %d" % (len(all_correct_rows), len(some_wrong_rows)), flush=True)

    config = Config(); config.apply_threads()
    builder = ReleaseSpace(config, width=int(frozen.axis("analysis_space", "components")),
                           prescale="standardise")
    feats = {}
    for name in PANEL:
        block = np.load(Path(a.cache) / ("E_%s.npy" % name))[keep].astype(np.float64)
        feats[name] = builder.build(name, block).unwhitened
        del block; gc.collect()

    sets = {"all_correct": all_correct_rows, "some_wrong": some_wrong_rows}
    smaller_name = min(sets, key=lambda s: len(sets[s]))
    larger_name = max(sets, key=lambda s: len(sets[s]))
    s_rows, l_rows = sets[smaller_name], sets[larger_name]
    target = len(s_rows)

    # smaller set measured directly -> per-pair dict
    smaller_pairs = all_pairs_dict(feats, PANEL, s_rows, a.k, a.normalise)
    # larger set at 20 patient-disjoint draws -> per-pair mean over draws
    rng = np.random.default_rng(a.seed)
    larger_draw_pairs = []
    for _ in range(a.draws):
        drow = patient_disjoint_draw(patient, l_rows, target, rng)
        larger_draw_pairs.append(all_pairs_dict(feats, PANEL, drow, a.k, a.normalise))
    larger_pairs = {m: {key: float(np.nanmean([d[m][key] for d in larger_draw_pairs]))
                        for key in smaller_pairs[m]} for m in MEAS}

    per_measure = {}
    arm_pairs = {smaller_name: smaller_pairs, larger_name: larger_pairs}
    for m in MEAS:
        ac = arm_pairs["all_correct"][m]
        sw = arm_pairs["some_wrong"][m]
        ac_mean = float(np.nanmean(list(ac.values())))
        sw_mean = float(np.nanmean(list(sw.values())))
        # paired per-pair difference, all_correct minus some_wrong, encoder-bootstrapped
        diff_pairs = {key: ac[key] - sw[key] for key in ac}
        per_measure[m] = {
            "all_correct_mean": ac_mean,
            "all_correct_ci95_encoder_bootstrap": encoder_boot(ac, PANEL, a.seed, a.encoder_replicates),
            "some_wrong_mean": sw_mean,
            "some_wrong_ci95_encoder_bootstrap": encoder_boot(sw, PANEL, a.seed, a.encoder_replicates),
            "difference_all_correct_minus_some_wrong": ac_mean - sw_mean,
            "difference_ci95_encoder_bootstrap": encoder_boot(diff_pairs, PANEL, a.seed, a.encoder_replicates)}
        print("  %-13s all_correct %.4f  some_wrong %.4f  diff %+.4f"
              % (m, ac_mean, sw_mean, ac_mean - sw_mean), flush=True)

    record = {"item": "C7 correctness split", "cohort": "FETAL_PLANES", "n_rows": n, "k": a.k,
              "n_all_correct": int(len(all_correct_rows)), "n_some_wrong": int(len(some_wrong_rows)),
              "smaller_set": smaller_name, "larger_set": larger_name, "matched_n": int(target),
              "normalise_method": ("mutual_knn and cknna on L2-normalised features (decision A); CKA "
                                   "and Procrustes unaffected" if a.normalise == "l2"
                                   else "inner product, unnormalised (v1)"),
              "split_method": "all_correct = frames all 16 P3 probes predict correctly vs frame-list "
                              "truth; some_wrong = at least one wrong",
              "matched_n_method": "the smaller set measured directly; the larger set at 20 "
                                  "patient-disjoint draws of the smaller set's size; encoder bootstrap "
                                  "for every interval and for the difference",
              "per_measure": per_measure,
              "added": "9 Nov 2026"}
    hood = frozen.neighbourhood(n, "mutual_knn")
    frozen.stamp(record, "FETAL_PLANES", n, width=150, k=a.k, chance=float(hood["chance"]),
                 width_criterion="c7_correctness_split", encoder_order=list(PANEL),
                 extra={"item": "C7"})
    record["realised"] = frozen.realised(cohort="FETAL_PLANES", frame_list=a.frame_list, n_rows=n,
                                         extra={"item": "C7"})
    frozen.write_json(a.out, record)
    print("C7_DONE", flush=True)


if __name__ == "__main__":
    main()
