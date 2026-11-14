#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E11 new arm: capability = C5 few-shot accuracy (5% and 10%) vs agreement, leave-one-encoder-out.

The existing E11 record (capability = P3 three-class balanced accuracy) stays. This is a separate
record. Capability is read from C5, not refit: few-shot balanced accuracy at 5% and at 10% of the
training patients (the mean over the 5 draws) are the PRIMARY capability measures; k-NN accuracy at
k = 10 and k = 49 is a SECONDARY capability measure, labelled so because it shares neighbourhoods
with mutual k-NN and therefore is not independent of that agreement measure.

Agreement per encoder is its mean over the 15 pairs it appears in, from an E2 matrix -- the same
definition the existing E11 uses. Per capability x per agreement measure: Pearson and Spearman over
the 16 encoders, encoder-label permutation p (10000), and the leave-one-encoder-out jackknife
over all 16 (the 16 values, their range, each encoder's influence); no encoder is removed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

import frozen

MEASURES = ("debiased_cka", "procrustes", "mutual_knn", "cknna")


def main():
    ap = argparse.ArgumentParser(description="E11 few-shot capability arm")
    ap.add_argument("--c5", required=True)
    ap.add_argument("--e2", required=True)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=16, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")

    c5 = json.loads(Path(a.c5).read_text())
    e2 = json.loads(Path(a.e2).read_text())
    order = e2["measures"]["mutual_knn"]["encoder_order"]
    pe = c5["per_encoder"]

    capabilities = {
        "fewshot_5pct": ("primary", np.array([pe[n]["few_shot"]["5_percent"]["mean"] for n in order])),
        "fewshot_10pct": ("primary", np.array([pe[n]["few_shot"]["10_percent"]["mean"] for n in order])),
        "knn_k10": ("secondary", np.array([pe[n]["knn"]["k10"] for n in order])),
        "knn_k49": ("secondary", np.array([pe[n]["knn"]["k49"] for n in order])),
    }
    rng = np.random.default_rng(a.seed)

    rec = {"item": "E11 few-shot capability arm", "source_c5_path": a.c5, "source_e2_path": a.e2,
           "encoder_order": order,
           "capability_method": "C5 few-shot balanced accuracy at 5% and 10% of training patients "
                                "(mean over 5 draws) as PRIMARY; k-NN accuracy at k=10 and k=49 as "
                                "SECONDARY, which shares neighbourhoods with mutual k-NN and is not "
                                "independent of it",
           "secondary_caveat_method": "k-NN capability shares its neighbourhood graph with the "
                                      "mutual k-NN agreement measure; correlation between them is "
                                      "partly mechanical and is reported as secondary",
           "capabilities": {}}

    agree_by_measure = {}
    for m in MEASURES:
        M = np.asarray(e2["measures"][m]["matrix_16x16"], dtype=float)
        agree_by_measure[m] = np.array(
            [np.nanmean([M[i, j] for j in range(16) if j != i]) for i in range(16)])

    for cap_name, (tier, cap) in capabilities.items():
        block = {"tier": tier, "capability_per_encoder": {order[i]: float(cap[i]) for i in range(16)},
                 "measures": {}}
        for m in MEASURES:
            agree = agree_by_measure[m]
            finite = np.isfinite(cap) & np.isfinite(agree)
            pr = pearsonr(cap[finite], agree[finite])
            sp = spearmanr(cap[finite], agree[finite])
            obs, ge = abs(pr[0]), 0
            idx = np.flatnonzero(finite)
            for _ in range(a.permutations):
                if abs(pearsonr(cap[idx], rng.permutation(agree[idx]))[0]) >= obs:
                    ge += 1
            perm_p = (ge + 1) / (a.permutations + 1)
            loeo = {}
            for drop in range(16):
                keep = [i for i in idx if i != drop]
                jp = float(pearsonr(cap[keep], agree[keep])[0])
                js = float(spearmanr(cap[keep], agree[keep])[0])
                loeo[order[drop]] = {"pearson": jp, "spearman": js,
                                     "influence_pearson": float(pr[0]) - jp,
                                     "influence_spearman": float(sp[0]) - js}
            jpv = [loeo[n]["pearson"] for n in order]; jsv = [loeo[n]["spearman"] for n in order]
            block["measures"][m] = {
                "pearson": float(pr[0]), "pearson_p_param": float(pr[1]),
                "spearman": float(sp[0]), "spearman_p_param": float(sp[1]),
                "encoder_label_permutation_p": float(perm_p), "permutations": a.permutations,
                "leave_one_encoder_out": loeo,
                "jackknife_pearson_range": [float(min(jpv)), float(max(jpv))],
                "jackknife_spearman_range": [float(min(jsv)), float(max(jsv))],
                "agreement_per_encoder": {order[i]: float(agree[i]) for i in range(16)}}
            print("  %-14s %-13s pearson=%.3f (perm p=%.4f) spearman=%.3f  LOEO pearson [%.3f,%.3f]"
                  % (cap_name, m, pr[0], perm_p, sp[0], min(jpv), max(jpv)), flush=True)
        rec["capabilities"][cap_name] = block

    _h = frozen.neighbourhood(16, "mutual_knn")
    frozen.stamp(rec, "FETAL_PLANES", 16, width=150, k=int(_h["k"]), chance=float(_h["chance"]),
                 width_criterion="e11_fewshot_rows_are_encoders", encoder_order=order,
                 extra={"item": "E11 few-shot arm"})
    rec["realised"] = frozen.realised(cohort="FETAL_PLANES", n_rows=16,
                                      extra={"item": "E11 few-shot arm"})
    frozen.write_json(a.out, rec)
    print("E11_FEWSHOT_ARM_DONE", flush=True)


if __name__ == "__main__":
    main()
