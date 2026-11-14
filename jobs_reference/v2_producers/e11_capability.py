#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E11: capability against agreement, reading P3 (not refitting) and E2's matrices.

Capability per encoder = P3's three-class balanced accuracy (read from P3, acceptance-tested).
Agreement per encoder = its mean over the 15 pairs it appears in, from an E2 matrix. Reports,
per measure, Pearson and Spearman of capability vs agreement over the 16 encoders, an
encoder-label permutation p (10000), and the leave-one-encoder-out jackknife over all 16 encoders
(the 16 values, their range, and each encoder's influence). No encoder is removed from the fit.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
import frozen, p3_read

S = Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
MEASURES = ("debiased_cka","procrustes","mutual_knn","cknna")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--p3", required=True); ap.add_argument("--e2", required=True)
    ap.add_argument("--frame-list", required=True)
    ap.add_argument("--permutations", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a=ap.parse_args()
    frozen.write_check(a.out, cohort="FETAL_PLANES", n_rows=16, width=150, k=1, chance=1.0,
                       width_criterion="write_check_placeholder")
    R=p3_read.load(a.p3, a.frame_list)
    e2=json.loads(Path(a.e2).read_text()); order=e2["measures"]["mutual_knn"]["encoder_order"]
    pos={n:i for i,n in enumerate(order)}
    cap=np.array([R["balanced_accuracy"][n] for n in order])
    rng=np.random.default_rng(a.seed)
    rec={"item":"E11 capability vs agreement","source_p3_path":a.p3,"source_e2_path":a.e2,
         "p3_acceptance":R["acceptance"],"encoder_order":order,
         "capability_method":"P3 three-class balanced accuracy, read not refit","measures":{}}
    for m in MEASURES:
        M=np.asarray(e2["measures"][m]["matrix_16x16"],dtype=float)
        agree=np.array([np.nanmean([M[i,j] for j in range(16) if j!=i]) for i in range(16)])
        pr=pearsonr(cap,agree); sp=spearmanr(cap,agree)
        # encoder-label permutation p on Pearson
        obs=abs(pr[0]); ge=0
        for _ in range(a.permutations):
            if abs(pearsonr(cap,rng.permutation(agree))[0])>=obs: ge+=1
        perm_p=(ge+1)/(a.permutations+1)
        # leave-one-encoder-out over all 16, treated identically; no encoder removed from the fit
        loeo={}
        for drop in range(16):
            keep=[i for i in range(16) if i!=drop]
            jp=float(pearsonr(cap[keep],agree[keep])[0]); js=float(spearmanr(cap[keep],agree[keep])[0])
            loeo[order[drop]]={"pearson":jp,"spearman":js,
                               "influence_pearson":float(pr[0])-jp,"influence_spearman":float(sp[0])-js}
        jpv=[loeo[n]["pearson"] for n in order]; jsv=[loeo[n]["spearman"] for n in order]
        rec["measures"][m]={
            "pearson":float(pr[0]),"pearson_p_param":float(pr[1]),
            "spearman":float(sp[0]),"spearman_p_param":float(sp[1]),
            "encoder_label_permutation_p":float(perm_p),"permutations":a.permutations,
            "leave_one_encoder_out":loeo,
            "jackknife_pearson_range":[float(min(jpv)),float(max(jpv))],
            "jackknife_spearman_range":[float(min(jsv)),float(max(jsv))],
            "agreement_per_encoder":{order[i]:float(agree[i]) for i in range(16)}}
        print("  %-13s pearson=%.3f (perm p=%.4f) spearman=%.3f  LOEO pearson [%.3f,%.3f]"
              %(m,pr[0],perm_p,sp[0],min(jpv),max(jpv)),flush=True)
    rec["capability_per_encoder"]={order[i]:float(cap[i]) for i in range(16)}
    _h=frozen.neighbourhood(R["n_rows"],"mutual_knn")
    frozen.stamp(rec,"FETAL_PLANES",R["n_rows"],width=150,k=int(_h["k"]),chance=float(_h["chance"]),
                 width_criterion="analysis_space_components",encoder_order=order,extra={"item":"E11"})
    rec["realised"]=frozen.realised(cohort="FETAL_PLANES",n_rows=R["n_rows"],extra={"item":"E11"})
    frozen.write_json(a.out,rec); print("E11_DONE")

if __name__=="__main__": main()
