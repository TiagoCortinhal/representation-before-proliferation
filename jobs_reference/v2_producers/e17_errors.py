#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-4.0
"""E17: shared errors and Cohen's kappa, reading P3 (not refitting).

Per pair: raw prediction agreement, Cohen's kappa on correct/incorrect, both encoders' balanced
accuracy, and error counts. Spearman of each E2 measure against kappa with encoder-label
permutation, and the leave-one-encoder-out jackknife over all 16. Extension: the shared-error count (frames wrong for 0..16
encoders) against the independence expectation, and the hard-frame breakdown by plane with example
frame IDs.
"""
import argparse, json
from pathlib import Path
import numpy as np
from itertools import combinations
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
import frozen, p3_read, frame_lists

S=Path("/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch")
MEASURES=("debiased_cka","procrustes","mutual_knn","cknna")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--p3",required=True); ap.add_argument("--e2",required=True)
    ap.add_argument("--frame-list",required=True)
    ap.add_argument("--permutations",type=int,default=10000); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    frozen.write_check(a.out,cohort="FETAL_PLANES",n_rows=2,width=150,k=1,chance=1.0,
                       width_criterion="write_check_placeholder")
    R=p3_read.load(a.p3, a.frame_list)
    order=json.loads(Path(a.e2).read_text())["measures"]["mutual_knn"]["encoder_order"]
    C=R["correctness"]  # per-encoder 0/1 correct per row
    spec,paths,rows,patient,plane=frame_lists.read(a.frame_list)
    frame_id=np.array([Path(str(p)).name for p in paths]); plane=np.asarray(plane,dtype=int)
    pairs=list(combinations(order,2))
    func={}
    for x,y in pairs:
        ca,cb=C[x],C[y]
        func[(x,y)]={"raw_agreement":float(np.mean((ca==cb))),
                     "kappa":float(cohen_kappa_score(ca,cb)),
                     "n_both_wrong":int(np.sum((ca==0)&(cb==0)))}
    # shared-error distribution
    stack=np.vstack([C[e] for e in order])  # 16 x n
    wrong_count=(stack==0).sum(axis=0)       # per frame: how many encoders wrong
    dist=[int(np.sum(wrong_count==k)) for k in range(len(order)+1)]
    p_wrong=np.array([1-np.mean(C[e]) for e in order])
    # independence expectation of "all 16 wrong" and "0 wrong"
    exp_all_wrong=float(np.prod(p_wrong))*R["n_rows"]
    exp_none_wrong=float(np.prod(1-p_wrong))*R["n_rows"]
    # Poisson-binomial expectation of the whole wrong-count distribution under independence,
    # and a chi-square goodness-of-fit test of observed vs expected.
    pmf = np.zeros(1); pmf[0] = 1.0
    for pw in p_wrong:
        pmf = np.convolve(pmf, [1.0 - pw, pw])
    exp_counts = pmf * R["n_rows"]
    from scipy.stats import chisquare
    obs_arr = np.asarray(dist, dtype=float)
    mask = exp_counts >= 5.0
    if mask.sum() >= 2:
        o = obs_arr[mask].copy(); e = exp_counts[mask].copy()
        o[-1] += obs_arr[~mask].sum(); e[-1] += exp_counts[~mask].sum()
        o = o * (e.sum() / o.sum())
        chi = chisquare(o, e)
        chi_stat, chi_p = float(chi.statistic), float(chi.pvalue)
    else:
        chi_stat, chi_p = None, None
    e2=json.loads(Path(a.e2).read_text()); pos={n:i for i,n in enumerate(order)}
    rng=np.random.default_rng(a.seed)
    kap=np.array([func[(x,y)]["kappa"] for x,y in pairs])
    rec={"item":"E17 shared errors and kappa","source_p3_path":a.p3,"p3_acceptance":R["acceptance"],
         "encoder_order":order,"n_pairs":len(pairs),
         "mean_raw_agreement":float(np.mean([func[p]["raw_agreement"] for p in pairs])),
         "mean_kappa":float(np.mean(kap)),
         "shared_error_distribution_frames_wrong_for_k_encoders":dist,
         "independence_expected_all16_wrong":exp_all_wrong,
         "independence_observed_all16_wrong":dist[16],
         "independence_expected_zero_wrong":exp_none_wrong,
         "independence_observed_zero_wrong":dist[0],
         "independence_expected_distribution_poisson_binomial":[float(x) for x in exp_counts],
         "independence_chisquare_stat":chi_stat,"independence_chisquare_p":chi_p,
         "independence_test_method":"chi-square goodness-of-fit, bins with expected<5 "
                                     "merged into the tail",
         "measure_vs_kappa":{}}
    for m in MEASURES:
        M=np.asarray(e2["measures"][m]["matrix_16x16"],dtype=float)
        mv=np.array([M[pos[x],pos[y]] for x,y in pairs])
        good=np.isfinite(mv)&np.isfinite(kap)
        sp=spearmanr(mv[good],kap[good]); obs=abs(sp[0]); ge=0
        for _ in range(a.permutations):
            if abs(spearmanr(mv[good],rng.permutation(kap[good]))[0])>=obs: ge+=1
        pp=(ge+1)/(a.permutations+1)
        # leave-one-encoder-out: drop the 15 pairs touching each encoder, over all 16 identically
        loeo={}
        for e in order:
            keep=[i for i,(x,y) in enumerate(pairs) if x!=e and y!=e and good[i]]
            je=float(spearmanr(mv[keep],kap[keep])[0])
            loeo[e]={"spearman":je,"influence":float(sp[0])-je}
        jvals=[loeo[e]["spearman"] for e in order]
        rec["measure_vs_kappa"][m]={"spearman":float(sp[0]),"perm_p":float(pp),
                                    "leave_one_encoder_out":loeo,
                                    "jackknife_spearman_range":[float(min(jvals)),float(max(jvals))]}
        print("  %-13s spearman(kappa)=%.3f perm p=%.4f  LOEO range [%.3f,%.3f]"
              %(m,sp[0],pp,min(jvals),max(jvals)),flush=True)
    # hard frames by plane: frames wrong for >=8 encoders
    hard=wrong_count>=8
    vocab=[str(v) for v in spec["plane_vocabulary"]]
    import collections
    by_plane=collections.Counter(int(c) for c in plane[hard])
    rec["hard_frames_ge8_by_plane"]={vocab[c]:int(n) for c,n in sorted(by_plane.items())}
    rec["hard_frame_examples"]=[str(f) for f in frame_id[hard][:10]]
    print("shared-error dist (0..16 wrong):",dist,flush=True)
    _h=frozen.neighbourhood(R["n_rows"],"mutual_knn")
    frozen.stamp(rec,"FETAL_PLANES",R["n_rows"],width=150,k=int(_h["k"]),chance=float(_h["chance"]),
                 width_criterion="analysis_space_components",encoder_order=order,extra={"item":"E17"})
    rec["realised"]=frozen.realised(cohort="FETAL_PLANES",n_rows=R["n_rows"],extra={"item":"E17"})
    frozen.write_json(a.out,rec); print("E17_DONE")

if __name__=="__main__": main()
