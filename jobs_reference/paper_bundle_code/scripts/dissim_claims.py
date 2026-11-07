#!/usr/bin/env python3
"""Objective clustering and MOFO's isolation, computed in the dissimilarity matrix.

Both were previously read off embedded positions in the block that fits WORST -- the panel-panel
block, Shepard rho 0.796, carrying 1.86 of its share of the squared error. A negative obtained
there is weak because the instrument is blunt exactly where the claim lives. In the dissimilarity
matrix there is no projection and no stress to discount.

**Objective.** Mean within-objective dissimilarity against mean between-objective, over the sixteen
encoders, with the objective labels permuted for the null. Only objectives with at least two
members can contribute a within-pair, which is stated rather than silently handled.

**MOFO.** Its mean dissimilarity to the other fifteen, against the distribution formed by every
encoder's mean dissimilarity to the rest. This is a rank among sixteen, so the smallest attainable
one-sided p is 1/16 = 0.0625 and no permutation can do better -- that ceiling is reported rather
than hidden, because a p of 0.0625 here means "most extreme of sixteen", not "not significant".
"""
import json
import numpy as np
from pathlib import Path
from representation_analysis.config import Config
from representation_analysis.encoders import registry

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
PANEL = ("FetalCLIP","DINOv2","DINOv2-B","MAE-B","Sup-ViT-B","CLIP-LAION-B","BiomedCLIP",
         "RAD-DINO","ResNet50","ConvNeXt-B","SAM","MedSAM","USFM","UltraSAM","MOFO","SD-DIFT")
config = Config(); config.apply_threads()
src = json.loads((S/'mds_three_populations.json').read_text())
labels_all = src["labels"]
full = np.asarray(src["maps"]["procrustes"]["dissimilarity"], float)
idx = [labels_all.index(n) for n in PANEL]
D = full[np.ix_(idx, idx)]
np.fill_diagonal(D, 0.0); D = (D + D.T)/2

objective = {}
for n in PANEL:
    objective[n] = str(getattr(registry.get(n), "objective", "UNRECORDED"))
groups = {}
for n, o in objective.items():
    groups.setdefault(o, []).append(n)
print("objectives:")
for o, members in sorted(groups.items()):
    print("  %-22s n=%d  %s" % (o, len(members), members))
usable = {o: m for o, m in groups.items() if len(m) >= 2}
print("objectives contributing within-pairs: %d of %d" % (len(usable), len(groups)))

iu = np.triu_indices(len(PANEL), 1)
vals = D[iu]
def stat(assign):
    same = np.array([assign[i] == assign[j] for i, j in zip(*iu)])
    if same.sum() == 0 or (~same).sum() == 0:
        return np.nan
    return float(vals[~same].mean() - vals[same].mean())   # positive = objective predicts

SAM_FAMILY = ("SAM", "MedSAM", "UltraSAM")
assign = np.array([objective[n] for n in PANEL])
observed = stat(assign)
rng = np.random.default_rng(0)
null = np.array([stat(rng.permutation(assign)) for _ in range(20000)])
p = float((int(np.sum(null >= observed)) + 1) / 20001)
within = vals[np.array([objective[PANEL[i]] == objective[PANEL[j]] for i, j in zip(*iu)])]
between = vals[np.array([objective[PANEL[i]] != objective[PANEL[j]] for i, j in zip(*iu)])]
print("\nOBJECTIVE, in dissimilarity space:")
print("  within  n=%d mean %.4f" % (within.size, within.mean()))
print("  between n=%d mean %.4f" % (between.size, between.mean()))
print("  between - within = %+.4f, permutation p = %.4f over 20000" % (observed, p))
print("  %s" % ("objective DOES predict dissimilarity" if p < 0.05 else
                "objective does NOT predict dissimilarity -- the negative now comes from the "
                "matrix, not from a projection at rho 0.796"))

# ---- the same test with the VERIFIED-LINEAGE pairs removed ----
# Three of the sixteen within-objective pairs are SAM, MedSAM and UltraSAM against each other, and
# those three share initialised weights. That is lineage wearing an objective label, and it can
# only push `within` down. Removing them asks what objective predicts on its own.
lineage = np.array([(PANEL[i] in SAM_FAMILY and PANEL[j] in SAM_FAMILY)
                    for i, j in zip(*iu)])
def stat_excl(assign_):
    same = np.array([assign_[i] == assign_[j] for i, j in zip(*iu)]) & (~lineage)
    other = np.array([assign_[i] != assign_[j] for i, j in zip(*iu)]) & (~lineage)
    if same.sum() == 0 or other.sum() == 0:
        return np.nan
    return float(vals[other].mean() - vals[same].mean())
observed_excl = stat_excl(assign)
null_excl = np.array([stat_excl(rng.permutation(assign)) for _ in range(20000)])
p_excl = float((int(np.sum(null_excl >= observed_excl)) + 1) / 20001)
same_m = np.array([objective[PANEL[i]] == objective[PANEL[j]] for i, j in zip(*iu)]) & (~lineage)
other_m = np.array([objective[PANEL[i]] != objective[PANEL[j]] for i, j in zip(*iu)]) & (~lineage)
print("\nOBJECTIVE, SAM-family pairs REMOVED (%d pairs dropped):" % int(lineage.sum()))
print("  within  n=%d mean %.4f" % (same_m.sum(), vals[same_m].mean()))
print("  between n=%d mean %.4f" % (other_m.sum(), vals[other_m].mean()))
print("  between - within = %+.4f, permutation p = %.4f" % (observed_excl, p_excl))
print("  %s" % ("objective still predicts" if p_excl < 0.05 else
                "objective has NO detectable effect once shared weights are removed; the residual "
                "positive was lineage"))

mean_to_rest = {PANEL[i]: float(np.delete(D[i], i).mean()) for i in range(len(PANEL))}
ranked = sorted(mean_to_rest, key=mean_to_rest.get, reverse=True)
mofo_rank = ranked.index("MOFO") + 1
ceiling = 1.0/len(PANEL)
print("\nMOFO, in dissimilarity space:")
for n in ranked[:5]:
    print("   %-12s %.4f" % (n, mean_to_rest[n]))
print("  MOFO rank %d of %d; smallest attainable one-sided p = %.4f" % (mofo_rank, len(PANEL), ceiling))
print("  MOFO %.4f against panel median %.4f (%.2fx)"
      % (mean_to_rest["MOFO"], float(np.median(list(mean_to_rest.values()))),
         mean_to_rest["MOFO"]/float(np.median(list(mean_to_rest.values())))))

# ---- Grubbs for MOFO: the right instrument for "is the most extreme of n an outlier" ----
from scipy import stats as _st
values = np.array([mean_to_rest[n] for n in PANEL])
g = float((values.max() - values.mean()) / values.std(ddof=1))
n_ = len(values)
t2 = _st.t.ppf(1 - 0.05/(2*n_), n_ - 2) ** 2
critical = float((n_ - 1) / np.sqrt(n_) * np.sqrt(t2 / (n_ - 2 + t2)))
# one-sided p from the Grubbs statistic
tg = np.sqrt((n_ * (n_ - 2) * g**2) / ((n_ - 1)**2 - n_ * g**2))
p_grubbs = float(n_ * (1 - _st.t.cdf(tg, n_ - 2)))
print("\n  Grubbs: G = %.4f, critical at 0.05 = %.4f, p = %.5f -- %s"
      % (g, critical, p_grubbs,
         "MOFO IS an outlier" if g > critical else "not an outlier at 0.05"))

out = {"design": __doc__,
       "objective_excluding_lineage": {
           "pairs_dropped": int(lineage.sum()),
           "within_n": int(same_m.sum()), "within_mean": float(vals[same_m].mean()),
           "between_n": int(other_m.sum()), "between_mean": float(vals[other_m].mean()),
           "between_minus_within": observed_excl, "p_permutation": p_excl,
           "predicts": bool(p_excl < 0.05)},
       "mofo_grubbs": {"G": g, "critical_0.05": critical, "p": p_grubbs,
                       "is_outlier": bool(g > critical)},
       "objective": {"groups": {o: m for o, m in groups.items()},
                     "n_objectives_with_within_pairs": len(usable),
                     "within_mean": float(within.mean()), "within_n": int(within.size),
                     "between_mean": float(between.mean()), "between_n": int(between.size),
                     "between_minus_within": observed, "p_permutation": p,
                     "predicts": bool(p < 0.05)},
       "mofo": {"mean_to_rest": mean_to_rest, "rank": mofo_rank, "n": len(PANEL),
                "smallest_attainable_p": ceiling,
                "note": "a rank among sixteen cannot give p below 1/16; 0.0625 here means most "
                        "extreme of sixteen, not non-significant"},
       "provenance": config.provenance()}
(S/'dissim_claims.json').write_text(json.dumps(out, indent=1, default=str))
print("\nwrote dissim_claims.json")
