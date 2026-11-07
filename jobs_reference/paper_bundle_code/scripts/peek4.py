import numpy as np, os, collections
M=os.path.expanduser("~/jobs_refactor/out/task2_v100s/results/radial_means")
z=np.load(M+"/MAE-B_final.npz", allow_pickle=True)
lab, cnt, sc, sp, pat = z["labels"], z["counts"], z["scanner"], z["subplane"], z["patient"]
print("subplanes:", collections.Counter(sp.tolist()))
print("scanners :", collections.Counter(sc.tolist()))
print("patients :", len(np.unique(pat)))
print()
print("%-14s %7s %7s %7s   %s" % ("ring","Aloka","E6","S10","reportable (>=100 all three)"))
for j,l in enumerate(lab):
    has = cnt[:,j] > 0
    per = {s:int((has & (sc==s)).sum()) for s in ("Aloka","Voluson E6","Voluson S10")}
    ok = all(v>=100 for v in per.values())
    print("%-14s %7d %7d %7d   %s  (min=%d)" % (l, per["Aloka"], per["Voluson E6"],
          per["Voluson S10"], "yes" if ok else "NO", min(per.values())))
