import numpy as np
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
c=Config()
lp=c.paths.data/"fp_emb"/"fp_labels.npz"
z=np.load(lp,allow_pickle=True); print("label keys",z.files)
co=FrameSource(c).cohort("FETAL_PLANES", labels_path=lp)
print("cohort n",co.machine.size,"machines",co.machine_names)
print("planes",co.plane_names)
rows=np.load("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/block_m_rows_both_windows.npy")
print("rows",rows.shape,rows.min(),rows.max())
print("patients all",np.unique(co.patient).size,"on rows",np.unique(co.patient[rows]).size)
mach=np.array([co.machine_names[m] for m in co.machine])[rows]
if "subplane" in z.files:
    sp=np.asarray(z["subplane"]).astype(str)[co.keep][rows]
    u,ct=np.unique(sp,return_counts=True); print("subplane",dict(zip(u.tolist(),ct.tolist())))
    for m in sorted(set(mach.tolist())):
        s=mach==m; u2,c2=np.unique(sp[s],return_counts=True)
        print("  ",m,dict(zip(u2.tolist(),c2.tolist())))
else:
    print("NO subplane key")
pl=np.array([co.plane_names[p] for p in co.plane])[rows]
u3,c3=np.unique(pl,return_counts=True); print("plane on rows",dict(zip(u3.tolist(),c3.tolist())))
