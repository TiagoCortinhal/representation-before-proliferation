import numpy as np
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.cohorts.brain_subplanes import SUBPLANES
c=Config(); lp=c.paths.data/"fp_emb"/"fp_labels.npz"
z=np.load(lp,allow_pickle=True); co=FrameSource(c).cohort("FETAL_PLANES", labels_path=lp)
rows=np.load("/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/block_m_rows_both_windows.npy")
brain=np.asarray(z["brain"])[co.keep]
print("SUBPLANES",SUBPLANES)
print("brain dtype",brain.dtype,"unique all",np.unique(brain)[:10])
b=brain[rows]
u,ct=np.unique(b,return_counts=True); print("brain on rows",dict(zip(u.tolist(),ct.tolist())))
names=np.array(list(SUBPLANES)+["other"])
sp=names[np.where(b>=0,b,len(SUBPLANES))] if np.issubdtype(brain.dtype,np.integer) else b.astype(str)
mach=np.array([co.machine_names[m] for m in co.machine])[rows]
for m in sorted(set(mach.tolist())):
    s=mach==m; u2,c2=np.unique(sp[s],return_counts=True); print("  ",m,dict(zip(u2.tolist(),c2.tolist())))
keep3=np.isin(sp,SUBPLANES)
print("usable for subplane probe:",int(keep3.sum()),"of",rows.size)
print("patients usable",np.unique(co.patient[rows][keep3]).size)
