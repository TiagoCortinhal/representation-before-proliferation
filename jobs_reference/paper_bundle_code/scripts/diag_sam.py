import numpy as np, json
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
D='/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/task2_dense'
c=Config(); c.apply_threads()
co=FrameSource(c).cohort('FETAL_PLANES', labels_path=c.paths.data/'fp_emb'/'fp_labels.npz')
scan=np.array([co.machine_names[m] for m in co.machine])
rows=np.load('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/block_m_rows_both_windows.npy')
z=np.load(D+'/SAM_neck.geometry.npz',allow_pickle=True)
vis=z['visible']; drows=z['rows']
pos={int(r):i for i,r in enumerate(drows.tolist())}
idx=np.array([pos[int(r)] for r in rows])
v=vis[idx]; s=scan[rows]
print('=== SAM visible extent per scanner (w,h on the 1024 canvas)')
for m in sorted(set(s.tolist())):
    sel=s==m
    uniq,counts=np.unique(v[sel],axis=0,return_counts=True)
    order=np.argsort(-counts)[:4]
    print(' %-12s n=%4d  top: %s'%(m,int(sel.sum()),[(tuple(uniq[i].tolist()),int(counts[i])) for i in order]))
print()
print('=== is visible extent alone a perfect scanner cue?')
from collections import Counter
pairs=Counter(zip([tuple(x) for x in v.tolist()], s.tolist()))
bykey={}
for (vv,mm),n in pairs.items(): bykey.setdefault(vv,{})[mm]=n
pure=sum(n for vv,d in bykey.items() for n in [max(d.values())])
print(' distinct visible values:',len(bykey))
print(' frames whose scanner is determined by visible extent alone: %d/%d = %.3f'%(pure,len(s),pure/len(s)))
