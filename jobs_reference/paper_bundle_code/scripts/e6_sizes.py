import numpy as np
from collections import Counter
from representation_analysis.config import Config
from representation_analysis.data import FrameSource
from representation_analysis.experiments.head_masks import png_size
c=Config(); c.apply_threads()
co=FrameSource(c).cohort('FETAL_PLANES', labels_path=c.paths.data/'fp_emb'/'fp_labels.npz')
import numpy as np
with np.load(c.paths.cohort_cache('FETAL_PLANES')/'frames.npz', allow_pickle=True) as st:
    paths=np.array([str(p) for p in st['path']])[co.keep]
scan=np.array([co.machine_names[m] for m in co.machine])
rows=np.load('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/block_m_rows_both_windows.npy')
sizes=[]
for r in rows.tolist():
    sizes.append(png_size(c.paths.local_frame(paths[r])))
sizes=np.array(sizes); s=scan[rows]
print('=== native frame size per scanner')
for m in sorted(set(s.tolist())):
    sel=s==m
    cnt=Counter(map(tuple,sizes[sel].tolist()))
    print(' %-12s n=%4d  %s'%(m,int(sel.sum()),cnt.most_common(5)))
print()
print('=== within Voluson E6: does SAM visible extent separate the two sizes?')
import json
z=np.load('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/task2_dense/SAM_neck.geometry.npz',allow_pickle=True)
pos={int(r):i for i,r in enumerate(z['rows'].tolist())}
vis=z['visible'][np.array([pos[int(r)] for r in rows])]
e6=s=='Voluson E6'
for sz in sorted(set(map(tuple,sizes[e6].tolist()))):
    m2=e6 & (sizes[:,0]==sz[0]) & (sizes[:,1]==sz[1])
    vv=Counter(map(tuple,vis[m2].tolist()))
    print('  native %s n=%4d -> SAM visible %s'%(str(sz),int(m2.sum()),vv.most_common(3)))
print()
print('  patients per E6 size:', {str(sz): int(np.unique(co.patient[rows][e6 & (sizes[:,0]==sz[0]) & (sizes[:,1]==sz[1])]).size) for sz in sorted(set(map(tuple,sizes[e6].tolist())))})
np.save('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/native_sizes_2563.npy', sizes)
print('saved native sizes')
