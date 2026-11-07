import numpy as np, hashlib
src='/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif/block_m_rows.npy'
rows=np.load(src)
step=len(rows)/24.0
pick=rows[np.floor(np.arange(24)*step).astype(np.int64)]
out='/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/smoke_rows_24.npy'
np.save(out,pick)
print(out, pick.shape, hashlib.md5(open(out,'rb').read()).hexdigest())
