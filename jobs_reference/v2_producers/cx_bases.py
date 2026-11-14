# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>
import numpy as np, hashlib
S='/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch'
sp=np.load(S+'/spaces/FETAL_PLANES_biometric__standardise.npz',allow_pickle=True)
order=[str(x) for x in sp['encoder_order']]; rows=np.asarray(sp['rows']).astype(int)
pay={'encoder_order':np.array(order),'rows':rows,'row_index_in_cohort':rows,'subsample_sha256':np.array(hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest())}
for e in order: pay['B_'+e]=np.asarray(sp['B_'+e])
np.savez_compressed(S+'/e1_bases_1062_biometric_v2_canonical_20261109.npz', **pay)
print('canon bases', len(order), 'encoders, rows', len(rows))
