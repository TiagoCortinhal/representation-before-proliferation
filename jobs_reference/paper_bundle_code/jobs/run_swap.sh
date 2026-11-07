#!/bin/bash
# Stage A: swap the SD-DIFT caches for the N=16 ensemble. Never deletes -- the old caches move to
# superseded/ with a WHY.txt, per the standing rule.
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
R=$H/PyCharmProjects/data_repr_before_prolif

for F in "$S/sddift_ensemble_dense.npy" "$S/sddift_ensemble_pooled.npy"; do
  [ -f "$F" ] || { echo "FATAL $F absent" >&2; exit 78; }
done
# The pooled cache is 12,400 rows in fp_emb_notext (full frameset) but the ensemble is 12,058
# (analysis rows). Refusing rather than writing a shape the loaders will silently mis-slice.
source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
python - <<'PY'
import numpy as np, pathlib
S=pathlib.Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D=pathlib.Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
R=pathlib.Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif')
new_pooled=np.load(S/'sddift_ensemble_pooled.npy', mmap_mode='r')
new_dense=np.load(S/'sddift_ensemble_dense.npy', mmap_mode='r')
old_pooled=np.load(D/'fp_emb_notext'/'E_SD-DIFT.npy', mmap_mode='r')
old_dense=np.load(R/'dense_full'/'SD-DIFT_final.npy', mmap_mode='r')
print('new pooled', new_pooled.shape, 'old pooled', old_pooled.shape)
print('new dense ', new_dense.shape, 'old dense ', old_dense.shape)
assert new_dense.shape == old_dense.shape, 'dense shape mismatch'
if new_pooled.shape != old_pooled.shape:
    raise SystemExit('POOLED SHAPE MISMATCH: %s vs %s -- the ensemble covers the ANALYSIS rows '
                     '(12,058) while the cache covers the full frameset (12,400). A straight '
                     'overwrite would shift every row. REFUSING.'
                     % (new_pooled.shape, old_pooled.shape))
print('shapes agree')
PY
echo "precheck exit $?"
