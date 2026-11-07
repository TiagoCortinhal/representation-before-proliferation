#!/usr/bin/env python3
"""Complete the half-finished swap, idempotently.

The first attempt renamed the DENSE cache successfully and then died renaming the POOLED one with
`OSError: [Errno 16] Device or resource busy` -- because the script still held an `mmap_mode='r'`
handle on the file it was trying to move. BeeGFS refuses to rename a file with a live mapping. So
the tree was left half-swapped: dense moved aside and not replaced, pooled untouched.

The lesson, for the ledger: **never hold an mmap on a file you are about to rename.** Read what you
need, drop the reference, then move. And a multi-file swap must be written so that re-running it
from any intermediate state completes rather than compounds -- which is what this does.
"""
import json
import numpy as np
from pathlib import Path
from representation_analysis.config import Config
from representation_analysis.data import FrameSource

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
R = Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif')
dense_live = R / 'dense_full' / 'SD-DIFT_final.npy'
dense_old = R / 'dense_full' / 'superseded' / 'SD-DIFT_final.per_batch_N1.npy'
pooled_live = D / 'fp_emb_notext' / 'E_SD-DIFT.npy'
pooled_old = D / 'fp_emb_notext' / 'superseded' / 'E_SD-DIFT.per_batch_N1.npy'

config = Config()
config.apply_threads()
source = FrameSource(config, condition="no-text")
cohort = source.cohort("FETAL_PLANES", labels_path=D / 'fp_emb' / 'fp_labels.npz')
keep = np.asarray(cohort.keep)

# ---- dense: already moved aside, just needs the new file ----
if dense_live.exists():
    print('dense already in place: %s' % (np.load(dense_live, mmap_mode='r').shape,))
else:
    if not dense_old.exists():
        raise SystemExit('REFUSING: dense is missing from BOTH live and superseded')
    np.save(dense_live, np.load(S / 'sddift_ensemble_dense.npy'))
    print('dense written')

# ---- pooled: build the scattered array with NO live handle on the target ----
if pooled_old.exists():
    print('pooled already swapped')
else:
    shape = np.load(pooled_live, mmap_mode='r').shape          # read shape
    rows, width = int(shape[0]), int(shape[1])                  # keep only the numbers
    if rows != len(keep):
        raise SystemExit('REFUSING: cache has %d rows, keep has %d' % (rows, len(keep)))
    ensemble = np.load(S / 'sddift_ensemble_pooled.npy')
    if ensemble.shape[0] != int(keep.sum()):
        raise SystemExit('REFUSING: ensemble %d rows, kept %d'
                         % (ensemble.shape[0], int(keep.sum())))
    scattered = np.full((rows, width), np.nan, dtype=np.float16)
    scattered[keep] = ensemble.astype(np.float16)
    del ensemble
    # No mmap is open on pooled_live at this point, so the rename can proceed.
    pooled_live.rename(pooled_old)
    np.save(pooled_live, scattered)
    del scattered
    print('pooled swapped: %d rows written, %d NaN' % (int(keep.sum()), int((~keep).sum())))

check_dense = np.load(dense_live, mmap_mode='r')
check_pooled = np.load(pooled_live, mmap_mode='r')
first_column = np.asarray(check_pooled[:, 0])
print('FINAL dense %s  pooled %s  NaN rows %d (expected %d)'
      % (check_dense.shape, check_pooled.shape,
         int(np.isnan(first_column).sum()), int((~keep).sum())))
if int(np.isnan(first_column).sum()) != int((~keep).sum()):
    raise SystemExit('REFUSING: NaN row count does not match the excluded row count')
(S / 'sddift_swap.json').write_text(json.dumps({
    'design': __doc__,
    'dense_shape': list(check_dense.shape), 'pooled_shape': list(check_pooled.shape),
    'rows_written': int(keep.sum()), 'rows_nan': int((~keep).sum()),
    'superseded': [str(dense_old), str(pooled_old)],
    'provenance': config.provenance()}, indent=1, default=str))
print('SWAP_COMPLETE')
