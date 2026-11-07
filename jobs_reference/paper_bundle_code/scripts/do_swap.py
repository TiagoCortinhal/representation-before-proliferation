#!/usr/bin/env python3
"""Stage A: swap SD-DIFT's caches for the N=16 ensemble, with the row-space mismatch handled.

**The trap the pre-check caught.** The pooled cache `E_SD-DIFT.npy` has 12,400 rows -- the FULL
frameset -- while the ensemble covers the 12,058 ANALYSIS rows, because the extraction ran over
`every[keep]`. A straight overwrite would have written analysis row 0 into frameset row 0 and
shifted every subsequent row, which is the frame-identity defect from the ledger in its purest
form: same shape class, different row space, no error raised.

**Why the file must STAY 12,400 rows.** `ReleaseSpace.load` applies the cohort filter only when the
block's length matches the filter's: `if keep is not None and len(block) == len(keep)`. Writing a
12,058-row file would make that test FALSE, the filter would be skipped, and every downstream
analysis would read unfiltered rows as though they were filtered -- silently. So the ensemble is
scattered back into a 12,400-row array at the `keep` positions.

**The 342 non-analysis rows are filled with NaN, not with the old values.** They are excluded from
every FETAL_PLANES analysis by construction, so nothing should read them. Filling them with the old
per_batch features would mix two feature generations in one file and any code that did read them
would get a plausible wrong answer; NaN makes that same mistake fail loudly instead. `load` slices
before it builds, so the NaNs never enter a standardisation on the supported path.
"""
import json
import numpy as np
from pathlib import Path
from representation_analysis.config import Config
from representation_analysis.data import FrameSource

S = Path('/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch')
D = Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI')
R = Path('/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_repr_before_prolif')

config = Config()
config.apply_threads()
source = FrameSource(config, condition="no-text")
cohort = source.cohort("FETAL_PLANES", labels_path=D / 'fp_emb' / 'fp_labels.npz')
keep = np.asarray(cohort.keep)
print('keep length %d, kept %d' % (len(keep), int(keep.sum())))

ensemble = np.load(S / 'sddift_ensemble_pooled.npy')
old = np.load(D / 'fp_emb_notext' / 'E_SD-DIFT.npy', mmap_mode='r')
if len(keep) != old.shape[0]:
    raise SystemExit('REFUSING: keep is %d but the cache is %d rows' % (len(keep), old.shape[0]))
if int(keep.sum()) != ensemble.shape[0]:
    raise SystemExit('REFUSING: %d kept rows but the ensemble has %d'
                     % (int(keep.sum()), ensemble.shape[0]))

scattered = np.full(old.shape, np.nan, dtype=np.float16)
scattered[keep] = ensemble.astype(np.float16)
print('scattered: %d rows written, %d left NaN' % (int(keep.sum()), int((~keep).sum())))

for directory in (R / 'dense_full', D / 'fp_emb_notext'):
    (directory / 'superseded').mkdir(parents=True, exist_ok=True)
    (directory / 'superseded' / 'WHY.txt').write_text(
        "SD-DIFT at its original per_batch, single-draw features. Superseded 4 Nov by an N=16\n"
        "per-row-keyed ensemble. The original is a function of each frame's position in its\n"
        "extraction batch and moves ~0.093 on pair cosines with batch composition, so it is not\n"
        "reproducible. Verified before the swap: batch-composition drift at N=16 is 3.65e-05.\n"
        "Kept, not deleted.\n")

(R / 'dense_full' / 'SD-DIFT_final.npy').rename(
    R / 'dense_full' / 'superseded' / 'SD-DIFT_final.per_batch_N1.npy')
(D / 'fp_emb_notext' / 'E_SD-DIFT.npy').rename(
    D / 'fp_emb_notext' / 'superseded' / 'E_SD-DIFT.per_batch_N1.npy')
print('old caches moved to superseded/')

np.save(R / 'dense_full' / 'SD-DIFT_final.npy', np.load(S / 'sddift_ensemble_dense.npy'))
np.save(D / 'fp_emb_notext' / 'E_SD-DIFT.npy', scattered)

check_dense = np.load(R / 'dense_full' / 'SD-DIFT_final.npy', mmap_mode='r')
check_pooled = np.load(D / 'fp_emb_notext' / 'E_SD-DIFT.npy', mmap_mode='r')
print('in place: dense %s, pooled %s' % (check_dense.shape, check_pooled.shape))
print('pooled NaN rows: %d (expected %d)'
      % (int(np.isnan(np.asarray(check_pooled[:, 0])).sum()), int((~keep).sum())))
(S / 'sddift_swap.json').write_text(json.dumps({
    'design': __doc__,
    'dense_shape': list(check_dense.shape), 'pooled_shape': list(check_pooled.shape),
    'rows_written': int(keep.sum()), 'rows_nan': int((~keep).sum()),
    'superseded': ['dense_full/superseded/SD-DIFT_final.per_batch_N1.npy',
                   'fp_emb_notext/superseded/E_SD-DIFT.per_batch_N1.npy'],
    'provenance': config.provenance()}, indent=1, default=str))
print('SWAP_DONE')
