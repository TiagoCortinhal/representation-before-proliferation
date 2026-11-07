#!/bin/bash
# Combine the four partial sums into the N=16 ensemble mean and write both caches.
# Refuses unless all 16 draws are present exactly once.
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"; export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
cd "$S"
python sddift_reextract.py \
  --labels "$D/fp_emb/fp_labels.npz" \
  --cache "$D/fp_emb_notext" \
  --masks "$D/rev8_masks" \
  --listing "$D/cone_frames_all.json" \
  --draws 16 --combine \
  --partials "$S/sddift_ensemble" \
  --out-dense "$S/sddift_ensemble_dense.npy" \
  --out-pooled "$S/sddift_ensemble_pooled.npy" \
  --out "$S/sddift_ensemble.json"
echo "exit $?"
