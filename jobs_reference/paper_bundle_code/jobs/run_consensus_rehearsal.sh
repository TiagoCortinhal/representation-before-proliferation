#!/bin/bash
# REHEARSAL of the five-measure spatial consensus. 2 cells and 800 rows, against the OLD cache.
# Nothing numeric from this is reportable -- SD-DIFT is one of the 16 GCCA views and appears in all
# 111 pairs, so every value here is contaminated. The point is that the code runs end to end.
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
R=$H/PyCharmProjects/data_repr_before_prolif
TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"
export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
cd "$S"
python spatial_consensus.py \
  --dense "$R/dense_full" \
  --rows "$S/dense_rows_identity.npy" \
  --cache "$D/fp_emb_notext" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --annotations "$H/Dataset/dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry" \
  --agreement "$S/agreement_map.json" \
  --variance "$S/cell_variance_controls.json" \
  --rsa-frames 300 --rsa-seed 0 \
  --cells "${SC_CELLS:-2}" --max-rows "${SC_ROWS:-800}" \
  --out "$S/spatial_consensus_rehearsal.json" \
  --figure-dir "$S/figures_rehearsal"
echo "exit $?"
