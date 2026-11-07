#!/bin/bash
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
R=$H/PyCharmProjects/data_repr_before_prolif
TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"; export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
cd "$S"
python frame_maps.py --dense "$R/dense_full" --labels "$D/fp_emb/fp_labels.npz" \
  --frames "${FM_FRAMES:-400}" --draws "${FM_DRAWS:-100}" \
  --out "$S/frame_maps.json" --figure-dir "$S/figures"
echo "exit $?"
