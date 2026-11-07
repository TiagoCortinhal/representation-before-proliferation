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
python width_sweep.py --dense "$R/dense_full" --ladder "$S/ladder_3way" \
  --labels "$D/fp_emb/fp_labels.npz" --pooling native --max-rows 0 --cache "$D/fp_emb_notext" --out "$S/width_sweep.json"
echo "exit $?"
