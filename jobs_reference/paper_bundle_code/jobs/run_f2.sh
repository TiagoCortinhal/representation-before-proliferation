#!/bin/bash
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
python f2_heatmap.py --cache "$D/fp_emb_notext" --labels "$D/fp_emb/fp_labels.npz" \
  --max-rows "${F2_ROWS:-0}" --out "$S/f2_heatmap.json" --figure-dir "$S/figures"
echo "exit $?"
