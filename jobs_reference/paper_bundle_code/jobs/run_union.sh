#!/bin/bash
# The union-criterion variance exclusion. Seconds of CPU: it reuses the stored variance map and
# only recomputes the spatial nulls.
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"
export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
cd "$S"
python variance_union_arm.py \
  --agreement "$S/agreement_map.json" \
  --variance "$S/cell_variance_controls.json" \
  --out "$S/variance_union_arm.json"
echo "exit $?"
