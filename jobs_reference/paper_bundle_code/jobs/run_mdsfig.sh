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
python mds_figure_final.py \
  --mds "$S/mds_three_populations.json" \
  --structure "$S/mds_structure.json" \
  --followups "$S/mds_followups.json" \
  --bootstrap "$S/mds_bootstrap.json" \
  --draws 5000 \
  --out "$S/mds_figure_final.json" \
  --figure-dir "$S/figures"
echo "exit $?"
