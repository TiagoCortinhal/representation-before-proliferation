#!/bin/bash
# Rerun of the non-metric comparison with the feasibility test moved onto the solve's OWN
# objective. CPU-only, a SMACOF solve on a 24x24 matrix, so it runs on the login node.
#
# Written as a file and scp'd rather than passed inline: the previous attempt lost
# $ACQAUDIT_DATA to nested quoting and Config refused with an empty cache root.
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
echo "ACQAUDIT_DATA  $ACQAUDIT_DATA"
cd "$S"
python mds_nonmetric_fix.py \
  --mds mds_three_populations.json \
  --restarts 64 \
  --out mds_nonmetric_fix.json \
  --figure-dir figures
echo "exit $?"
