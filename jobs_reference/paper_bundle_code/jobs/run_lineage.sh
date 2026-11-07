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
export FETALCLIP_WEIGHTS=$H/PyCharmProjects/FetalCLIP/FetalCLIP_weights.pt
export ULTRASAM_WEIGHTS=$H/PyCharmProjects/us_fms/ultrasam_vision_encoder.pt
cd "$S"
python weight_lineage.py
echo "exit $?"
