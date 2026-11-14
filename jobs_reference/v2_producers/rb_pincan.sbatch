#!/bin/bash
#SBATCH --job-name=rb_pincan
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/rb_pincan_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" CUDA_VISIBLE_DEVICES=""
cd $S
python rebuild_pin_canon.py || { echo PRODUCER_FAILED; exit 1; }
python assert_record.py "$S/results_biometric_v2/primary_space_pin_canonical.json" || { echo GUARD_FAILED; exit 1; }
python cert_space.py --space "$S/spaces/FETAL_PLANES_biometric__standardise.npz" --label FP_pin_canonical --out "$S/results_biometric_v2/cert_space_pin_canonical.json" || { echo NOT_V2; exit 1; }
echo rb_pincan_DONE
