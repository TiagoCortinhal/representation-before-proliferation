#!/bin/bash
#SBATCH --job-name=corev2w1
#SBATCH --time=16:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=12
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/corev2w1_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI
TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
cd "$S"
echo "==== PREFLIGHT ===="; bash "$S/v2_preflight.sh" || { echo "PREFLIGHT_FAILED"; exit 9; }
echo "==== WAVE 1 v2 (cache fp_emb_notext_v2, dense_full_v2, --normalise l2 default) ===="
mkdir -p "$S/results_biometric_v2"
python wave1_chain.py --cache "$D/fp_emb_notext_v2" --out-dir "$S/results_biometric_v2"   --out "$S/results_biometric_v2/MANIFEST_wave1_v2.json"
echo "COREV2_WAVE1_DONE $(date +%F_%T)"
