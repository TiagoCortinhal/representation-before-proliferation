#!/bin/bash
#SBATCH --job-name=cx_bases
#SBATCH --time=00:15:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/cx_bases_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p /mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke
cd $S
python cx_bases.py || { echo BASES_FAILED; exit 1; }
[ -s "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/e1_bases_1062_biometric_v2_canonical_20261109.npz" ] || { echo BASES_MISSING; exit 1; }
echo cx_bases_DONE
