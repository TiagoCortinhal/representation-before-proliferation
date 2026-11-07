#!/bin/bash
#SBATCH --job-name=ringrsa
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/ringrsa_%j.out
set -euo pipefail
H=/mnt/beegfs/home/tiago.fernandes
export TMPDIR=${SLURM_TMPDIR:-/tmp} OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
echo "host $(hostname)  started $(date -Is)"
$H/miniconda3/envs/midl_refactor/bin/python $H/jobs_refactor/scratch/ring_rsa.py \
  --means $H/jobs_refactor/out/task2_v100s/results/radial_means \
  --commit 1981e6f3c9d45409499e31a07dcd50d1b24da53b --workers 12 \
  --out $H/jobs_refactor/scratch/ring_rsa/ring_rsa.json
echo "DONE $(date -Is)"
