#!/bin/bash
#SBATCH --job-name=inventory
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/inventory_%j.out
set -euo pipefail
H=/mnt/beegfs/home/tiago.fernandes
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
echo "host $(hostname)  started $(date -Is)"
$H/miniconda3/envs/midl_refactor/bin/python $H/jobs_refactor/scratch/build_inventory.py \
  $H/jobs_refactor/scratch/central_index.json \
  $H/jobs_refactor/scratch/inventory/inventory.json
echo "DONE $(date -Is)"
