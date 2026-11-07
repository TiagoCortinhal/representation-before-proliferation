#!/bin/bash
#SBATCH --job-name=sttrans
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/sttrans_%j.out
set -euo pipefail
H=/mnt/beegfs/home/tiago.fernandes
export TMPDIR=${SLURM_TMPDIR:-/tmp} OMP_NUM_THREADS=16 PYTHONNOUSERSITE=1
echo "host $(hostname)  started $(date -Is)"
$H/miniconda3/envs/ageus/bin/python $H/PyCharmProjects/tmp/midl_mds/env_probe.py \
  > $H/jobs_refactor/scratch/stitch_transfer.json.provenance.json
$H/miniconda3/envs/ageus/bin/python $H/jobs_refactor/scratch/stitch_transfer.py \
  --cache $H/PyCharmProjects/data_repr_before_prolif/fp_emb_notext \
  --untrained $H/PyCharmProjects/data_repr_before_prolif/baselines_r105_part2/rand \
  --labels $H/PyCharmProjects/data_repr_before_prolif/fp_emb/fp_labels.npz \
  --audit $H/PyCharmProjects/release_0dbaf60 \
  --core $H/PyCharmProjects/tmp/midl_mds \
  --out $H/jobs_refactor/scratch/stitch_transfer.json
echo "DONE $(date -Is)"
