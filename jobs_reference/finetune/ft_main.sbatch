#!/bin/bash
# The 72 cells whose encoders fine-tune at batch 16 or 32.
# Excluded: MedSAM (48-53), SAM (66-71), UltraSAM (84-89) -- side=1024 at finetune_batch=1.
# No --partition: this cluster has no 'gpu' partition, every GPU node is in defaultPartition.
#SBATCH --job-name=ft_main
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-47,54-65,72-83%4
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/finetune_export/logs/main_%a.out

set -euo pipefail
source /mnt/beegfs/home/tiago.fernandes/paper_bundle_20261104/code/jobs/ft_env.sh
mkdir -p "$OUT_DIR/logs"

echo "job   ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "gpu   ${CUDA_VISIBLE_DEVICES:-none}"
echo "start $(date -Is)"

python "$REPO/code/scripts/run_finetune_cell.py" \
  --task-id "$SLURM_ARRAY_TASK_ID" \
  --frame-lists "$REPO/frame_lists" \
  --labels "$REPO/embeddings/pooled/labels" \
  --frozen-cache "$DATA_ISBI/fp_emb_notext" \
  --out-dir "$OUT_DIR"

echo "end   $(date -Is)"
