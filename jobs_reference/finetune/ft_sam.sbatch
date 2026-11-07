#!/bin/bash
# The 18 SAM-family cells. MedSAM 48-53, SAM 66-71, UltraSAM 84-89.
# These carry finetune_batch=1 at side=1024 in the registry, so one epoch is thousands of
# single-image steps at 1024x1024, not the 274 the batch-32 encoders take. Submit this only
# after reading a measured per-epoch time off a probe cell -- see the covering note.
#SBATCH --job-name=ft_sam
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --array=48-53,66-71,84-89%2
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/finetune_export/logs/sam_%a.out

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
