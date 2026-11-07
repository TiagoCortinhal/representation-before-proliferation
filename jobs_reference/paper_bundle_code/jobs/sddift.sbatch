#!/bin/bash
#SBATCH --job-name=rf_sddift
#SBATCH --mem=90G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --array=0-3
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%A_%a.out
#
# SD-DIFT re-extraction, N = 16 per-row-keyed ensemble. Four array tasks of four draws each: one
# draw over 12,058 frames measured 1968 s in the stored provenance, so a task is ~2.2 h and the
# whole ensemble is ~9 GPU-hours. Slicing means a timeout or a preempted task loses four draws
# rather than sixteen, and the combine step refuses unless all sixteen are present exactly once.
#
# Every figure containing SD-DIFT is provisional until the combine lands.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${MP_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${MP_COMMIT:?set MP_COMMIT to the full hash this job is meant to run}

cd "$TREE"
ACTUAL=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no | awk 'END {print NR}')
echo "tree    $TREE"
echo "commit  $ACTUAL"
echo "status  $([ "$DIRTY" -eq 0 ] && echo clean || echo DIRTY)"
echo "host    $(hostname)"
echo "task    ${SLURM_ARRAY_TASK_ID:-none}"
[ "$ACTUAL" = "$EXPECT" ] || { echo "FATAL tree at $ACTUAL, expected $EXPECT" >&2; exit 78; }
[ "$DIRTY" -eq 0 ] || { echo "FATAL dirty tracked files" >&2; exit 78; }

source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"
export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# SD_DIFT_WEIGHTS was MISSING from the first submission and all four array tasks died in seconds
# with "SD_DIFT_WEIGHTS is not set". Value copied from integrity.sbatch, not invented, and the
# existence guard below refuses rather than letting a loader failure read as a short run.
export SD_DIFT_WEIGHTS=$H/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2
[ -e "$SD_DIFT_WEIGHTS" ] || { echo "FATAL SD_DIFT_WEIGHTS points at $SD_DIFT_WEIGHTS which does not exist" >&2; exit 78; }
echo "SD_DIFT_WEIGHTS ok"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PER=4
FROM=$(( SLURM_ARRAY_TASK_ID * PER ))
TO=$(( FROM + PER ))
echo "draws [$FROM, $TO)"

python "$S/sddift_reextract.py" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --cache "$D/fp_emb_notext" \
  --masks "$D/rev8_masks" \
  --listing "$D/cone_frames_all.json" \
  --draws 16 --draw-from "$FROM" --draw-to "$TO" \
  --batch 16 --device cuda \
  --partials "$S/sddift_ensemble" \
  --out "$S/sddift_slice_${FROM}_${TO}.json"
STATUS=$?
echo "exit $STATUS"
[ "$STATUS" -eq 0 ] && echo "SDDIFT_TASK_${SLURM_ARRAY_TASK_ID}_DONE" || echo "SDDIFT_TASK_${SLURM_ARRAY_TASK_ID}_FAILED"
exit $STATUS
