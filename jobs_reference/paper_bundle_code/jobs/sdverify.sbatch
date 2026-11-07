#!/bin/bash
#SBATCH --job-name=rf_sdverify
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Does N = 16 remove the BATCH-COMPOSITION dependence? 24 frames x 16 draws x 4 conditions = 1536
# UNet forwards, so minutes. Runs in parallel with the main extraction: if this fails the main job
# is stopped, and finding that out at minute five rather than hour thirteen is the whole point.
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
[ "$ACTUAL" = "$EXPECT" ] || { echo "FATAL tree at $ACTUAL, expected $EXPECT" >&2; exit 78; }
[ "$DIRTY" -eq 0 ] || { echo "FATAL dirty tracked files" >&2; exit 78; }

source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"
export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SD_DIFT_WEIGHTS=$H/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2
[ -e "$SD_DIFT_WEIGHTS" ] || { echo "FATAL SD_DIFT_WEIGHTS missing at $SD_DIFT_WEIGHTS" >&2; exit 78; }
echo "SD_DIFT_WEIGHTS ok"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python "$S/sddift_verify_batch.py" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --cache "$D/fp_emb_notext" \
  --masks "$D/rev8_masks" \
  --listing "$D/cone_frames_all.json" \
  --frames 24 --draws 16 --batch 16 --device cuda \
  --out "$S/sddift_verify_batch.json"
STATUS=$?
echo "exit $STATUS"
[ "$STATUS" -eq 0 ] && echo "SDVERIFY_PASSED" || echo "SDVERIFY_FAILED_STOP_MAIN_JOB"
exit $STATUS
