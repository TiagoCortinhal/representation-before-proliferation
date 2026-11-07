#!/bin/bash
#SBATCH --job-name=rf_maskprobe
#SBATCH --mem=240G
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Ruling 2 of 31 Oct: GCCA recomputed unwhitened on all sixteen encoders. Highest priority after the
# permutation test, and nothing from the archived run is quoted until this lands.
#
# No GPU and no --gres: this is sklearn PCA, SVD and logistic regression on cached embeddings, so a
# GPU request would only queue it behind the dense array. 96G because the single_150 arm concatenates
# 16 x 150 columns over 12,058 rows in float64 and the SVD needs the whole block resident.
#
# MP_ARMS selects which reduction arms run, so the smoke job is the same script and the same
# command with one arm and one fold rather than a second code path.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${MP_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${MP_COMMIT:?set MP_COMMIT to the full hash this job is meant to run}
OUT=${MP_OUT:-$S/dense_mask_probe.json}

cd "$TREE"
ACTUAL=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no | awk 'END {print NR}')
echo "tree    $TREE"
echo "commit  $ACTUAL"
echo "status  $([ "$DIRTY" -eq 0 ] && echo clean || echo DIRTY)"
echo "host    $(hostname)"
echo "masks   $D/rev8_masks   listing $D/cone_frames_all.json"
echo "out     $OUT"
[ "$ACTUAL" = "$EXPECT" ] || { echo "FATAL tree at $ACTUAL, expected $EXPECT" >&2; exit 78; }
[ "$DIRTY" -eq 0 ] || { echo "FATAL dirty tracked files" >&2; exit 78; }

source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor

# Both are REQUIRED, not defaulted: Config refuses a relative data root because the same command
# would mean different things from different directories. Four jobs failed at 11-18 s without them.
export ACQAUDIT_DATA=$D
export ACQAUDIT_CACHE=$D
echo "ACQAUDIT_DATA  $ACQAUDIT_DATA"
echo "ACQAUDIT_CACHE $ACQAUDIT_CACHE"
python -c 'import numpy, sklearn; print("numpy", numpy.__version__, "sklearn", sklearn.__version__)'

export PYTHONPATH="$TREE/src:${PYTHONPATH:-}"
python "$S/dense_mask_probe.py" \
  --dense "${MP_DENSE:?set MP_DENSE}" \
  --rows "${MP_ROWS:?set MP_ROWS}" \
  --cache "${MP_CACHE:-$D/fp_emb_notext}" \
  --labels "${MP_LABELS:-$D/fp_emb/fp_labels.npz}" \
  --annotations "${MP_ANN:-/mnt/beegfs/home/tiago.fernandes/Dataset/dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry}" \
  --cohort "${MP_COHORT:-FETAL_PLANES}" \
  --max-locations "${MP_LOC:-256}" \
  --common-grid "${MP_GRID:-7}" \
  --components "${MP_COMPONENTS:-shared}" \
  ${MP_HC18_MASKS:+--hc18-masks $MP_HC18_MASKS} \
  --hc18-group-by "${MP_HC18_GROUP:-prefix}" \
  ${MP_EXPORT:+--export-maps $MP_EXPORT} \
  --export-count "${MP_EXPORT_COUNT:-2}" \
  ${MP_CEILINGS:+--ceilings $MP_CEILINGS} \
  ${MP_ENCODERS:+--encoders $MP_ENCODERS} \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
