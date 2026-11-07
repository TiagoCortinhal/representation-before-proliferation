#!/bin/bash
#SBATCH --job-name=rf_embnorm
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Ruling 2 of 31 Oct: GCCA recomputed unwhitened on all sixteen encoders. Highest priority after the
# permutation test, and nothing from the archived run is quoted until this lands.
#
# GPU REQUIRED: this re-runs the encoders over 12,058 frames. 5.41 GPU h at the measured rates.
# GPU request would only queue it behind the dense array. 96G because the single_150 arm concatenates
# 16 x 150 columns over 12,058 rows in float64 and the SVD needs the whole block resident.
#
# EN_ARMS selects which reduction arms run, so the smoke job is the same script and the same
# command with one arm and one fold rather than a second code path.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${EN_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${EN_COMMIT:?set EN_COMMIT to the full hash this job is meant to run}
OUT=${EN_OUT:-$S/embed_normalised_stats.json}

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
# ACQAUDIT_DATA is the IMAGE root here, not the cache root: `paths.cohort_root()` resolves
# `data_root()/FETAL_PLANES_ZENODO`, and the frames live under ~/Dataset while the caches live
# under data_paper_ISBI. Setting both to the cache root made the cohort loader look for
# FETAL_PLANES_DB_data.csv inside data_paper_ISBI and fail at 18 s.
export ACQAUDIT_DATA=${EN_IMAGE_ROOT:-/mnt/beegfs/home/tiago.fernandes/Dataset}
export ACQAUDIT_CACHE=$D
echo "ACQAUDIT_DATA  $ACQAUDIT_DATA"
echo "ACQAUDIT_CACHE $ACQAUDIT_CACHE"

# The six checkpoint env vars. WITHOUT THESE, `build()` reports a per-encoder failure and carries
# on, so the run would quietly produce 15 of 16 or fewer -- the same silent-drop class as the GCCA
# existence filter that published 15 encoders. Values taken from the existing extraction scripts,
# not invented. The guard below REFUSES rather than extracting a short panel.
export FETALCLIP_WEIGHTS=$H/PyCharmProjects/FetalCLIP/FetalCLIP_weights.pt
export MOFO_CODE=$H/PyCharmProjects/us_fms/MOFO
export MOFO_WEIGHTS=$H/PyCharmProjects/us_fms/mofo/mofo_weight_sel.pth
export SD_DIFT_WEIGHTS=$H/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2
export ULTRASAM_WEIGHTS=$H/PyCharmProjects/us_fms/ultrasam_vision_encoder.pt
export USFM_WEIGHTS=$H/PyCharmProjects/USFM/USFM_latest.pth
for V in FETALCLIP_WEIGHTS MOFO_CODE MOFO_WEIGHTS SD_DIFT_WEIGHTS ULTRASAM_WEIGHTS USFM_WEIGHTS; do
  eval "P=\$$V"
  [ -e "$P" ] || { echo "FATAL $V points at $P which does not exist" >&2; exit 78; }
  echo "$V ok"
done
python -c 'import numpy, sklearn; print("numpy", numpy.__version__, "sklearn", sklearn.__version__)'

export PYTHONPATH="$TREE/src:${PYTHONPATH:-}"
python "$S/embed_normalised.py" \
  --cohort FETAL_PLANES \
  --masks "$D/rev8_masks" \
  --frames "$D/cone_frames_all.json" \
  --out "${EN_CACHE:-$D/fp_emb_notext_znorm}" \
  --device cuda \
  --stats-out "$S/embed_normalised_stats.json"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
