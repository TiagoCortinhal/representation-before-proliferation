#!/bin/bash
#SBATCH --job-name=rf_aeladder
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Capacity ladder of plain convolutional autoencoders, THREE-WAY patient-disjoint.
#
# Why this job exists a second time: the first ladder passed the ANALYSIS rows as the early-stopping
# block, so every rung's weights were selected on the 4,878 frames the agreement is measured on.
# Selection pressure scales with capacity, so that bias is a function of the very axis the trends
# are plotted against -- it can bend a curve, not merely offset it. This run carves early stopping
# out of the TRAINING patients instead, leaving the analysis block identical so the two ladders are
# comparable rung for rung.
#
# AE_AXIS picks the capacity axis. `width` moves the bottleneck at channel multiplier 1; the
# `parameters` axis fixes the bottleneck at AE_FIXED_WIDTH and scales all four convolutional
# channels by one multiplier with DEPTH HELD CONSTANT, bisected onto each AE_TARGETS count.
#
# AE_OUT MUST point into its own directory. The per-rung feature caches are written beside the JSON
# as E_AE<rung>.npy, so reusing the scratch root would overwrite the first ladder's caches -- and
# nothing in this project is deleted or overwritten; superseded material is moved with a WHY.txt.
#
# GPU REQUIRED: six trainings over 7,180-ish 128x128 frames. 96G because the agreement stage builds
# 150-component spaces for all sixteen panel encoders plus the rungs.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${AE_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${AE_COMMIT:?set AE_COMMIT to the full hash this job is meant to run}
OUT=${AE_OUT:-$S/autoencoder_ladder.json}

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
export ACQAUDIT_DATA=${AE_IMAGE_ROOT:-/mnt/beegfs/home/tiago.fernandes/Dataset}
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

# The per-rung feature caches land in the OUT directory, which must exist before the first rung
# finishes training rather than at the end when the JSON is written. A missing directory would cost
# the whole training run at the np.save after the first rung, which is the expensive half.
OUTDIR=$(dirname "$OUT")
mkdir -p "$OUTDIR"
if [ "$OUTDIR" = "$S" ]; then
  echo "FATAL AE_OUT writes into the scratch root, which would overwrite the first ladder's" >&2
  echo "      E_AE*.npy caches. Point AE_OUT at its own subdirectory." >&2
  exit 78
fi
echo "outdir  $OUTDIR"
ls -1 "$OUTDIR" | awk 'END {print "outdir holds " NR " file(s) before this run"}'

python "$S/autoencoder_ladder.py" \
  --cache "$D/fp_emb_notext" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --masks "$D/rev8_masks" \
  --listing "$D/cone_frames_all.json" \
  --frame-cache "$S/ae_frames_128.npy" \
  --cohort FETAL_PLANES \
  --epochs "${AE_EPOCHS:-400}" \
  --patience "${AE_PATIENCE:-15}" \
  --batch "${AE_BATCH:-64}" \
  --device cuda \
  --stop-share "${AE_STOP_SHARE:-0.25}" \
  --axis "${AE_AXIS:-width}" \
  --fixed-width "${AE_FIXED_WIDTH:-64}" \
  ${AE_WIDTHS:+--widths $AE_WIDTHS} \
  ${AE_TARGETS:+--parameter-targets $AE_TARGETS} \
  ${AE_PROBE:+--timing-probe} \
  --out "${AE_OUT:-$S/autoencoder_ladder.json}"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
