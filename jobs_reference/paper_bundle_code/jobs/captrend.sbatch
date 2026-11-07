#!/bin/bash
#SBATCH --job-name=rf_captrend
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# The two cheap items of 31 Oct: the full-width-vs-150 row for methods, and whether native encoder
# width predicts agreement.
#
# No GPU: Grams and least squares on cached embeddings.
#
# 160G because the full-width arms hold sixteen 12,058 x 12,058 float64 Grams at 1.16 GB each
# (18.6 GB) plus the centred copies for the biased/debiased comparison. One space at a time, freed
# between arms, which is why this is 160G and not 320G.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${CT_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${CT_COMMIT:?set CT_COMMIT to the full hash this job is meant to run}
OUT=${CT_OUT:-$S/capability_trend.json}

cd "$TREE"
ACTUAL=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no | awk 'END {print NR}')
echo "tree    $TREE"
echo "commit  $ACTUAL"
echo "status  $([ "$DIRTY" -eq 0 ] && echo clean || echo DIRTY)"
echo "host    $(hostname)"
echo "space   ${CT_SPACE:-pc150_unwhitened}  draws ${CT_DRAWS:-100000}"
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

# Required for the --capacity parameters axis: it LOADS each encoder to read the zoo's own
# fingerprint. Guarded so a missing checkpoint refuses rather than yielding a short panel.
export FETALCLIP_WEIGHTS=$H/PyCharmProjects/FetalCLIP/FetalCLIP_weights.pt
export MOFO_CODE=$H/PyCharmProjects/us_fms/MOFO
export MOFO_WEIGHTS=$H/PyCharmProjects/us_fms/mofo/mofo_weight_sel.pth
export SD_DIFT_WEIGHTS=$H/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2
export ULTRASAM_WEIGHTS=$H/PyCharmProjects/us_fms/ultrasam_vision_encoder.pt
export USFM_WEIGHTS=$H/PyCharmProjects/USFM/USFM_latest.pth
for V in FETALCLIP_WEIGHTS MOFO_CODE MOFO_WEIGHTS SD_DIFT_WEIGHTS ULTRASAM_WEIGHTS USFM_WEIGHTS; do
  eval "P=\$$V"
  [ -e "$P" ] || { echo "FATAL $V points at $P which does not exist" >&2; exit 78; }
done
python -c 'import numpy; print("numpy", numpy.__version__)'

export PYTHONPATH="$TREE/src:${PYTHONPATH:-}"
python "$S/capability_trend.py" \
  --cache "$D/fp_emb_notext" \
  --calibration-json "$S/procrustes_calibrated.json" \
  --space "${CT_SPACE:-pc150_unwhitened}" \
  --draws "${CT_DRAWS:-100000}" \
  --capacity "${CT_AXIS:-plane_probe}" \
  ${CT_EXCLUDE:+--exclude $CT_EXCLUDE} \
  ${CT_DROPEXT:+--drop-extremes} \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
