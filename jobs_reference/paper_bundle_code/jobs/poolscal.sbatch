#!/bin/bash
#SBATCH --job-name=rf_poolscal
#SBATCH --mem=160G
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
TREE=${PX_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${PX_COMMIT:?set PX_COMMIT to the full hash this job is meant to run}
OUT=${PX_OUT:-$S/pools_calibrated.json}

cd "$TREE"
ACTUAL=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no | awk 'END {print NR}')
echo "tree    $TREE"
echo "commit  $ACTUAL"
echo "status  $([ "$DIRTY" -eq 0 ] && echo clean || echo DIRTY)"
echo "host    $(hostname)"
echo "check   ${PX_CHECKPAIRS:-3} pairs x ${PX_CHECKROWS:-1500} rows vs vendored reference"
echo "calib   ${PX_ROWS:-600} rows x ${PX_DRAWS:-100} draws  k=${PX_K:-49}  cov ${PX_COV:-0.6}  space ${PX_SPACE:-pc150_unwhitened}"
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
python -c 'import numpy; print("numpy", numpy.__version__)'

export PYTHONPATH="$TREE/src:${PYTHONPATH:-}"
python "$S/pools_calibrated.py" \
  --cache "$D/fp_emb_notext" \
  --rows "${PX_ROWS:-600}" \
  --draws "${PX_DRAWS:-100}" \
  --k "${PX_K:-49}" \
  --coverage "${PX_COV:-0.6}" \
  --space "${PX_SPACE:-pc150_unwhitened}" \
  ${PX_CONDS:+--conditions $PX_CONDS} \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
