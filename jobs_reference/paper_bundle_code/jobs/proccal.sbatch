#!/bin/bash
#SBATCH --job-name=rf_proccal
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
TREE=${PC_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${PC_COMMIT:?set PC_COMMIT to the full hash this job is meant to run}
OUT=${PC_OUT:-$S/procrustes_calibrated.json}

cd "$TREE"
ACTUAL=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no | awk 'END {print NR}')
echo "tree    $TREE"
echo "commit  $ACTUAL"
echo "status  $([ "$DIRTY" -eq 0 ] && echo clean || echo DIRTY)"
echo "host    $(hostname)"
echo "check   ${PC_CHECKPAIRS:-3} pairs x ${PC_CHECKROWS:-1500} rows vs vendored reference"
echo "calib   ${PC_ROWS:-1500} rows x ${PC_DRAWS:-200} draws   spaces ${PC_SPACES:-both}   measures ${PC_MEASURES:-all four}"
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
python "$S/procrustes_calibrated.py" \
  --cache "$D/fp_emb_notext" \
  --calib-rows "${PC_ROWS:-1500}" \
  --draws "${PC_DRAWS:-200}" \
  ${PC_SPACES:+--spaces $PC_SPACES} \
  ${PC_MEASURES:+--measures $PC_MEASURES} \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
