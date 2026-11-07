#!/bin/bash
#SBATCH --job-name=rf_ranknull
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# THE RANK-MATCHED NULL. Gate on the project's strongest claim: inside-share 0.8611 for a
# two-dimensional autoencoder bottleneck against the panel LOO interval [0.4649, 0.7733]. Widths 2
# and 4 are the narrowest rungs and so the most rank-advantaged; this is where the bound bites.
#
# It replaces a DEFECTIVE control. autoencoder_ladder.py draws qr(normal(size=(4878, 37))) -- a
# random 37-dimensional subspace of the FULL row space -- which captures ~37/4878 = 0.0076 of any
# object and duly reads 0.0065-0.0075 at every rung. That number is the ambient dimension, not a
# rank-matched control, so the +0.85 margins built on it are uninformative.
#
# Three ambients, primary is nested_150: a 150-dimensional space built to CONTAIN the true shared
# basis, with the nulls drawn as random 37-of-150 inside it. The expectation is 37/150 for every
# rung, but the SPREAD across draws grows as the rung gets narrower, and that spread is the rank
# advantage. full_row_space is kept at 200 draws as a demonstration of the defect, not as a gate.
#
# NO GPU: SVD, QR and matrix products on cached embeddings.
#
# MEMORY: the null bases are drawn ONCE and shared across all 26 subjects, and each subject is
# projected into the ambient once so a draw costs 37 x d x width rather than 4878 x d x 37. The
# resident draws are ~1.4 GB (panel_span) + 89 MB (nested) + 0.3 GB (demonstration).
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${RN_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${RN_COMMIT:?set RN_COMMIT to the full hash this job is meant to run}
OUT=${RN_OUT:-$S/rank_matched_null.json}

cd "$TREE"
ACTUAL=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no | awk 'END {print NR}')
echo "tree    $TREE"
echo "commit  $ACTUAL"
echo "status  $([ "$DIRTY" -eq 0 ] && echo clean || echo DIRTY)"
echo "host    $(hostname)"
echo "out     $OUT"
[ "$ACTUAL" = "$EXPECT" ] || { echo "FATAL tree at $ACTUAL, expected $EXPECT" >&2; exit 78; }
[ "$DIRTY" -eq 0 ] || { echo "FATAL dirty tracked files" >&2; exit 78; }

source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor

# Both REQUIRED, not defaulted: Config refuses a relative data root because the same command would
# mean different things from different directories.
export ACQAUDIT_DATA=$D
export ACQAUDIT_CACHE=$D
echo "ACQAUDIT_DATA  $ACQAUDIT_DATA"
python -c 'import numpy, sklearn; print("numpy", numpy.__version__, "sklearn", sklearn.__version__)'

export PYTHONPATH="$TREE/src:${PYTHONPATH:-}"
python "$S/rank_matched_null.py" \
  --cache "$D/fp_emb_notext" \
  --ladder "${RN_LADDER:-$S/ladder_3way/autoencoder_ladder.json}" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --draws "${RN_DRAWS:-2000}" \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
