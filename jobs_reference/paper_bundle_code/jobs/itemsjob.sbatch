#!/bin/bash
#SBATCH --job-name=rf_items
#SBATCH --mem=180G
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Items 1-3 of the 3 Nov follow-up ruling. Both CPU: a SMACOF null on a 24x24 matrix, and a
# streamed per-cell variance pass over the dense caches. No GPU and no --gres.
#
# Memory is for the variance pass: each chunk is 200 frames of a native grid before pooling, and
# SAM's is 200 x 64 x 64 x 256 in float32.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
R=$H/PyCharmProjects/data_repr_before_prolif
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
python -c 'import numpy, sklearn, scipy; print("numpy", numpy.__version__, "sklearn", sklearn.__version__, "scipy", scipy.__version__)'

RC=0

echo "================ items 1 and 2: matched-restart stress null, AE2 on raw dissimilarities"
python "$S/mds_followups.py" \
  --mds "$S/mds_three_populations.json" \
  --restarts 64 --low-restarts 8 --draws 200 \
  --out "$S/mds_followups.json" \
  --figure-dir "$S/figures"
A=$?
echo "(1+2) exit $A"
[ "$A" -eq 0 ] || RC=1

echo "================ item 3: per-cell variance floor, with radial and spatial arms"
python "$S/cell_variance_controls.py" \
  --agreement "$S/agreement_map.json" \
  --dense "$R/dense_full" \
  --rows "$S/dense_rows_identity.npy" \
  --frames "${MP_VAR_FRAMES:-2000}" \
  --floor 0.01 \
  --out "$S/cell_variance_controls.json" \
  --figure-dir "$S/figures"
B=$?
echo "(3) exit $B"
[ "$B" -eq 0 ] || RC=1

# The runner TESTS each member's exit code rather than printing it and announcing DONE anyway.
echo "members: items12=$A item3=$B"
[ "$RC" -eq 0 ] && echo "ITEMS_ALL_DONE" || echo "ITEMS_FAILED"
exit $RC
