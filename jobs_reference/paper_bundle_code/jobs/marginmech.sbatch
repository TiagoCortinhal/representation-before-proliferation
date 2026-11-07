#!/bin/bash
#SBATCH --job-name=rf_marginmech
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# BLOCKER on section 1.2. The scanner and operator margins agree to 2e-6 (0.165407 vs 0.165409)
# while the levels differ by 0.029 and the two probes are fitted on 12,058 and 8,787 rows at
# different accuracies. Nesting predicts similar margins, not six-decimal agreement between probes
# fitted on different data. Tiago's reading: that pattern means a shared array, not a shared cause.
#
# Three checks in one job, because they share the subspace construction and it is the expensive
# part: (1) is the random control the same object / the same values across the two targets, and are
# the ROW MASKS identical; (2) are the two label vectors distinguishable as partitions; (3) the
# named check, operator restricted to the one scanner hosting two operators.
#
# PREDICTION RECORDED BEFORE THE RUN, and it is in the script's own docstring so it reaches the JSON:
# both arms land near chance on the within-scanner split. If both come out WELL ABOVE chance the
# 1e-6 agreement has no mechanism and is a DEFECT.
#
# No GPU: sklearn PCA, SVD and logistic regression on cached embeddings. 96G because the shared
# basis concatenates 16 x 150 columns over 12,058 rows in float64 and the SVD needs it resident.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${MM_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${MM_COMMIT:?set MM_COMMIT to the full hash this job is meant to run}
OUT=${MM_OUT:-$S/margin_mechanism.json}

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
python "$S/margin_mechanism.py" \
  --cache "$D/fp_emb_notext" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --reseeds "${MM_RESEEDS:-4}" \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
