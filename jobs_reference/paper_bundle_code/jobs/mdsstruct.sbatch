#!/bin/bash
#SBATCH --job-name=rf_mdsstruct
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Assemble every number the five figures draw into ONE JSON, so the plotting scripts do no science.
# A figure script that loads caches and computes similarities is a figure script that can disagree
# with the table beside it.
#
# One quantity genuinely had to be computed here: F3(a) draws the panel as a band in
# (competence, agreement) space, and per-encoder PANEL agreement -- each encoder against the other
# fifteen -- was only ever stored as a panel-wide mean. It is computed on the ladder's own 4,878
# analysis rows at the ladder's own k so the band and the ladder curves sit on identical data.
#
# NO GPU. 96G covers sixteen 4,878 x 4,878 float64 Grams at 190 MB each plus the 150-component
# views.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${FD_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${FD_COMMIT:?set FD_COMMIT to the full hash this job is meant to run}
OUT=${FD_OUT:-$S/figure_data.json}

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
python "$S/mds_structure.py" \
  --mds "$S/mds_three_populations.json" \
  --rsa-native "$S/rsa_native.json" \
  --rsa-mds "$S/rsa_mds.json" \
  --figure-data "$S/figure_data.json" \
  --ceilings "$S/grid_ceilings.json" \
  --shared "$S/shared_space_mds.json" \
  --figure-dir "$S/figures" \
  --out "$S/mds_structure.json"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
