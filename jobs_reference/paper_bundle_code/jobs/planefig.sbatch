#!/bin/bash
#SBATCH --job-name=rf_planefig
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Two items from the 3 Nov rulings, both CPU-only and both reading stored arrays:
#   (a) F8, the plane-probe counterpart to F6, plus the head-map-against-plane-map correlation
#   (b) the non-metric MDS comparison redone with the two feasibility assertions
#
# No GPU: npz reads, pooling, Pearson and a SMACOF solve on a 24x24 matrix. A --gres request would
# only queue this behind the dense array for nothing.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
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
export ACQAUDIT_DATA=$D
export ACQAUDIT_CACHE=$D
export PYTHONPATH="$TREE/src:$S:${PYTHONPATH:-}"
python -c 'import numpy, sklearn, scipy; print("numpy", numpy.__version__, "sklearn", sklearn.__version__, "scipy", scipy.__version__)'

RC=0

echo "================ (a) F8 plane-map grid + head/plane correlation"
python "$S/plane_figure.py" \
  --plane-maps "$S/maps_plane" \
  --native-maps "$S/maps_native" \
  --classification "$S/classification_maps.json" \
  --mask-arm "$S/mask_probe_grid7_maps.json" \
  --figure-data "$S/figure_data.json" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --annotations "${MP_ANN:-$H/Dataset/dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry}" \
  --cache "$D/fp_emb_notext" \
  --out "$S/plane_figure.json" \
  --figure-dir "$S/figures"
A=$?
echo "(a) exit $A"
[ "$A" -eq 0 ] || RC=1

echo "================ (b) non-metric MDS, with the feasibility assertions"
python "$S/mds_nonmetric_fix.py" \
  --mds "$S/mds_three_populations.json" \
  --restarts 64 \
  --out "$S/mds_nonmetric_fix.json" \
  --figure-dir "$S/figures"
B=$?
echo "(b) exit $B"
[ "$B" -eq 0 ] || RC=1

# The pack runner tests each member's exit code rather than printing it and announcing DONE anyway.
echo "members: a=$A b=$B"
[ "$RC" -eq 0 ] && echo "PLANEFIG_ALL_DONE" || echo "PLANEFIG_FAILED"
exit $RC
