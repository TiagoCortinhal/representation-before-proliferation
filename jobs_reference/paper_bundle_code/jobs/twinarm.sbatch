#!/bin/bash
#SBATCH --job-name=rf_twinarm
#SBATCH --mem=240G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# The MATCHED specificity control, ROUTE 1 (Tiago, 1 Nov): mean-pool dense_full on BOTH sides so
# one pooling rule applies throughout, and report it as its own self-consistent arm.
#
# Why not the trained panel's native pooling: no pooled FETAL PLANES twin cache exists, and the
# twins live only as dense maps. For the DINO/ViT families the trained vector is a CLS token, which
# is not in the patch grid at all, so pooling ONLY the twins would differ from the trained side in
# pooling as well as in training -- and the pooling difference would be attributed to training.
# That is the same class of error as the own-twin control this arm replaces.
#
# CONSEQUENCE, stated in the output: the AE-vs-panel values here are NOT section 2.1's and must
# never be spliced into them. The comparator question is about the TREND across rungs, so internal
# consistency is what matters and a sixteen-encoder GPU re-extraction is not worth buying
# comparability of absolute values.
#
# NO GPU: the dense maps are mean-pooled with mmap and streamed in row batches, then everything is
# sklearn PCA, Grams and k-NN on 4,878 rows.
#
# MEMORY: 240G. Thirty-two Grams at 4878^2 float64 = 190 MB each is ~6 GB, plus the mmap windows.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${TA_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${TA_COMMIT:?set TA_COMMIT to the full hash this job is meant to run}
OUT=${TA_OUT:-$S/pooled_twin_arm.json}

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
python "$S/pooled_twin_arm.py" \
  --dense "${TA_DENSE:-$H/PyCharmProjects/data_repr_before_prolif/dense_full}" \
  --ladder "${TA_LADDER:-$S/ladder_3way/autoencoder_ladder.json}" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --twin-suffix="${TA_SUFFIX:--random_s0}" \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
