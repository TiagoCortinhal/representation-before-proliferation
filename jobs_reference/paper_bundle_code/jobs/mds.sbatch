#!/bin/bash
#SBATCH --job-name=rf_mds
#SBATCH --mem=240G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Two MDS maps of FORTY representations -- 16 pretrained encoders, 8 autoencoder rungs, 16 untrained
# twins -- on one embedding: (a) orthogonal Procrustes, (b) mutual k-NN. Procrustes has metric
# properties and a CKA-derived distance does not, so only the Procrustes embedding has an
# interpretable stress; the k-NN panel SHOWS the measure disagreement rather than asserting it.
#
# ONE POOLING RULE for both panels: the twins exist only as dense maps, so the trained panel is
# mean-pooled too. Pooling only the twins would make the trained-against-untrained separation partly
# a POOLING difference -- the confound that disqualified the own-twin control.
#
# PROCRUSTES ACROSS MISMATCHED WIDTHS is handled by zero padding, which is PROVABLY inert here:
# zero columns in X add all-zero rows to X^T Y, leaving the nuclear norm unchanged, and add no
# Frobenius mass. The run verifies it at two padding widths and REFUSES on any disagreement.
#
# Stress is reported ON the figure: Kruskal stress-1 plus a Shepard rank correlation, the latter
# because it does not depend on a library stress normalisation convention.
#
# NO GPU. 240G covers forty 4,878 x 4,878 Grams built and freed one at a time plus the mmap windows.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${MD_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${MD_COMMIT:?set MD_COMMIT to the full hash this job is meant to run}
OUT=${MD_OUT:-$S/mds_three_populations.json}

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
python "$S/mds_three_populations.py" \
  --dense "${MD_DENSE:-$H/PyCharmProjects/data_repr_before_prolif/dense_full}" \
  --ladder "${MD_LADDER:-$S/ladder_3way/autoencoder_ladder.json}" \
  --rank-null "${MD_RANKNULL:-$S/rank_matched_null_loo.json}" \
  --figure-dir "${MD_FIGDIR:-$S/figures}" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --twin-suffix="${MD_SUFFIX:--random_s0}" \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
