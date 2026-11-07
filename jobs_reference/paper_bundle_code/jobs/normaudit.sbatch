#!/bin/bash
#SBATCH --job-name=rf_normaudit
#SBATCH --mem=240G
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Does the SHARED BASIS survive per-frame intensity normalisation? Four measurements, in order:
# agreement level, basis rotation by principal angles, sharedness spectrum, content ranking last.
# Three of the four involve no probe, no target and no label, which is why they are the stronger
# tests of whether the structure sixteen encoders share is intensity-driven.
#
# RUN ORDER: this is gated behind the ladder retrain. The retrain is the gate on the capacity
# section and takes the GPU; this job takes no GPU and must not be started before it.
#
# THE CONSTRUCTION DETAIL: the brightness target is the ORIGINAL frames brightness in BOTH arms. A
# per-image z-score sets every frame mean to a constant, so a brightness probe on the normalised
# images would be predicting a constant and would read zero for a reason unrelated to the
# representation. The question is whether brightness information SURVIVES in the features after the
# images were equalised. A trivially zero row must not be read as a dramatic collapse.
#
# NO GPU: sklearn PCA, SVD, eigh and logistic regression on cached embeddings.
#
# MEMORY: a Gram is 12,058 x 12,058 float64 = 1.16 GB. The agreement stage caches a linear and an
# RBF Gram for sixteen encoders in ONE arm at a time (~37 GB) and frees the arm before building the
# next; caching both arms at once would be 64 matrices and ~74 GB. 240G covers that plus two sets of
# sixteen 150-component views and the 2400-column spectrum concatenations.
#
# NA_STAGE runs one measurement at a time if a stage needs rerunning, so a smoke is the same script
# and the same command rather than a second code path.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=${NA_TREE:-$H/jobs_refactor/wt_floorarray_20261030}
EXPECT=${NA_COMMIT:?set NA_COMMIT to the full hash this job is meant to run}
OUT=${NA_OUT:-$S/normalisation_audit.json}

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
python "$S/normalisation_audit.py" \
  --cache "$D/fp_emb_notext" \
  --znorm-cache "$D/fp_emb_notext_znorm" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --brightness-cache "$S/brightness_fp_notext.npy" \
  --draws "${NA_DRAWS:-100}" \
  --stage "${NA_STAGE:-all}" \
  --out "$OUT"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
