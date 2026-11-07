#!/bin/bash
#SBATCH --job-name=rf_archperm
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/%x_%j.out
#
# Ruling 1 of 31 Oct: test the block comparison with a permutation over the ASSIGNMENT of encoders
# to architecture groups, not a two-sample test, because the pairs share encoders.
#
# No GPU and no --gres on purpose. This relabels a 120-row table that corrected_matrix.json already
# holds; it loads no cache and builds no Gram, so asking for a GPU would queue behind the dense
# array for nothing. 100,000 draws of a 16-element permutation is seconds of CPU.
#
# No commit guard either, and that is a deliberate exception rather than an oversight: the script
# imports nothing from the repo, so there is no tree whose state could change its result. Its only
# input is the JSON, whose own provenance block records the commit that produced it.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch

echo "host    $(hostname)"
echo "input   $S/corrected_matrix.json"
md5sum "$S/corrected_matrix.json"

source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
python -c 'import numpy; print("numpy", numpy.__version__)'

python "$S/arch_permutation.py" \
  --matrix-json "$S/corrected_matrix.json" \
  --draws 100000 \
  --seed 0 \
  --out "$S/arch_permutation.json"
STATUS=$?
echo "exit $STATUS"
exit $STATUS
