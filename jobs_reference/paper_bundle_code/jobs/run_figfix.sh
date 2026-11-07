#!/bin/bash
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"; export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
cd "$S"
echo "---- F1 sharedness spectrum (regenerating: the PNG on disk predates the script)"
python gcca_spectrum.py --cache "$D/fp_emb_notext" --labels "$D/fp_emb/fp_labels.npz" \
  --draws 100 --figure-prefix "$S/figures/f1" --out "$S/gcca_spectrum_fresh.json"
echo "f1 exit $?"
echo "---- heatmap, widened margin"
python mds_heatmap.py --mds "$S/mds_three_populations.json" \
  --structure "$S/mds_structure.json" \
  --out "$S/mds_heatmap_fresh.json" --figure-dir "$S/figures"
echo "heatmap exit $?"
