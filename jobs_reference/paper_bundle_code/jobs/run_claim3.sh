#!/bin/bash
# Items 1 and 2 of the 3 Nov follow-up. CPU only: gram matrices on 4,878 rows and 49-cell
# regressions. Provisional on SD-DIFT, which is one of the sixteen panel members.
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
R=$H/PyCharmProjects/data_repr_before_prolif
TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"
export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
cd "$S"
python claim3_and_area.py \
  --cache "$D/fp_emb_notext" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --latent-ladder "$S/ladder_3way" \
  --param-ladder "$S/ladder_params" \
  --dense "$R/dense_full" \
  --agreement "$S/agreement_map.json" \
  --max-rows "${C3_ROWS:-4878}" \
  --out "$S/claim3_and_area.json" \
  --figure-dir "$S/figures"
echo "exit $?"
