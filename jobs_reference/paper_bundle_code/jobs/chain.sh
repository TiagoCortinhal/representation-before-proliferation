#!/bin/bash
# THE RECOMPUTE CHAIN. Every paper number rebuilt on the N=16 SD-DIFT cache.
#
# DESIGN: archive the current outputs, then let every stage write to its CANONICAL path.
# The wrappers hard-code their inputs -- figdata reads `$S/native_arm` and
# `$S/mask_probe_grid7.json` by name -- so redirecting outputs to `new_*` would have left every
# downstream stage reading pre-swap inputs while appearing to succeed. Writing canonically and
# archiving the old copies is the only arrangement where the hardcoded paths stay correct.
#
# Nothing is deleted: the pre-swap outputs move to superseded/pre_swap_20261104/ with a WHY.txt,
# per the standing rule.
#
# Each wrapper has its OWN env prefix -- GS_, NA_, FD_, MP_ -- and carries its own commit guard,
# host guard and checkpoint variables. The chain passes the commit and the inputs that are not
# defaulted, and nothing else; reproducing a wrapper's command line by hand is how this fails
# quietly, and an earlier attempt got five of six wrong.
#
# Dependencies are afterok, not afterany, so a stage starts only if its input SUCCEEDED.
#
# NOT IN THIS PASS, by ruling: the MDS dissimilarity matrix (supplementary, on hold, and its
# conclusion rests on a 40% displacement a cache swap cannot reverse).
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
R=$H/PyCharmProjects/data_repr_before_prolif
COMMIT=10aed6bc32bf319d41803ee929693255ea43b018
DENSE=$R/dense_full
ROWS=$S/dense_rows_identity.npy
ANN=$H/Dataset/dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry
ARCHIVE=$S/superseded/pre_swap_20261104

# ---- stage 0: archive, never delete ------------------------------------------------------
mkdir -p "$ARCHIVE"
cat > "$ARCHIVE/WHY.txt" <<'WHY'
Outputs computed BEFORE the SD-DIFT N=16 ensemble was swapped in on 4 Nov 2026 08:47.
SD-DIFT's old features were a function of each frame's position in its extraction batch and moved
~0.093 on pair cosines with batch composition, so every panel-level number here contains one
encoder that is not reproducible. Superseded by the recompute chain of the same day. Kept so the
before-and-after comparison can be made, and because the retired numbers are part of the record.
WHY
for f in gcca_spectrum.json normalisation_audit.json agreement_map.json native_arm.json \
         mask_probe_grid7.json mask_probe_grid7_maps.json classification_maps.json \
         figure_data.json mds_heatmap.json; do
  [ -e "$S/$f" ] && cp -p "$S/$f" "$ARCHIVE/" && echo "archived $f"
done
echo "archive at $ARCHIVE"

ids=()
run () {  # run <label> <sbatch> <dependency|-> <env...>
  local label="$1" file="$2" dep="$3"; shift 3
  local extra=()
  [ "$dep" != "-" ] && extra+=(--dependency=afterok:"$dep")
  local id
  id=$(env "$@" sbatch "${extra[@]}" --job-name="$label" --parsable "$S/$file") || {
    echo "SUBMIT FAILED: $label"; return 1; }
  printf '%-32s %s\n' "$label" "$id"
  ids+=("$id")
  echo "$id"
}

echo
echo "================ submitting"

# ---- A: independent panel-level quantities ----
A1=$(run ch_f1_spectrum  gccaspec.sbatch  - GS_COMMIT=$COMMIT | tail -1)
A2=$(run ch_f3_normalise normaudit.sbatch - NA_COMMIT=$COMMIT | tail -1)

# ---- B: dense-feature agreement ----
B1=$(run ch_agreement agrmap.sbatch - \
      MP_COMMIT=$COMMIT MP_DENSE=$DENSE MP_ROWS=$ROWS MP_ANN=$ANN | tail -1)

# ---- C: the mask probe's arms. The 7x7 WHOLE third cell is already running as 5528467 ----
C1=$(run ch_probe_native maskprobe.sbatch - \
      MP_COMMIT=$COMMIT MP_DENSE=$DENSE MP_ROWS=$ROWS MP_ANN=$ANN \
      MP_COMPONENTS=whole MP_LOC=4096 MP_EXPORT=$S/maps_native \
      MP_OUT=$S/native_arm.json | tail -1)
C2=$(run ch_probe_grid7 maskprobe.sbatch - \
      MP_COMMIT=$COMMIT MP_DENSE=$DENSE MP_ROWS=$ROWS MP_ANN=$ANN \
      MP_COMPONENTS=shared MP_GRID=7 MP_LOC=49 MP_EXPORT=$S/maps_grid7 \
      MP_OUT=$S/mask_probe_grid7.json | tail -1)

# ---- D: the plane classifier ----
D1=$(run ch_classification clsmap.sbatch - \
      MP_COMMIT=$COMMIT MP_DENSE=$DENSE MP_ROWS=$ROWS MP_ANN=$ANN | tail -1)

# ---- E: figure data, then figures, behind both probe arms ----
E1=$(run ch_figure_data figdata.sbatch "${C1}:${C2}" FD_COMMIT=$COMMIT | tail -1)
E2=$(run ch_figures     figures.sbatch "$E1"         FD_COMMIT=$COMMIT | tail -1)

# ---- F: the 16x16 panel-only heatmap ----
F1=$(run ch_heatmap mdsheat.sbatch - FD_COMMIT=$COMMIT | tail -1)

printf '%s\n' "${ids[@]}" > "$S/chain_ids.txt"
echo
echo "chain submitted; ids in $S/chain_ids.txt"
echo "watch: squeue -u tiago.fernandes"
