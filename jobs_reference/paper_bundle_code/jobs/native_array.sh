#!/bin/bash
# The native arm, resubmitted as a PER-ENCODER array.
#
# figure_data.py reads `native_arm/<Encoder>.json` and indexes ["results"][name]["whole"], so the
# native arm is sixteen jobs writing sixteen files -- not one job writing one. My first chain
# submission passed MP_OUT=native_arm.json, which would have written a file where a directory is
# read, and figure_data would then have consumed the STALE 3 Nov directory while exiting 0.
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
R=$H/PyCharmProjects/data_repr_before_prolif
COMMIT=10aed6bc32bf319d41803ee929693255ea43b018
ANN=$H/Dataset/dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry
ARCHIVE=$S/superseded/pre_swap_20261104

# archive the stale directory before anything writes into it
[ -d "$S/native_arm" ] && cp -rp "$S/native_arm" "$ARCHIVE/native_arm" 2>/dev/null \
  && echo "archived native_arm/ ($(ls $S/native_arm | wc -l) files)"
mkdir -p "$S/native_arm"

ids=()
for NAME in FetalCLIP DINOv2 DINOv2-B MAE-B Sup-ViT-B CLIP-LAION-B BiomedCLIP RAD-DINO \
            ResNet50 ConvNeXt-B SAM MedSAM USFM UltraSAM MOFO SD-DIFT; do
  id=$(MP_COMMIT=$COMMIT MP_DENSE=$R/dense_full MP_ROWS=$S/dense_rows_identity.npy \
       MP_ANN=$ANN MP_COMPONENTS=whole MP_LOC=4096 MP_ENCODERS="$NAME" \
       MP_OUT="$S/native_arm/$NAME.json" \
       sbatch --parsable --job-name="ch_nat_$NAME" "$S/maskprobe.sbatch")
  ids+=("$id")
  printf '  %-14s %s\n' "$NAME" "$id"
done
echo "${ids[*]}" > "$S/native_array_ids.txt"
DEP=$(IFS=:; echo "${ids[*]}")
echo "all sixteen submitted; figure_data must depend on afterok:$DEP"
echo "$DEP" > "$S/native_dep.txt"
