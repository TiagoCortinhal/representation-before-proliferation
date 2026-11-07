#!/bin/bash
# Real-backprop Grad-CAM on the plane classifier. GPU: one image at a time, forward + backward
# through the encoder, so memory is dominated by SAM at 1024 rather than by batch size.
#
# GC_ENCODERS selects a subset for the smoke run; empty means all sixteen.
set -uo pipefail

H=/mnt/beegfs/home/tiago.fernandes
S=$H/jobs_refactor/scratch
D=$H/PyCharmProjects/data_paper_ISBI
TREE=$H/jobs_refactor/wt_floorarray_20261030

source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor
export ACQAUDIT_DATA="$D"
export ACQAUDIT_CACHE="$D"
export PYTHONPATH="$TREE/src:$S"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "host $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

cd "$S"
python gradcam_real.py \
  --dense "${GC_DENSE:?set GC_DENSE}" \
  --rows "${GC_ROWS:?set GC_ROWS}" \
  --cache "$D/fp_emb_notext" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --annotations "$H/Dataset/dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry" \
  --masks "$D/rev8_masks" \
  --listing "$D/cone_frames_all.json" \
  --classification "$S/classification_maps.json" \
  --plane-maps "$S/maps_plane" \
  --native-maps "$S/maps_native" \
  --encoders "${GC_ENCODERS:-}" \
  --device cuda \
  --out "${GC_OUT:-$S/gradcam_real.json}" \
  --export-maps "${GC_EXPORT:-$S/maps_gradcam}" \
  --figure-dir "$S/figures"
echo "exit $?"
