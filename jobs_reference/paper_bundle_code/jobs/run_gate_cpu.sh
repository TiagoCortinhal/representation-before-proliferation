#!/bin/bash
# The GATE, on CPU so it does not compete with the SD-DIFT extraction for GPUs.
#
# Two encoders, two frames, forward + backward. DINOv2 is small; SAM at 1024 is slow on CPU but
# four passes is minutes, not hours. Nothing here touches SD-DIFT, so the gate number is valid
# against the old cache: each encoder's reduction and probe are fitted from its OWN features.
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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
echo "host $(hostname)  device cpu"
cd "$S"
python gradcam_real.py \
  --dense "$R/dense_full" \
  --rows "$S/dense_rows_identity.npy" \
  --cache "$D/fp_emb_notext" \
  --labels "$D/fp_emb/fp_labels.npz" \
  --annotations "$H/Dataset/dataset_ultrasound_online/Large-Scale_Fetal_Head_Biometry" \
  --masks "$D/rev8_masks" \
  --listing "$D/cone_frames_all.json" \
  --classification "$S/classification_maps.json" \
  --plane-maps "$S/maps_plane" \
  --native-maps "$S/maps_native" \
  --encoders "${GC_ENCODERS:-DINOv2,SAM}" \
  --device cpu \
  --out "$S/gradcam_gate.json" \
  --export-maps "$S/maps_gradcam_gate" \
  --figure-dir "$S/figures"
echo "exit $?"
