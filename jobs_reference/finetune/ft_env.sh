#!/bin/bash
# Shared environment for the fine-tuning sweep. Sourced by every job file.
# Paths recovered from the export lines prior runs of this tree used, 4 Nov 2026.

H=/mnt/beegfs/home/tiago.fernandes
REPO=$H/paper_bundle_20261104
DATA_ISBI=$H/PyCharmProjects/data_paper_ISBI
OUT_DIR=$H/finetune_export

source "$H/miniconda3/etc/profile.d/conda.sh"
conda activate midl_refactor

# ~/.local/lib/python3.10 shadows nothing for this 3.11 env, but a future env change would make
# it bite silently, so it is disabled rather than relied upon.
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO/code/library/src:${PYTHONPATH:-}"
export ACQAUDIT_DATA="$DATA_ISBI"
export ACQAUDIT_CACHE="$DATA_ISBI"

# Family.LOCAL encoders resolve their checkpoints through these. Without them FetalCLIP, MOFO,
# USFM and UltraSAM raise FileNotFoundError before the first batch: 24 of the 90 cells.
export FETALCLIP_WEIGHTS=$H/PyCharmProjects/FetalCLIP/FetalCLIP_weights.pt
export USFM_WEIGHTS=$H/PyCharmProjects/USFM/USFM_latest.pth
export ULTRASAM_WEIGHTS=$H/PyCharmProjects/us_fms/ultrasam_vision_encoder.pt
export MOFO_WEIGHTS=$H/PyCharmProjects/us_fms/mofo/mofo_weight_sel.pth
export MOFO_CODE=$H/PyCharmProjects/us_fms/MOFO
export SD_DIFT_WEIGHTS=$H/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
