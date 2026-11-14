#!/bin/bash
#SBATCH --job-name=cx_e1pin
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --dependency=afterok:5529831
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/cx_e1pin_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p /mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke
cd $S
python gcca_spectrum.py --frame-list "$S/frame_lists/FETAL_PLANES.npz" --cache "$D/fp_emb_notext_v2" --space-label FETAL_PLANES_biometric --space-variant standardise --rows-from "$S/patient_subsample_20261106.json" --rows-label FETAL_PLANES_biometric --out "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e1_pin1062.json" || { echo PRODUCER_FAILED; exit 1; }
python assert_record.py "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e1_pin1062.json" || { echo GUARD_FAILED; exit 1; }
echo cx_e1pin_DONE
