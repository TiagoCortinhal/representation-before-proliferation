#!/bin/bash
#SBATCH --job-name=cx_rtd
#SBATCH --time=03:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --dependency=afterok:5529833
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/cx_rtd_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p /mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke
cd $S
python rtd_pairs.py --pin-space "$S/spaces/FETAL_PLANES_biometric__standardise.npz" --mix-space "$S/spaces/FP_BIOMETRIC_natural__standardise.npz" --pixels-from "$S/export_features_1062_biometric_20261107.npz" --e3-pin-json "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e3_pin1062.json" --e2-natural-json "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e2_FP_BIOMETRIC_natural.json" --trials 1 --out "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke/rtd_smoke.json" || { echo SMOKE_FAILED; exit 1; }
python assert_record.py "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke/rtd_smoke.json" || { echo SMOKE_GUARD; exit 1; }
python rtd_pairs.py --pin-space "$S/spaces/FETAL_PLANES_biometric__standardise.npz" --mix-space "$S/spaces/FP_BIOMETRIC_natural__standardise.npz" --pixels-from "$S/export_features_1062_biometric_20261107.npz" --e3-pin-json "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e3_pin1062.json" --e2-natural-json "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e2_FP_BIOMETRIC_natural.json" --out "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/rtd_pairs.json" || { echo PRODUCER_FAILED; exit 1; }
python assert_record.py "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/rtd_pairs.json" || { echo GUARD_FAILED; exit 1; }
echo cx_rtd_DONE
