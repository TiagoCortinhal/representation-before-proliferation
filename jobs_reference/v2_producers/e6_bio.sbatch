#!/bin/bash
#SBATCH --job-name=e6_bio
#SBATCH --time=03:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/e6_bio_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; R=$H/PyCharmProjects/data_repr_before_prolif; TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $S
python granularity.py --frame-list "$S/frame_lists/FP_BIOMETRIC_natural.npz" --dense "$R/dense_full_v2" --cache "$D/fp_emb_notext_v2" --labels "$D/fp_emb/fp_labels.npz" --pooling native --partition named5 --boot 2000 --shuffles 200 --levels "patient,plane" --out "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e6_levels_biometric.json" || { echo PRODUCER_FAILED; exit 1; }
python assert_record.py "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e6_levels_biometric.json" || { echo GUARD_FAILED; exit 1; }
echo e6_bio_DONE
