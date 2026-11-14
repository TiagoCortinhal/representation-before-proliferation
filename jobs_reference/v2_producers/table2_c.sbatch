#!/bin/bash
#SBATCH --job-name=table2_c
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/table2_c_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; R=$H/PyCharmProjects/data_repr_before_prolif; TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $S
python table2_published.py --e2 "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e2_FP_BIOMETRIC_natural.json" --e3 "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e3_pin1062.json" --cache "$D/fp_emb_notext_v2" --out "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2_wave2/table2_published.json" || { echo PRODUCER_FAILED; exit 1; }
python assert_record.py "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2_wave2/table2_published.json" || { echo GUARD_FAILED; exit 1; }
echo table2_c_DONE
