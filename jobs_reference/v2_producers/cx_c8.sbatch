#!/bin/bash
#SBATCH --job-name=cx_c8
#SBATCH --time=04:00:00
#SBATCH --mem=80G
#SBATCH --cpus-per-task=12
#SBATCH --dependency=afterok:5529832
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/cx_c8_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes; S=$H/jobs_refactor/scratch; D=$H/PyCharmProjects/data_paper_ISBI; TREE=$H/jobs_refactor/wt_floorarray_20261030
source "$H/miniconda3/etc/profile.d/conda.sh"; conda activate midl_refactor 2>/dev/null
export ACQAUDIT_DATA=$D ACQAUDIT_CACHE=$D PYTHONPATH="$TREE/src:$S" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p /mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke
cd $S
python c8_local_linear.py --encoders FetalCLIP SD-DIFT --cache "/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/fp_emb_notext_v2" --labels "/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/fp_emb/fp_labels.npz" --frame-list "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/frame_lists/FP_BIOMETRIC_natural.npz" --p3 "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2_p3split/p3_FP_BIOMETRIC_natural.json" --c5 "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2_p3split/c5_fewshot.json" --e1-spectrum "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e1_FP_BIOMETRIC_natural.json" --e1-bases "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/e1_bases_1062_biometric_v2_canonical_20261109.npz" --out "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke/c8_smoke.json" || { echo SMOKE_FAILED; exit 1; }
python assert_record.py "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/smoke/c8_smoke.json" || { echo SMOKE_GUARD; exit 1; }
python c8_local_linear.py --cache "/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/fp_emb_notext_v2" --labels "/mnt/beegfs/home/tiago.fernandes/PyCharmProjects/data_paper_ISBI/fp_emb/fp_labels.npz" --frame-list "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/frame_lists/FP_BIOMETRIC_natural.npz" --p3 "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2_p3split/p3_FP_BIOMETRIC_natural.json" --c5 "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2_p3split/c5_fewshot.json" --e1-spectrum "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/e1_FP_BIOMETRIC_natural.json" --e1-bases "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/e1_bases_1062_biometric_v2_canonical_20261109.npz" --out "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/c8_local_linear.json" || { echo PRODUCER_FAILED; exit 1; }
python assert_record.py "/mnt/beegfs/home/tiago.fernandes/jobs_refactor/scratch/results_biometric_v2/c8_local_linear.json" || { echo GUARD_FAILED; exit 1; }
echo cx_c8_DONE
