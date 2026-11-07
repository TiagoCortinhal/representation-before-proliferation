#!/bin/bash
# Checks at one exact tip, on a compute node. TREE and EXPECT_COMMIT are required.
#SBATCH --job-name=tipchecks
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/beegfs/home/tiago.fernandes/jobs_refactor/logs/tipchecks_%j.out
set -uo pipefail
H=/mnt/beegfs/home/tiago.fernandes
TREE=${PINNED_TREE:?set PINNED_TREE}
C=$(cd "$TREE" && git rev-parse HEAD)
D=$(cd "$TREE" && git status --porcelain | awk 'END{print NR}')
echo "tree    $TREE"
echo "commit  $C"
echo "status  $([ "${D:-0}" -eq 0 ] && echo clean || echo DIRTY)"
echo "host    $(hostname)"
echo "job     $SLURM_JOB_ID"
[ "${D:-0}" -eq 0 ] || { echo "ARM_FAILED: dirty worktree"; exit 1; }
if [ "$C" != "${EXPECT_COMMIT:-$C}" ]; then
  echo "ARM_FAILED: tree is at $C, expected ${EXPECT_COMMIT:-}"; exit 1
fi
export ACQAUDIT_DATA=$H/PyCharmProjects/data_paper_ISBI
export ACQAUDIT_CACHE=$H/PyCharmProjects/data_paper_ISBI
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
cd "$TREE"
P="$H/miniconda3/envs/midl_refactor/bin/python"
st=0
for chk in import_closure check_no_pointer_reads check_host_guard check_scripts_run; do
  echo "================ $chk ================"
  PYTHONPATH=src:scripts $P checks/$chk.py 2>&1 | tail -12 || { echo "CHECK_FAILED $chk"; st=1; }
done
# check_required_paths takes --good, an absolute path that EXISTS; omitting it is a harness
# error that argparse reports as a usage failure, not a defect in the tree under test.
echo "================ check_required_paths ================"
PYTHONPATH=src:scripts $P checks/check_required_paths.py --good "$ACQAUDIT_DATA" 2>&1 | tail -12 \
  || { echo "CHECK_FAILED check_required_paths"; st=1; }
echo
[ "$st" -eq 0 ] && echo "ALL_CHECKS_OK $C" || echo "SOME_CHECKS_FAILED $C"
exit $st
