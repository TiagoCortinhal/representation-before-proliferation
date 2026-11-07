#!/bin/bash
# One GPU worker. Takes a stride of the task list and runs its cells in sequence.
#
# Why a strided worker rather than a SLURM array: the `regular` QOS allows 50 submitted jobs,
# 10 running and gres/gpu=4 per user, and a 72-element array is refused outright with
# QOSMaxSubmitJobPerUserLimit. Four workers use four submit slots and exactly the GPU cap, and
# need no second submission once the first chunk drains.
#
# Usage: ft_worker.sh <worker-index> <worker-count> <task-id>...
# Re-running is free: run_finetune_cell.py skips a cell whose JSON and four embeddings exist.

set -uo pipefail

INDEX=$1; shift
COUNT=$1; shift
TASKS=("$@")

source /mnt/beegfs/home/tiago.fernandes/paper_bundle_20261104/code/jobs/ft_env.sh

mine=()
for i in "${!TASKS[@]}"; do
  if [ $((i % COUNT)) -eq "$INDEX" ]; then mine+=("${TASKS[$i]}"); fi
done

echo "worker  $INDEX of $COUNT on $(hostname), gpu ${CUDA_VISIBLE_DEVICES:-none}"
echo "cells   ${#mine[@]}: ${mine[*]}"
echo "start   $(date -Is)"

ok=0; failed=()
for t in "${mine[@]}"; do
  echo "######## task $t  $(date -Is)"
  if python "$REPO/code/scripts/run_finetune_cell.py" --task-id "$t" --out-dir "$OUT_DIR"; then
    ok=$((ok + 1))
  else
    echo "TASK_FAILED $t (exit $?)"
    failed+=("$t")
  fi
done

echo "end     $(date -Is)"
echo "WORKER_SUMMARY index=$INDEX done=$ok failed=${#failed[@]} failed_ids=${failed[*]:-none}"
if [ ${#failed[@]} -gt 0 ]; then echo "WORKER_FAILED"; exit 1; fi
echo "WORKER_DONE"
