#!/bin/bash
# Simpler replacement for e5_queue_parallel.sh: ONE srun call launches all N lines of the queue
# file as parallel tasks, letting SLURM place them across the allocation itself -- instead of a
# bash loop firing off N separate background srun calls (which hit step-creation races: SLURM
# serializes registering new steps per node, so N near-simultaneous separate srun invocations
# contend with each other even when GPUs are free). A single multi-task srun call sidesteps that
# entirely since it's one step, not N competing ones.
#
#   salloc -N 4 -C gpu --qos interactive --gpus 16 --time 04:00:00 -A m4727
#   ./scripts/e5_queue_parallel2.sh                              # the real 15-line queue
#   ./scripts/e5_queue_parallel2.sh scripts/e5_smoke_queue.txt    # fast smoke test first
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NGA_QUEUE_FILE=${1:-scripts/e5_queue.txt}
N=$(grep -v '^#' "$NGA_QUEUE_FILE" | grep -v '^[[:space:]]*$' | wc -l)
echo "launching $N tasks from $NGA_QUEUE_FILE $(date)"
srun --ntasks="$N" --gpus-per-task=1 ./scripts/e5_mpi_worker.sh
echo "all tasks finished $(date)"
