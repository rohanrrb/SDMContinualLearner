#!/bin/bash
# Launches a queue of any length over a fixed-size GPU allocation: --ntasks is capped at the GPU
# count (arg 2, default 16), not the queue length, and e7_mpi_worker.sh stripes the queue across
# those tasks internally. Use this instead of e5_queue_parallel_ordinal.sh whenever the queue is
# longer than the allocation's GPU count.
#
#   ./scripts/e7_queue_parallel.sh scripts/e7_stageA_queue.txt 16
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NGA_QUEUE_FILE=${1:-scripts/e7_stageA_queue.txt}
GPUS=${2:-16}
N=$(grep -v '^#' "$NGA_QUEUE_FILE" | grep -v '^[[:space:]]*$' | wc -l)
echo "launching $N tasks over $GPUS GPUs from $NGA_QUEUE_FILE $(date)"
srun --ntasks="$GPUS" --gpus-per-task=1 ./scripts/e7_mpi_worker.sh
echo "all tasks finished $(date)"
