#!/bin/bash
# Pass 1: ordinal only, one dedicated GPU per config (4 lines -> 4 GPUs, one node).
#
#   salloc --nodes 1 --time 01:00:00 -C gpu --account m524... -q interactive \
#          --ntasks-per-node=4 --gpus-per-node=4
#   ./scripts/stageC_launch_ordinal.sh
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NGA_QUEUE_FILE=${1:-scripts/stageC_queue.txt}
N=$(grep -v '^#' "$NGA_QUEUE_FILE" | grep -v '^[[:space:]]*$' | wc -l)
echo "launching $N ordinal-only tasks from $NGA_QUEUE_FILE $(date)"
srun --ntasks="$N" --gpus-per-task=1 ./scripts/stageC_mpi_worker_ordinal.sh
echo "all ordinal tasks finished $(date)"
