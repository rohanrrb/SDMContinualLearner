#!/bin/bash
# Pass 2: the remaining 4 random-seed splits (3/15/27/97), one dedicated GPU per config, each
# GPU running its config's 4 splits in parallel (shared on that one GPU).
#
#   salloc --nodes 1 --time 04:00:00 -C gpu --account m524... -q interactive \
#          --ntasks-per-node=4 --gpus-per-node=4
#   ./scripts/stageC_launch_rest.sh
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NGA_QUEUE_FILE=${1:-scripts/stageC_queue.txt}
N=$(grep -v '^#' "$NGA_QUEUE_FILE" | grep -v '^[[:space:]]*$' | wc -l)
echo "launching $N tasks (splits 3/15/27/97 shared per GPU) from $NGA_QUEUE_FILE $(date)"
srun --ntasks="$N" --gpus-per-task=1 ./scripts/stageC_mpi_worker_rest.sh
echo "all tasks finished $(date)"
