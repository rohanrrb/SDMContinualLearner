#!/bin/bash
# Pass 1: ordinal split only, all 15 presets, one fully dedicated GPU each -- zero sharing, so
# each job runs at the isolated measured rate (~68-70 min for the full 2000-epoch/task schedule),
# not the ~3.9-4h the full 5-split version takes under 5-way GPU sharing. Gives a real (single-seed)
# accuracy number for every preset today; the 4 random-seed splits (for mean+-std) are a separate,
# later pass (scripts/e5_queue_parallel2.sh), since that one does need the full ~4h-sized window.
#
#   ./scripts/e5_queue_parallel_ordinal.sh                              # the real 15-line queue
#   ./scripts/e5_queue_parallel_ordinal.sh scripts/e5_smoke_queue.txt   # smoke test variant
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NGA_QUEUE_FILE=${1:-scripts/e5_queue.txt}
N=$(grep -v '^#' "$NGA_QUEUE_FILE" | grep -v '^[[:space:]]*$' | wc -l)
echo "launching $N ordinal-only tasks from $NGA_QUEUE_FILE $(date)"
srun --ntasks="$N" --gpus-per-task=1 ./scripts/e5_mpi_worker_ordinal.sh
echo "all ordinal tasks finished $(date)"
