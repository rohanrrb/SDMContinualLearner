#!/bin/bash
# Pass 1 worker: ordinal split ONLY, one preset per task, running alone on its assigned GPU --
# no internal 5-way backgrounding, so no sharing/contention at all. One task of a single
# srun --ntasks=N launch (scripts/e5_queue_parallel_ordinal.sh); SLURM sets SLURM_PROCID per task
# and picks the GPU, this script just picks "its" line of the queue file by line number.
cd "$(dirname "$0")/.."
PYTHON=${NGA_PYTHON:-/global/homes/t/tbalasoo/.conda/envs/SDMContLearn/bin/python}
Q=${NGA_QUEUE_FILE:-scripts/e5_queue.txt}
LINE_NO=$((SLURM_PROCID + 1))
line=$(grep -v '^#' "$Q" | grep -v '^[[:space:]]*$' | sed -n "${LINE_NO}p")
if [ -z "$line" ]; then
  echo "task $SLURM_PROCID: no line $LINE_NO in $Q, nothing to do"
  exit 0
fi
set -- $line
P=$1; shift
echo "task $SLURM_PROCID -> $P (ordinal only) on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
"$PYTHON" "$@" --run_id "$P" > "runs/$P.log" 2>&1
if grep -q "^WALL" "runs/$P.log"; then
  echo "done $P $(date) ordinal split OK, WALL printed"
else
  echo "done $P $(date) ordinal split FAILED (no WALL) -- check runs/$P.log"
fi
