#!/bin/bash
# Stage C pass 1: ordinal split ONLY, one fully dedicated GPU per config -- no sharing, so each
# job runs at the isolated measured rate (~68-70 min for the full 2000-epoch/task schedule), same
# as scripts/e5_mpi_worker_ordinal.sh's pattern. SLURM_PROCID selects this task's one queue line.
cd "$(dirname "$0")/.."
PYTHON=${NGA_PYTHON:-/global/homes/t/tbalasoo/.conda/envs/SDMContLearn/bin/python}
Q=${NGA_QUEUE_FILE:-scripts/stageC_queue.txt}
LINE_NO=$((SLURM_PROCID + 1))
line=$(grep -v '^#' "$Q" | grep -v '^[[:space:]]*$' | sed -n "${LINE_NO}p")
if [ -z "$line" ]; then
  echo "task $SLURM_PROCID: no line $LINE_NO in $Q, nothing to do"
  exit 0
fi
set -- $line
P=$1; shift
echo "task $SLURM_PROCID -> $P (ordinal only) on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $(date)"
"$PYTHON" "$@" --run_id "$P" > "runs/$P.log" 2>&1
if grep -q "^WALL" "runs/$P.log"; then
  echo "done $P $(date) ordinal split OK, WALL printed"
else
  echo "done $P $(date) ordinal split FAILED (no WALL) -- check runs/$P.log"
fi
