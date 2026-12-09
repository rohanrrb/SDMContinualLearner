#!/bin/bash
# One task of a single srun --ntasks=N launch (scripts/e5_queue_parallel.sh). SLURM sets
# SLURM_PROCID per task and handles all node/GPU placement itself -- this script just picks
# "its" line of the queue file by line number and runs that line's 5 splits sharing the one
# GPU SLURM gave this task.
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
echo "task $SLURM_PROCID -> $P on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, python=$PYTHON"
pids=()
for S in none 3 15 27 97; do
  if [ "$S" = none ]; then id=$P; sa=""; else id=${P}_split$S; sa="--split_seed $S"; fi
  "$PYTHON" "$@" $sa --run_id "$id" > "runs/$id.log" 2>&1 &
  pids+=($!)
done
ok=0
for p in "${pids[@]}"; do wait "$p" && ok=$((ok + 1)); done
echo "done $P $(date) $ok/5 splits exited 0, $(grep -h '^WALL' runs/${P}*.log | wc -l)/5 printed WALL"
