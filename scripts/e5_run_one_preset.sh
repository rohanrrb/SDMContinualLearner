#!/bin/bash
# Runs one e5_queue.txt line's 5 splits (ordinal + 4 random seeds) in parallel, sharing whatever
# single GPU SLURM assigned to this srun task (see scripts/e5_queue_parallel.sh). Same 5-split
# logic as scripts/e5_queue.sh's inner loop, factored out so it can run as its own srun step.
# Deliberately no `set -e`: with backgrounded jobs + wait, that would exit on the first failing
# split without launching/awaiting the rest, and without reporting which one failed.
# srun spawns a fresh non-interactive shell per task that does not reliably inherit the
# interactively-activated conda env's PATH (it was observed falling back to a different, unrelated
# shared environment entirely). Call the intended env's python by absolute path instead of relying
# on PATH/activation state to survive the srun boundary; override with NGA_PYTHON if your env lives
# somewhere else.
PYTHON=${NGA_PYTHON:-/global/homes/t/tbalasoo/.conda/envs/SDMContLearn/bin/python}
cd "$(dirname "$0")/.."
P=$1; shift
echo "$P on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, python=$PYTHON"
pids=()
for S in none 3 15 27 97; do
  if [ "$S" = none ]; then id=$P; sa=""; else id=${P}_split$S; sa="--split_seed $S"; fi
  "$PYTHON" "$@" $sa --run_id "$id" > "runs/$id.log" 2>&1 &
  pids+=($!)
done
ok=0
for p in "${pids[@]}"; do wait "$p" && ok=$((ok + 1)); done
echo "done $P $(date) $ok/5 splits exited 0, $(grep -h '^WALL' runs/${P}*.log | wc -l)/5 printed WALL"
