#!/bin/bash
# Work-shares an arbitrary-length queue file across SLURM_NTASKS tasks (one GPU each): each task
# processes queue lines SLURM_PROCID, SLURM_PROCID+NTASKS, SLURM_PROCID+2*NTASKS, ... so a queue
# longer than the GPU count still runs under a single srun call, one line at a time per task,
# grabbing its next line as soon as it's free -- no wave-boundary stalling between batches.
cd "$(dirname "$0")/.."
PYTHON=${NGA_PYTHON:-/global/homes/t/tbalasoo/.conda/envs/SDMContLearn/bin/python}
Q=${NGA_QUEUE_FILE:-scripts/e7_stageA_queue.txt}
mapfile -t LINES < <(grep -v '^#' "$Q" | grep -v '^[[:space:]]*$')
N=${#LINES[@]}
NTASKS=${SLURM_NTASKS:-1}
i=$SLURM_PROCID
while [ "$i" -lt "$N" ]; do
  line="${LINES[$i]}"
  set -- $line
  P=$1; shift
  echo "task $SLURM_PROCID -> line $i: $P on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $(date)"
  "$PYTHON" "$@" --run_id "$P" > "runs/$P.log" 2>&1
  if grep -q "^WALL" "runs/$P.log"; then
    echo "done $P $(date) OK, WALL printed"
  else
    echo "done $P $(date) FAILED (no WALL) -- check runs/$P.log"
  fi
  i=$((i + NTASKS))
done
