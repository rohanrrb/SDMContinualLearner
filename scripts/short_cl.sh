#!/bin/bash
# usage: scripts/short_cl.sh <ckpt> <run_prefix> [epochs_per_task=200]
# Runs ordinal + random splits 3/15/27/97 in parallel, short CL schedule.
cd "$(dirname "$0")/.."
CKPT=$1; PRE=$2; E=${3:-200}
pids=()
.venv/bin/python run_logged.py --seed 0 --load_path "$CKPT" --epochs_per_task $E --run_id ${PRE} > runs/${PRE}.log 2>&1 & pids+=($!)
for S in 3 15 27 97; do
  .venv/bin/python run_logged.py --seed 0 --load_path "$CKPT" --epochs_per_task $E --split_seed $S --run_id ${PRE}_split$S > runs/${PRE}_split$S.log 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for f in runs/${PRE}*.log; do echo "$f $(grep -o 'WALL.*' $f) $(grep -o 'task_end 4.*overall_seen=[0-9.]*' $f | grep -o 'overall_seen=[0-9.]*')"; done
exit $rc
