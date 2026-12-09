#!/bin/bash
# E5 (NGA): Novelty-Gated Assemblies experiments on the No-pretrain 1k k=10 grid cell (s=500k,
# plus one k=1 cell), 5 splits each. Same structure as scripts/e4_queue.sh: one experiment (5
# jobs, 1 thread each) at a time, from scripts/e5_queue.txt. Waits for the E4 queue to finish
# first so the two overnight batches don't contend for CPU.
# Queue line format: <run_prefix> <python script> <args...>   (split args are added here)
# No new experiment starts after LAST_START.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
Q=scripts/e5_queue.txt; DONE=scripts/e5_queue.done
LAST_START=${LAST_START:-04:45}
touch $DONE
finished() { for f in "$@"; do grep -qE '^WALL|Traceback' "$f" 2>/dev/null && echo x; done | wc -l; }
e4_total=$(grep -v '^#' scripts/e4_queue.txt | grep -v '^\s*$' | wc -l)
while [ "$(grep -c . scripts/e4_queue.done 2>/dev/null || echo 0)" -lt "$e4_total" ]; do sleep 60; done
echo "E4 queue done, starting E5 (NGA) queue $(date)"
while true; do
  line=$(grep -v -x -F -f $DONE $Q | grep -v '^#' | grep -v '^\s*$' | head -1)
  if [ -z "$line" ]; then
    [ "$(date +%H:%M)" \> "$LAST_START" ] && [ "$(date +%H)" -lt 12 ] && { echo "queue empty, past $LAST_START, stopping $(date)"; break; }
    sleep 60; continue
  fi
  if [ "$(date +%H:%M)" \> "$LAST_START" ] && [ "$(date +%H)" -lt 12 ]; then echo "past $LAST_START, not starting: $line"; break; fi
  set -- $line; P=$1; shift
  echo "start $P $(date)"
  pids=()
  for S in none 3 15 27 97; do
    if [ $S = none ]; then id=$P; sa=""; else id=${P}_split$S; sa="--split_seed $S"; fi
    .venv/bin/python "$@" $sa --run_id $id > runs/$id.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  echo "$line" >> $DONE
  echo "done $P $(date) $(grep -h '^WALL' runs/${P}*.log | wc -l)/5 finished"
done
