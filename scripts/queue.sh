#!/bin/bash
# queue.sh <P> <queuefile> : keeps P jobs running. Re-reads <queuefile> whenever a slot frees, so jobs
# can be appended while it runs. Line format: "<run_id> <script> <args...>" ('#' lines ignored).
# A job is started once (ids recorded in <queuefile>.started). Exits when the queue is drained and
# the file holds the line "#END".
cd "$(dirname "$0")/.."
P=$1; Q=$2; S=$Q.started; touch $S
.venv/bin/python scripts/env_lock.py || { echo "env lock failed: fix the environment before queueing"; exit 1; }
while true; do
  running=$(jobs -rp | wc -l)
  if [ $running -lt $P ]; then
    line=$(grep -v '^#' $Q | grep -v '^\s*$' | awk -v S=$S 'BEGIN{while((getline l < S)>0) s[l]=1} !($1 in s)' | head -1)
    if [ -n "$line" ]; then
      echo "${line%% *}" >> $S
      echo "$(date +%H:%M) start ${line%% *}"
      scripts/run_one.sh $line &
      continue
    fi
    if [ $running -eq 0 ] && grep -qx '#END' $Q; then echo "$(date +%H:%M) queue drained"; break; fi
  fi
  sleep 20
done
