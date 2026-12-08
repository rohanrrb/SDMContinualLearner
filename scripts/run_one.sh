#!/bin/bash
# run_one.sh <run_id> <script> <args...> : one job, 1 thread, log to runs/<run_id>.log; skips finished runs.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
id=$1; shift
if grep -q '^WALL' runs/$id.log 2>/dev/null; then exit 0; fi
.venv/bin/python "$@" --run_id $id > runs/$id.log 2>&1
echo "$(date +%H:%M) done $id $(grep -c '^WALL' runs/$id.log)"
