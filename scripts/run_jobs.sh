#!/bin/bash
# run_jobs.sh <P> <jobfile>... : run every line "<run_id> <script> <args...>" of the job files in
# order, P at a time. Resumable: finished runs (log has WALL) are skipped.
cd "$(dirname "$0")/.."
P=$1; shift
cat "$@" | grep -v '^#' | grep -v '^\s*$' | xargs -P $P -L 1 scripts/run_one.sh
