#!/bin/bash
# Stage C pass 2: the 4 random-seed splits (3/15/27/97) only -- ordinal was already done in pass
# 1. SLURM_PROCID selects this task's one queue line (one config); its GPU runs that config's 4
# remaining splits as parallel background processes sharing the one GPU (less contention than
# e5's 5-way sharing, so this should finish inside the same ~4h window with room to spare).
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
echo "task $SLURM_PROCID -> $P (splits 3/15/27/97) on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $(date)"
pids=()
for S in 3 15 27 97; do
  "$PYTHON" "$@" --split_seed "$S" --run_id "${P}_split${S}" > "runs/${P}_split${S}.log" 2>&1 &
  pids+=($!)
done
ok=0
for p in "${pids[@]}"; do wait "$p" && ok=$((ok + 1)); done
echo "done $P $(date) $ok/4 splits exited 0, $(grep -h '^WALL' runs/${P}_split*.log 2>/dev/null | wc -l)/4 printed WALL"
