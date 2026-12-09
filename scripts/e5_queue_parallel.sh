#!/bin/bash
# 16-GPU parallel variant of scripts/e5_queue.sh: each of the 15 preset-lines in e5_queue.txt gets
# its own GPU via `srun --gpus-per-task=1` (SLURM sets CUDA_VISIBLE_DEVICES per task correctly,
# including across multiple allocated nodes -- plain bash `&` backgrounding cannot do that). Each
# line's 5 splits still share that one assigned GPU (scripts/e5_run_one_preset.sh).
#
# Run inside an interactive allocation with enough GPUs, e.g. on Perlmutter:
#   salloc -N 4 -C gpu --qos interactive --gpus 16 --time 04:00:00 -A m4727
#   ./scripts/e5_queue_parallel.sh                        # the real 15-line queue
#   ./scripts/e5_queue_parallel.sh scripts/e5_smoke_queue.txt   # fast smoke test first (recommended)
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
Q=${1:-scripts/e5_queue.txt}

while IFS= read -r line; do
  [[ "$line" =~ ^#.*$ || -z "${line// }" ]] && continue
  set -- $line
  echo "launching $1 on its own GPU $(date)"
  srun -N1 -n1 --gpus-per-task=1 --exact ./scripts/e5_run_one_preset.sh "$@" &
done < "$Q"
wait
echo "all presets finished $(date)"
