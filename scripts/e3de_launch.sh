#!/bin/bash
# Evaluation-grid cells Pretrain 1k k=1 (E3d) and No-pretrain 1k k=1, s=500k (E3e).
# Everything not named below is identical to E1 / E3c (1K neurons, GABA_SWITCH_ACT_BIN, s=500k,
# 300 pre-training epochs, CL: SGD lr 0.05, batch 128, 2,000 epochs/task, seed 0, 5 splits).
#   E3d: pre-trained k=1  (pretrain.py --k 1, then CL --k 1)   vs E1  (k=10): only k differs
#   E3e: no-pretrain k=1, s=500k                                vs E3c (k=10): only k differs
# Order: E3e starts when the No-pretrain 1k k=10 (E3c) runs finish. E3d pre-training starts when
# the whole E3 batch is done (or killed) and runs with 10 threads: single-threaded under load it
# took ~150-270 s/epoch vs ~52 s for E1's pre-training. E3d CL starts when its pre-training ends.
cd "$(dirname "$0")/.."
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PRETRAIN_THREADS=10   # 15-core Mac: leaves 5 cores for the five E3e jobs
SPLITS="none 3 15 27 97"
cl() { # <run_prefix> <extra args...>
  local P=$1; shift
  for S in $SPLITS; do
    if [ $S = none ]; then id=$P; sa=""; else id=${P}_split$S; sa="--split_seed $S"; fi
    .venv/bin/python run_logged.py --seed 0 $sa "$@" --run_id $id > runs/$id.log 2>&1 &
    pids+=($!)
  done
}
# a run counts as finished when its log has WALL/an error, or has not been written for 5 min (killed)
finished() { local now=$(date +%s); for f in "$@"; do
  if grep -qE '^WALL|Traceback|^(Error|Killed)' "$f" 2>/dev/null || [ $(( now - $(stat -f %m "$f") )) -ge 300 ]; then echo x; fi
  done | wc -l; }

# E3d: pre-train with k=1 (same as E1's pretrain.py call except --k), then CL from that checkpoint.
# --k 1 must be passed to run_logged.py: CLI kwargs override the checkpoint's k_min (default 10).
e3d() {
  local CK=pretrained/SDM_1K_k1_ImageNet32_s0.ckpt pids=()
  while [ "$(finished runs/e3[abc]_*.log runs/e3_iid_*.log)" -lt 17 ]; do sleep 60; done
  echo "E3 batch done, starting E3d pretrain $(date)"
  OMP_NUM_THREADS=$PRETRAIN_THREADS MKL_NUM_THREADS=$PRETRAIN_THREADS .venv/bin/python pretrain.py --seed 0 --k 1 --out $CK > pretrained/pretrain_s0_k1.log 2>&1 || { echo "PRETRAIN FAILED"; tail -20 pretrained/pretrain_s0_k1.log; return 1; }
  echo "E3d pretrain done $(date)"
  cl e3d_pre_k1 --load_path $CK --k 1
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; return $rc
}
# E3e: wait for the five E3c runs, then start.
e3e() {
  local pids=()
  while [ "$(finished runs/e3c_nopre_k10_s500k*.log)" -lt 5 ]; do sleep 60; done
  echo "E3c done, starting E3e $(date)"
  cl e3e_nopre_k1_s500k --k 1 --gaba_T 500000
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; return $rc
}
e3d & d=$!
e3e & e=$!
rc=0; wait $d || rc=1; wait $e || rc=1
for f in runs/e3[de]*.log; do echo "$f $(grep -o 'WALL.*' $f)"; done
exit $rc
