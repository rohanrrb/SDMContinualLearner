#!/bin/bash
# E3d/E3e: complete the pre-training x k grid so each comparison changes exactly one variable.
# Everything not named below is identical to E1 / E3c (1K neurons, GABA_SWITCH_ACT_BIN, s=500k,
# 300 pre-training epochs, CL: SGD lr 0.05, batch 128, 2,000 epochs/task, seed 0, 5 splits).
#   E3d: pre-trained k=1  (pretrain.py --k 1, then CL --k 1)   vs E1  (k=10): only k differs
#   E3e: no-pretrain k=1, s=500k                                vs E3c (k=10): only k differs
#        E3d vs E3e and E1 vs E3c: only pre-training differs
# Waits for the E3 batch to finish so jobs don't compete for cores.
cd "$(dirname "$0")/.."
done_count() { for f in runs/e3_iid_k1_s5M.log runs/e3_iid_k10_s5M.log runs/e3[abc]_*.log; do grep -qE '^WALL|Traceback|^(Error|Killed)' "$f" 2>/dev/null && echo x; done | wc -l; }
while [ "$(done_count)" -lt 17 ]; do sleep 60; done
echo "E3 batch done $(date)"

SPLITS="none 3 15 27 97"
cl() { # <run_prefix> <extra args...>
  local P=$1; shift
  for S in $SPLITS; do
    if [ $S = none ]; then id=$P; sa=""; else id=${P}_split$S; sa="--split_seed $S"; fi
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python run_logged.py --seed 0 $sa "$@" --run_id $id > runs/$id.log 2>&1 &
    pids+=($!)
  done
}
pids=()
# E3e can start right away (5 jobs)
cl e3e_nopre_k1_s500k --k 1 --gaba_T 500000
# E3d: pre-train with k=1 (same as E1's pretrain.py call except --k), then CL from that checkpoint
CK=pretrained/SDM_1K_k1_ImageNet32_s0.ckpt
.venv/bin/python pretrain.py --seed 0 --k 1 --out $CK > pretrained/pretrain_s0_k1.log 2>&1 || { echo PRETRAIN FAILED; tail -20 pretrained/pretrain_s0_k1.log; exit 1; }
echo "pretrain k1 done $(date)"
# --k 1 must be passed: CLI kwargs override the checkpoint's k_min (default would be 10)
cl e3d_pre_k1 --load_path $CK --k 1
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for f in runs/e3[de]*.log; do echo "$f $(grep -o 'WALL.*' $f)"; done
exit $rc
