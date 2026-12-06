#!/bin/bash
# E3: no-pretrain 1K SDMLP diagnostics. 3 CL configs x 5 splits + 2 iid capacity controls, all in parallel, 1 thread each.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
cl() { # <run_prefix> <k> <gaba_T>
  .venv/bin/python run_logged.py --seed 0 --k $2 --gaba_T $3 --run_id $1 > runs/$1.log 2>&1 & pids+=($!)
  for S in 3 15 27 97; do
    .venv/bin/python run_logged.py --seed 0 --k $2 --gaba_T $3 --split_seed $S --run_id $1_split$S > runs/$1_split$S.log 2>&1 & pids+=($!)
  done
}
cl e3a_nopre_k10_s5M 10 5000000
cl e3b_nopre_k1_s5M 1 5000000
cl e3c_nopre_k10_s500k 10 500000
.venv/bin/python run_iid.py --k 10 --run_id e3_iid_k10_s5M > runs/e3_iid_k10_s5M.log 2>&1 & pids+=($!)
.venv/bin/python run_iid.py --k 1 --run_id e3_iid_k1_s5M > runs/e3_iid_k1_s5M.log 2>&1 & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for f in runs/e3*.log; do echo "$f $(grep -o 'WALL.*' $f)"; done
exit $rc
