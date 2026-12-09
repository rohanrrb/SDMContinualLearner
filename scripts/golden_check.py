"""Golden check: does this machine train the shared methods exactly like the reference machine?

  .venv/bin/python scripts/golden_check.py           # run the 4 short jobs, compare with scripts/golden_reference.json
  .venv/bin/python scripts/golden_check.py --write   # reference machine only: (re)write the reference

Runs 4 short jobs (3 epochs/task, 1 thread each, in parallel, ~1 min) through the exact E7 command template:
SDMLP, switch loss and neurogenesis at k = 10, rho 0.01, ordinal; maturation at k = 25, rho 0.2, split 3.
Compares the final checkpoint (neuron addresses, output layer, GABA counters), the accuracy matrix and the
read-only eval records.
  PASS (exact)  every tensor is bit-identical: the machines are interchangeable.
  PASS (close)  not bit-identical, but max |accuracy difference| <= 0.005 and max |weight difference| <= 1e-3:
                floating-point differences only; results comparable, not bit-reproducible. Tell the owner.
  FAIL          anything else: do not run E7 on this machine.
Runs `scripts/env_lock.py` first and stops if it fails.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "scripts", "golden_reference.json")
OUT = os.path.join(ROOT, "runs", "_golden")
COMMON = "--seed 0 --no_val --no_step_log --eval_every 1 --epochs_per_task 3"
JOBS = {
    "golden_sdmlp": f"run_logged.py --k 10 --gaba_T 200000 {COMMON}",
    "golden_aux": f"run_variant.py --variant aux --auxf life --aux_sided two --alpha 0.03 --k 10 --gaba_T 200000 {COMMON}",
    "golden_neurogen": f"run_variant.py --variant neurogenesis --n0 400 --cohort 50 --every 700 --k 10 --gaba_T 200000 {COMMON}",
    "golden_matur": f"run_variant.py --variant maturation --U 2500000 --k 25 --gaba_T 4000000 --split_seed 3 {COMMON}",
}


def summarize(rd):
    ck = torch.load(os.path.join(rd, "checkpoints", "task_4.pt"), map_location="cpu")
    tens = {k: v.float() for k, v in ck["state_dict"].items()}
    tens["counters"] = ck["gaba_neuron_activation_counters"].float()
    evals = [json.loads(l)["acc_seen"] for l in open(os.path.join(rd, "metrics.jsonl")) if '"type": "eval"' in l]
    return dict(
        sha={k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in tens.items()},
        values={k: v.flatten()[:: max(1, v.numel() // 4096)].tolist() for k, v in tens.items()},  # strided sample
        acc_matrix=np.nan_to_num(np.load(os.path.join(rd, "acc_matrix.npy")), nan=-1).tolist(),
        evals=evals,
    )


def main():
    write = "--write" in sys.argv
    py = os.path.join(ROOT, ".venv", "bin", "python")
    if subprocess.call([py, os.path.join(ROOT, "scripts", "env_lock.py")], cwd=ROOT) != 0:
        sys.exit("env lock failed: fix the environment first")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = {}
    for rid, cmd in JOBS.items():
        shutil.rmtree(os.path.join(ROOT, "runs", rid), ignore_errors=True)
        log = open(os.path.join(ROOT, "runs", f"{rid}.log"), "w")
        procs[rid] = subprocess.Popen([py] + cmd.split() + ["--run_id", rid], cwd=ROOT, env=env, stdout=log, stderr=log)
    if any(p.wait() for p in procs.values()):
        sys.exit("a golden job crashed: see runs/golden_*.log")
    os.makedirs(OUT, exist_ok=True)
    cur = {}
    for rid in JOBS:
        dst = os.path.join(OUT, rid)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.move(os.path.join(ROOT, "runs", rid), dst)
        shutil.move(os.path.join(ROOT, "runs", f"{rid}.log"), dst + ".log")
        cur[rid] = summarize(dst)
    if write:
        json.dump(cur, open(REF, "w"))
        print("wrote", REF)
        return
    ref = json.load(open(REF))
    verdict = "exact"
    for rid in JOBS:
        r, c = ref[rid], cur[rid]
        exact = r["sha"] == c["sha"] and r["acc_matrix"] == c["acc_matrix"] and r["evals"] == c["evals"]
        dacc = float(np.max(np.abs(np.array(r["acc_matrix"]) - np.array(c["acc_matrix"]))))
        dw = max(float(np.max(np.abs(np.array(r["values"][k]) - np.array(c["values"][k]))))
                 for k in r["values"] if k != "counters")
        dcnt = float(np.max(np.abs(np.array(r["values"]["counters"]) - np.array(c["values"]["counters"]))))
        print(f"{rid:16s} bit-identical={exact}  max|d acc|={dacc:.4f}  max|d weight|={dw:.2e}  max|d counter|={dcnt:.0f}")
        if not exact:
            verdict = "close" if (dacc <= 0.005 and dw <= 1e-3 and verdict != "fail") else "fail"
    print({"exact": "PASS (exact): machines interchangeable",
           "close": "PASS (close): float-level differences only; tell the owner",
           "fail": "FAIL: do not run E7 on this machine; send this output to the owner"}[verdict])
    sys.exit(0 if verdict != "fail" else 1)


if __name__ == "__main__":
    main()
