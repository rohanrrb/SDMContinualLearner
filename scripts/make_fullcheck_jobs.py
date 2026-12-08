"""E6 stage 3 (proxy check): run selected stage-1 configs at full length and compare with their proxy score.

  .venv/bin/python -I scripts/make_fullcheck_jobs.py method:cfg [method:cfg ...] > scripts/fullcheck_jobs.txt

Full length = 5 tasks x 2,000 epochs on the ordinal tuning split (9,000 train / 1,000 held-out per task),
no validation pass, scored on held-out training images. Relative knobs are converted with E = 2,000
(same rho, upsilon, eta_rel, every_frac as the proxy run), so the config is the same in relative units.
Run ids: full_<method>_c<j>_ord.
"""
import json
import math
import sys

E, NTRAIN, N, BATCH = 2000, 9000, 1000, 128
STEPS = math.ceil(NTRAIN / BATCH)
C = json.load(open("runs/tune/configs.json"))
for item in sys.argv[1:]:
    m, j = item.split(":")
    c = C[f"{m}_c{int(j):02d}"]
    k, s = c["k"], int(round(c["rho"] * E * NTRAIN))
    base = f"--seed 0 --k {k} --gaba_T {s} --epochs_per_task {E} --no_val --no_step_log --split_subdir CIFAR10_tune"
    if m == "sdmlp":
        cmd = f"run_logged.py {base}"
    elif m == "maturation":
        cmd = f"run_variant.py --variant maturation --beta {c['beta']:.5g} --U {c['upsilon'] * E * NTRAIN * k / N:.6g} {base}"
    elif m == "homeostatic":
        cmd = f"run_variant.py --variant homeostatic --eta {c['eta_rel'] / (E * STEPS):.5g} --clip {c['clip']:.5g} {base}"
    elif m == "neurogenesis":
        cmd = (f"run_variant.py --variant neurogenesis --n0 {int(round(c['n0_frac'] * N))} --cohort {c['cohort']} "
               f"--every {max(1, int(round(c['every_frac'] * E)))} {base}")
    else:
        cmd = (f"run_variant.py --variant aux --auxf sat --auxU {c['u_rel'] * E * NTRAIN * k / N:.6g} "
               f"--alpha {c['alpha']:.5g} {base}")
    print(f"full_{m}_c{int(j):02d}_ord {cmd}")
