"""Stage-1 tuning sweep: job list + config table.

  .venv/bin/python -I scripts/make_tune_jobs.py [--methods sdmlp,maturation,homeostatic,neurogenesis] [--aux_default_alpha A]

Proxy run: first 3 tasks, 200 epochs/task, 9,000 training images per task, no per-epoch validation
pass, scored on the 1,000 held-out training images per task (data/splits/.../<ordering>_tune).
Orderings: ordinal (CIFAR10_tune) and seed 15 (CIFAR10_RandSeed_15_tune).

Per method: config 0 = the method's default (k=10, s=500k-equivalent), configs 1-16 = random.
k and rho are the SAME 16 draws for every method (common random numbers); each method's own knobs
come from its own RNG stream. All knobs are sampled log-uniformly in relative units:
  k                       integer in [1, 100]
  rho  (switch point)     [0.003, 1]     s = rho * E * n               (n = 9,000 images/epoch, E = 200)
                                         default rho = 0.025  (= 500k at 2,000 epochs x 10,000 images)
  maturation  beta        [0.005, 0.2]   default 0.05
              upsilon     [0.2, 20]      U = upsilon * E * n * k / N   (U in units of one task's fair-share
                                         activations per neuron); default 5 (= 1e6 at 2,000 x 10,000, k=10)
  homeostatic eta_rel     [1, 300]       eta = eta_rel / (E * steps_per_epoch); default 15.8 (= 1e-4 at 2,000 x 79)
              clip        [0.02, 0.3]    default 0.1
  neurogenesis n0_frac    [0.1, 0.8]     n0 = n0_frac * N; default 0.4
              cohort      [10, 200]      default 50
              every_frac  [0.05, 1]      every = every_frac * E epochs; default 0.35 (= 700 at 2,000)
  aux (v2)    alpha       [0.003, 1]     default 0.03 (E5 calibration)
              u_rel       [0.5, 500]     U = u_rel * E * n * k / N  (--auxf sat --auxU U); default 16.7 (= 3e6 at
                                         2,000 epochs x 9,000 images, k=10)
"""
import argparse
import json
import math

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--methods", default="sdmlp,maturation,homeostatic,neurogenesis")
ap.add_argument("--out", default="scripts/tune_jobs.txt")
args = ap.parse_args()

E, NTRAIN, N, BATCH, NCFG = 200, 9000, 1000, 128, 16
STEPS = math.ceil(NTRAIN / BATCH)
ORDS = {"ord": "CIFAR10_tune", "o15": "CIFAR10_RandSeed_15_tune"}


def logu(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


common = np.random.default_rng(7)
draws = [dict(k=int(min(100, max(1, round(logu(common, 1, 100))))), rho=logu(common, 0.003, 1)) for _ in range(NCFG)]
DEFAULTS = dict(maturation=dict(beta=0.05, upsilon=5.0), homeostatic=dict(eta_rel=15.8, clip=0.1),
                neurogenesis=dict(n0_frac=0.4, cohort=50, every_frac=0.35), sdmlp={}, aux=dict(alpha=0.03, u_rel=16.7))


def own(method, rng):
    if method == "maturation":
        return dict(beta=logu(rng, 0.005, 0.2), upsilon=logu(rng, 0.2, 20))
    if method == "homeostatic":
        return dict(eta_rel=logu(rng, 1, 300), clip=logu(rng, 0.02, 0.3))
    if method == "neurogenesis":
        return dict(n0_frac=logu(rng, 0.1, 0.8), cohort=int(round(logu(rng, 10, 200))), every_frac=logu(rng, 0.05, 1))
    if method == "aux":
        return dict(alpha=logu(rng, 0.003, 1), u_rel=logu(rng, 0.5, 500))
    return {}


def cmd(method, c):
    k, s = c["k"], int(round(c["rho"] * E * NTRAIN))
    base = f"--seed 0 --k {k} --gaba_T {s} --epochs_per_task {E} --n_tasks 3 --no_val --no_step_log"
    if method == "sdmlp":
        return f"run_logged.py {base}"
    if method == "maturation":
        U = c["upsilon"] * E * NTRAIN * k / N
        return f"run_variant.py --variant maturation --beta {c['beta']:.5g} --U {U:.6g} {base}"
    if method == "homeostatic":
        return f"run_variant.py --variant homeostatic --eta {c['eta_rel'] / (E * STEPS):.5g} --clip {c['clip']:.5g} {base}"
    if method == "neurogenesis":
        return (f"run_variant.py --variant neurogenesis --n0 {int(round(c['n0_frac'] * N))} --cohort {c['cohort']} "
                f"--every {max(1, int(round(c['every_frac'] * E)))} {base}")
    if method == "aux":
        return (f"run_variant.py --variant aux --auxf sat --auxU {c['u_rel'] * E * NTRAIN * k / N:.6g} "
                f"--alpha {c['alpha']:.5g} {base}")


table, lines = {}, []
for mi, m in enumerate(args.methods.split(",")):
    rng = np.random.default_rng(100 + ["sdmlp", "maturation", "homeostatic", "neurogenesis", "aux"].index(m))
    cfgs = [dict(k=10, rho=0.025, **DEFAULTS[m])] + [dict(d, **own(m, rng)) for d in draws]
    for j, c in enumerate(cfgs):
        c = dict(c, s=int(round(c["rho"] * E * NTRAIN)), command=cmd(m, c))
        table[f"{m}_c{j:02d}"] = c
        for o, sub in ORDS.items():
            lines.append(f"tune_{m}_c{j:02d}_{o} {c['command']} --split_subdir {sub}")
old = {}
try:
    old = json.load(open("runs/tune/configs.json"))
except FileNotFoundError:
    pass
old.update(table)
json.dump(old, open("runs/tune/configs.json", "w"), indent=1)
open(args.out, "w").write("\n".join(lines) + "\n")
print(len(lines), "jobs ->", args.out)
