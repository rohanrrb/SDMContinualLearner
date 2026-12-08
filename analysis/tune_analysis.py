"""E6 stage 1: tuning-dependence read-outs from the proxy runs.

  .venv/bin/python -I analysis/tune_analysis.py [--out analysis/tune_stage1.json]

Score of a run = seen-class accuracy on the held-out training images after task 3 (the logger's
overall_acc_seen in the task_end record of task 2). Per method (c00 = default, c01..c16 = random):
  default      score of c00 (mean of the 2 orderings)
  median, p10  over the 16 random configs (mean of the 2 orderings)
  best         max over the 16 random configs
  best-median  how much tuning is worth
  near_best    share of random configs within 0.02 of the best
  var_config   share of score variance due to the config (rest: ordering + interaction), two-way, no replication
  E[best of n] expected score of the best of n configs drawn without replacement from the 16 (same ordering)
  transfer n   expected score on ordering B of the config that is best on ordering A among n random draws,
               averaged over both directions: what tuning on one task sequence buys on another
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="analysis/tune_stage1.json")
args = ap.parse_args()
ORDS = ["ord", "o15"]
NS = [1, 2, 4, 8, 16]


def score(run_id):
    f = f"runs/{run_id}/metrics.jsonl"
    if not os.path.exists(f) or not os.path.exists(f"runs/{run_id}.log"):
        return None
    if "WALL" not in open(f"runs/{run_id}.log").read():
        return None
    for line in open(f):
        if '"task_end"' in line:
            r = json.loads(line)
            if r["task"] == 2:
                return r["overall_acc_seen"]
    return float("nan")  # finished without reaching task 3: crashed config


def exp_best(vals, n):
    v = np.sort(np.asarray(vals))
    m = len(v)
    if n > m:
        return float("nan")
    w = np.array([math.comb(i, n - 1) for i in range(m)], dtype=float) / math.comb(m, n)
    return float((w * v).sum())


def exp_transfer(a, b, n):
    """E over n-subsets of score_b[argmax_subset score_a]: sort by a, weight by P(top of subset)."""
    order = np.argsort(a)
    bb = np.asarray(b)[order]
    m = len(a)
    if n > m:
        return float("nan")
    w = np.array([math.comb(i, n - 1) for i in range(m)], dtype=float) / math.comb(m, n)
    return float((w * bb).sum())


cfgs = json.load(open("runs/tune/configs.json"))
methods = sorted({k.rsplit("_c", 1)[0] for k in cfgs})
out = {}
for m in methods:
    ids = sorted(k for k in cfgs if k.startswith(m + "_c"))
    S = np.full((len(ids), 2), np.nan)
    done = 0
    for i, cid in enumerate(ids):
        for j, o in enumerate(ORDS):
            s = score(f"tune_{cid}_{o}")
            if s is not None:
                S[i, j] = s
                done += 1
    rnd = S[1:]
    ok = ~np.isnan(rnd).any(1)
    R = rnd[ok]
    mean = R.mean(1) if len(R) else np.array([])
    res = dict(n_runs_done=done, n_runs=2 * len(ids), n_random_complete=int(ok.sum()),
               default=float(np.nanmean(S[0])) if not np.isnan(S[0]).all() else None,
               scores={cid: [None if np.isnan(x) else float(x) for x in S[i]] for i, cid in enumerate(ids)})
    if len(R) >= 4:
        best = float(mean.max())
        resid = R - R.mean(1, keepdims=True) - R.mean(0, keepdims=True) + R.mean()
        ss_c = 2 * ((mean - R.mean()) ** 2).sum()
        ss_tot = ((R - R.mean()) ** 2).sum()
        res.update(median=float(np.median(mean)), p10=float(np.percentile(mean, 10)), best=best,
                   best_minus_median=best - float(np.median(mean)),
                   near_best=float((mean >= best - 0.02).mean()),
                   var_config=float(ss_c / ss_tot) if ss_tot > 0 else None,
                   resid_sd=float(np.sqrt((resid ** 2).sum() / max(1, (len(R) - 1)))),
                   exp_best={n: exp_best(mean, n) for n in NS if n <= len(R)},
                   transfer={n: 0.5 * (exp_transfer(R[:, 0], R[:, 1], n) + exp_transfer(R[:, 1], R[:, 0], n))
                             for n in NS if n <= len(R)})
    out[m] = res
    line = f"{m:13s} runs {done}/{2 * len(ids)}"
    if "median" in res:
        line += (f"  default {res['default']:.3f}  median {res['median']:.3f}  p10 {res['p10']:.3f}  best {res['best']:.3f}"
                 f"  near_best {res['near_best']:.2f}  var_config {res['var_config']:.2f}"
                 f"  E[best n=1,4,16] {res['exp_best'].get(1, float('nan')):.3f} {res['exp_best'].get(4, float('nan')):.3f}"
                 f" {res['exp_best'].get(16, float('nan')):.3f}  transfer n=16 {res['transfer'].get(16, float('nan')):.3f}")
    print(line)
json.dump(out, open(args.out, "w"), indent=1)
