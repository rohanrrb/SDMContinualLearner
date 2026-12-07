"""E3/E4 diagnostics: where do neurons sit, when do they switch, and how many are idle?

  .venv/bin/python -I analysis/e3_diagnostics.py runs/<prefix> [...] --out analysis/e3_diagnostics.json

For every run prefix (5 splits each), at the end of every task t:
  switched   fraction of neurons whose GABA switch is complete (counter >= s)
  sparse_ep  first epoch with mean active neurons <= 2k (top-k effectively in force)
  dead_task  neurons that never fired on the current task's training data in its last epoch (logged)
  idle_test  neurons that fire for no CIFAR-10 test input (final post-activation, all 10 classes)
  cov_seen   mean best-neuron cosine similarity for test inputs of classes seen so far
  cov_new    same for classes not seen yet (how well the network already covers future tasks)
  on_task0   fraction of neurons whose nearest class centroid is one of task 0's two classes
             (chance = 0.2); measures collapse of the network onto the first task
"""
import argparse
import json
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

SPLITS = ["", "_split3", "_split15", "_split27", "_split97"]
ap = argparse.ArgumentParser()
ap.add_argument("prefixes", nargs="+")
ap.add_argument("--out", default=None)
args = ap.parse_args()

X, y = torch.load("data/ConvMixerEmbeddings/CIFAR10/all_data_test.pt", map_location="cpu")
X = F.relu(X.flatten(1).float())
X = X / X.norm(dim=1, keepdim=True)
y = y.long()
cent = torch.stack([X[y == c].mean(0) for c in range(10)])
cent = cent / cent.norm(dim=1, keepdim=True)


def isin(a, vals):  # torch 1.9 has no torch.isin
    return (a.unsqueeze(-1) == torch.as_tensor(vals)).any(-1)


def epoch_records(run_dir):
    out = subprocess.run(["grep", '"type": "epoch"', f"{run_dir}/metrics.jsonl"], capture_output=True, text=True).stdout
    return [json.loads(l) for l in out.splitlines()]


@torch.no_grad()
def ckpt_stats(run_dir, t, split, s, k):
    ck = torch.load(f"{run_dir}/checkpoints/task_{t}.pt", map_location="cpu")
    sd = ck["state_dict"]
    W = sd["sdm_module.fc1.weight"]
    C = ck["gaba_neuron_activation_counters"].flatten().float()
    a = F.relu(X @ W.T)
    if "sdm_module.top_k.theta" in sd:
        a = F.relu(a - sd["sdm_module.top_k.theta"].view(1, -1))
    alive = torch.ones(W.shape[0], dtype=torch.bool)
    if "sdm_module.top_k.birth_epoch" in sd:
        alive = sd["sdm_module.top_k.birth_epoch"].flatten() <= ck["epoch"]
        a = a * alive.float()
    seen = [c for tt in range(t + 1) for c in split[tt]]
    new = [c for c in range(10) if c not in seen]
    best = a.max(1).values
    ms = isin(y, seen)
    inhib = torch.topk(a, k + 1, dim=1).values[:, -1:]
    gr = torch.clamp(-1 + 2 * C / s, -1, 1).view(1, -1)
    post = F.relu(a - gr * inhib)
    near = (W @ cent.T).argmax(1)
    return dict(switched=float((C >= s).float().mean()),
                idle_test=int(((post > 0).sum(0) == 0)[alive].sum()),
                cov_seen=float(best[ms].mean()),
                cov_new=float(best[~ms].mean()) if new else None,
                on_task0=float(isin(near[alive], split[0]).float().mean()))


res = {}
for pre in args.prefixes:
    name = pre.rstrip("/").split("/")[-1]
    per = []
    for sp in SPLITS:
        d = f"{pre}{sp}"
        cfg = json.load(open(f"{d}/config.json"))
        hp = cfg["all_params"]
        s, k, split = float(hp["num_binary_activations_for_gaba_switch"]), int(hp["k_min"]), cfg["task_split"]
        ep = epoch_records(d)
        sparse_ep = next((r["epoch"] for r in ep if r["n_active_mean"] <= 2 * k), None)
        rows = []
        for t in range(5):
            st = ckpt_stats(d, t, split, s, k)
            last = [r for r in ep if r["task"] == t]
            st["dead_task"] = last[-1]["dead_current_task"] if last else None
            rows.append(st)
        per.append(dict(sparse_ep=sparse_ep, tasks=rows))
    keys = ["switched", "dead_task", "idle_test", "cov_seen", "cov_new", "on_task0"]
    mean = {kk: [float(np.mean([p["tasks"][t][kk] for p in per if p["tasks"][t][kk] is not None]))
                 if any(p["tasks"][t][kk] is not None for p in per) else None for t in range(5)] for kk in keys}
    se = [p["sparse_ep"] for p in per]
    res[name] = dict(sparse_ep=se, mean_by_task=mean, per_split=per)
    print(f"\n{name}: first epoch with <= 2k active: {se}")
    for kk in keys:
        print(f"  {kk:10s} " + "  ".join("   -  " if v is None else f"{v:6.3f}" if abs(v) < 10 else f"{v:6.0f}" for v in mean[kk]))
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
