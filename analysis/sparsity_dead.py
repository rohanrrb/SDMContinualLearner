"""Population sparsity, lifetime sparsity, dead neurons, average accuracy and forgetting.

  .venv/bin/python -I analysis/sparsity_dead.py [--out analysis/sparsity_dead.json]

Read-only: loads task-end checkpoints (runs/<id>/checkpoints/task_{t}.pt) and acc_matrix.npy of every
run prefix below x 5 orderings. No training. Activity is measured on a fixed reference set: the
10,000 CIFAR-10 test embeddings (all 10 classes), pushed through the checkpoint's own selection rule
(GABA switch from its counters; maturation/homeostatic threshold; neurogenesis birth mask).
A neuron is "active" for an input when its post-activation is > 0.

Definitions (N_a = alive neurons, M = 10,000 reference inputs, r = post-activation):
  population sparsity   per input: fraction of alive neurons active, mean over inputs (pop_frac);
                        Treves-Rolls on r over neurons, mean over inputs (pop_tr; 1 = one neuron, 0 = all equal)
  lifetime sparsity     per neuron: fraction of inputs it is active for (rate_i); Treves-Rolls on r over
                        inputs (life_tr, mean over neurons active at least once)
  usage concentration   gini of rate_i over alive neurons; eff_frac = exp(entropy of rate share) / N_a
  fair share            k / N_a, the rate every neuron would have if usage were uniform
  dead                  alive and active for none of the M inputs: no CIFAR-10 input can reach it,
                        and with no wins it receives no gradient, so it stays that way
  near-dead             active for some input but rate < 0.1 * fair share (k=10, N=1000: < 10 of 10,000
                        images). For k=1 the threshold is 1 image, so near-dead is 0 by construction
                        (rates below 1/M cannot be resolved with this reference set)
  died                  dead now but active at an earlier task end (became dead), vs never-used
  A_T (average acc)     (1/T) sum_j R[T,j]; R[t,j] = accuracy on task j's test set after task t,
                        argmax over the classes seen so far (equals the logged overall_acc_seen, equal test sizes)
  F_T (avg forgetting)  1/(T-1) sum_{j<T} max_{l in j..T-1} (R[l,j] - R[T,j])     (Chaudhry et al. 2018)
  BWT                   1/(T-1) sum_{j<T} (R[T,j] - R[j,j])                       (Lopez-Paz & Ranzato 2017)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

SPLITS = ["", "_split3", "_split15", "_split27", "_split97"]
RUNS = [  # (label, setting, prefix)
    ("SDMLP", "Pretrain k=10", "main_pretrained_sdm1k_k10_s0"),
    ("SDMLP", "Pretrain k=1", "e3d_pre_k1"),
    ("SDMLP", "No-pretrain k=10", "e3c_nopre_k10_s500k"),
    ("SDMLP", "No-pretrain k=1", "e3e_nopre_k1_s500k"),
    ("SDMLP s=5M", "No-pretrain k=10", "e3a_nopre_k10_s5M"),
    ("SDMLP s=5M", "No-pretrain k=1", "e3b_nopre_k1_s5M"),
    ("Maturation", "No-pretrain k=10", "e4a_matur_k10"),
    ("Maturation", "No-pretrain k=1", "e4a_matur_k1"),
    ("Homeostatic", "No-pretrain k=10", "e4b_homeo_k10"),
    ("Flyout", "No-pretrain k=10", "e4c_flyout_k10"),
    ("Neurogenesis", "No-pretrain k=10", "e4d_neurogen_k10"),
]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="analysis/sparsity_dead.json")
ap.add_argument("--extra", nargs="*", default=[], help="more label|setting|prefix triples")
args = ap.parse_args()
RUNS += [tuple(e.split("|")) for e in args.extra]

X, Y = torch.load("data/ConvMixerEmbeddings/CIFAR10/all_data_test.pt", map_location="cpu")
X = F.relu(X.flatten(1).float())
X = X / X.norm(dim=1, keepdim=True)
M = X.shape[0]


def tr(r, dim):
    """Treves-Rolls sparseness, normalized to [0, 1]; nan where r is all zero."""
    n = r.shape[dim]
    m1 = r.mean(dim)
    m2 = (r ** 2).mean(dim)
    return (1 - m1 ** 2 / m2.clamp(min=1e-30)) / (1 - 1 / n)


def gini(x):
    x = np.sort(x)
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else float("nan")


@torch.no_grad()
def post_acts(ck, k, s):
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
    inhib = torch.topk(a, k + 1, dim=1).values[:, -1:]
    gr = torch.clamp(-1 + 2 * C / s, -1, 1).view(1, -1)
    post = F.relu(a - gr * inhib)
    return post[:, alive], alive


def acc_metrics(R):
    T = R.shape[0]
    A = float(np.mean(R[T - 1, :T]))
    Fg = float(np.mean([max(R[l, j] - R[T - 1, j] for l in range(j, T - 1)) for j in range(T - 1)]))
    B = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
    A_t = [float(np.mean(R[t, :t + 1])) for t in range(T)]
    return dict(A=A, F=Fg, BWT=B, A_t=A_t)


res = []
for label, setting, pre in RUNS:
    per = []
    for sp in SPLITS:
        d = f"runs/{pre}{sp}"
        if not os.path.exists(f"{d}/checkpoints/task_4.pt"):
            continue
        cfg = json.load(open(f"{d}/config.json"))
        hp = cfg["hyperparameters"]
        k, s = int(hp["k"]), float(hp["num_binary_activations_for_gaba_switch"])
        R = np.load(f"{d}/acc_matrix.npy")
        row = dict(split=sp or "_ordinal", **acc_metrics(R), tasks=[])
        ever = None
        for t in range(5):
            ck = torch.load(f"{d}/checkpoints/task_{t}.pt", map_location="cpu")
            post, alive = post_acts(ck, k, s)
            act = post > 0
            Na = post.shape[1]
            rate = act.float().mean(0).numpy()
            fair = k / Na
            dead = rate == 0
            near = (rate > 0) & (rate < 0.1 * fair)
            died = dead & ever[alive.numpy()] if ever is not None else np.zeros_like(dead)
            ever_now = np.zeros(alive.shape[0], dtype=bool)
            ever_now[alive.numpy()] = rate > 0
            ever = ever_now if ever is None else (ever | ever_now)
            row_pop = act.float().mean(1)
            share = rate / max(rate.sum(), 1e-30)
            nz = share[share > 0]
            lt = tr(post, 0)
            row["tasks"].append(dict(
                n_alive=int(Na), fair_share=fair,
                pop_frac=float(row_pop.mean()), pop_active_mean=float(act.sum(1).float().mean()),
                pop_tr=float(np.nanmean(tr(post, 1).numpy())),
                life_rate_median=float(np.median(rate)), life_rate_max=float(rate.max()),
                life_tr=float(np.nanmean(lt[torch.from_numpy(rate > 0)].numpy())) if (rate > 0).any() else None,
                gini=gini(rate), eff_frac=float(np.exp(-(nz * np.log(nz)).sum()) / Na),
                dead=int(dead.sum()), near_dead=int(near.sum()), died=int(died.sum()),
                never_used=int(dead.sum() - died.sum()),
                over_5x=int((rate > 5 * fair).sum()),
                rates_sorted=[float(v) for v in np.sort(rate)[::-1]] if t == 4 else None,
            ))
        per.append(row)
        print(f"{label:13s} {setting:17s} {row['split']:9s} A={row['A']:.3f} F={row['F']:.3f} "
              f"dead={row['tasks'][-1]['dead']} near={row['tasks'][-1]['near_dead']} "
              f"pop={row['tasks'][-1]['pop_active_mean']:.2f} gini={row['tasks'][-1]['gini']:.2f}", flush=True)
    res.append(dict(label=label, setting=setting, prefix=pre, k=k, runs=per))
json.dump(res, open(args.out, "w"))
print("wrote", args.out)
