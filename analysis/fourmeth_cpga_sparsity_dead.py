"""Population/lifetime sparsity, dead neurons, average accuracy and forgetting for the
four_method_sweep aux/neurogenesis runs and the nga4c_nobreadth ("CPGA" in plots) runs, at
rho=0.01 only, k in {1, 10, 25}. Same approach and same metric definitions as the aux_loss
branch's analysis/sparsity_dead.py (fetched via `git show origin/aux_loss:analysis/sparsity_dead.py`):
read-only, replays each checkpoint's own selection rule on the fixed 10,000-image CIFAR-10 test
set, no new training.

  python analysis/fourmeth_cpga_sparsity_dead.py [--out analysis/fourmeth_cpga_sparsity_dead.json]

post_acts() (plain top-k / GABA-ramp methods: aux, neurogenesis) is unchanged from the reference
script -- confirmed run_variant.py registers top_k.theta (maturation/homeostatic only; aux leaves
it unregistered) and top_k.birth_epoch (neurogenesis only) under the exact names it already
checks for. post_acts_nga() is new: mirrors NGA/layer.py's readonly_forward exactly (commitment ->
novelty -> recruitment -> breadth -> gate), but reads from a saved checkpoint dict (state_dict,
gaba_neuron_activation_counters, nga_state) plus runs/<id>/nga_config.json instead of a live model.

Definitions: see analysis/sparsity_dead.py's / sparsity_dead.md's docstrings (identical here).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SPLITS = ["", "_split3", "_split15", "_split27", "_split97"]
RHO_TAG = "rho0p01"
K_VALUES = [1, 10, 25]
RUNS = (
    [("Switch loss (aux)", f"k={k}", f"fourmeth_aux_k{k}_{RHO_TAG}") for k in K_VALUES] +
    [("Neurogenesis", f"k={k}", f"fourmeth_neurogen_k{k}_{RHO_TAG}") for k in K_VALUES] +
    [("CPGA", f"k={k}", f"nga4c_nobreadth_k{k}_{RHO_TAG}") for k in K_VALUES]
)
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="analysis/fourmeth_cpga_sparsity_dead.json")
args = ap.parse_args()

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
    """Plain top-k / GABA-ramp methods (aux, neurogenesis) -- unchanged from sparsity_dead.py."""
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


@torch.no_grad()
def post_acts_nga(ck, nga_cfg_path):
    """CPGA (NGA-4-no_breadth): mirrors NGA/layer.py's readonly_forward exactly, reading from a
    saved checkpoint dict (state_dict, gaba_neuron_activation_counters, nga_state) + nga_config.json
    instead of a live model. gaba_mode="off" and no theta/birth_epoch buffers for this preset, so
    all neurons stay alive -- confirmed by reading NGA/layer.py and NGA/config.py.
    """
    from NGA import breadth as breadth_mod
    from NGA import commitment as commitment_mod
    from NGA import gates as gates_mod
    from NGA import novelty as novelty_mod
    from NGA import recruitment as recruitment_mod
    from NGA.config import NGAConfig
    from NGA.state import NGAState

    cfg_dict = json.load(open(nga_cfg_path))["config"]
    cfg = NGAConfig(**cfg_dict)
    sd = ck["state_dict"]
    W = sd["sdm_module.fc1.weight"]
    N = W.shape[0]

    state = NGAState(cfg, N, W.device)
    state.restore_state_dict(ck["nga_state"])

    class _TopKStub:
        pass
    top_k = _TopKStub()
    top_k.neuron_activation_counters = ck["gaba_neuron_activation_counters"]

    sims = X @ W.T
    s = F.relu(sims)
    c_hat = commitment_mod.c_hat(top_k, state, cfg)
    nu = novelty_mod.novelty(s, cfg, state, update=False)
    s_adj = recruitment_mod.recruit(s, nu, c_hat, cfg)
    if cfg.gaba_mode == "compatible":
        post, _ = gates_mod.upstream_gaba_subtract(top_k, s_adj, cfg)
    else:
        b = breadth_mod.breadth(nu, cfg, state)
        post, _ = gates_mod.gate(s_adj, b, s, cfg)
    alive = torch.ones(N, dtype=torch.bool)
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
    is_cpga = label == "CPGA"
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
            if is_cpga:
                post, alive = post_acts_nga(ck, f"{d}/nga_config.json")
            else:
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
        print(f"{label:18s} {setting:6s} {row['split']:9s} A={row['A']:.3f} F={row['F']:.3f} "
              f"dead={row['tasks'][-1]['dead']} near={row['tasks'][-1]['near_dead']} "
              f"pop={row['tasks'][-1]['pop_active_mean']:.2f} gini={row['tasks'][-1]['gini']:.2f}", flush=True)
    res.append(dict(label=label, setting=setting, prefix=pre, k=k, runs=per))
json.dump(res, open(args.out, "w"))
print("wrote", args.out)
