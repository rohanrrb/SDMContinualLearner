"""E7 final results: one table for every method x k x rho, from the runs on disk (no training).

  .venv/bin/python -I analysis/e7_results.py      # -> analysis/e7_results.json, analysis/e7_results.md

Reads runs/e7_<method>_k<k>_rho<rho>[_splitS]/ (acc_matrix.npy, checkpoints/task_{0..4}.pt, config.json) and
runs/e7_iid_k<k>_rho0.01/. New methods are picked up automatically from their run ids.

Per run (definitions fixed in EXPERIMENTS.md before the results):
  A          (1/T) sum_j R[T,j]                                   final accuracy (R from acc_matrix.npy)
  F          1/(T-1) sum_{j<T} max_{l in j..T-1} (R[l,j]-R[T,j])  Chaudhry et al. 2018
  BWT        1/(T-1) sum_{j<T} (R[T,j] - R[j,j])
  plast      (1/T) sum_t R[t,t]                                   accuracy right after learning each task
  dead       neurons active for none of the 10,000 CIFAR-10 test images at the final checkpoint
  died       dead now, active at an earlier task end
  near_dead  0 < rate < 0.1 * k / N_alive
  gini       Gini of per-neuron rates (lifetime sparsity / usage inequality)
  A_readk    A with k_read = 10 * k at test time (fixed rule, secondary)
Per config: mean +- sd over the 5 orderings; vs SDMLP: paired difference by ordering (mean +- sd, wins of 5).

Self-check: the final checkpoint is re-scored with the method's inference rule as reconstructed here, and must
reproduce the logged R[T, :] to 1e-3. A method whose inference is not reconstructed (a new mechanism this file
does not know) fails loudly here instead of being scored wrongly: add its rule to post_acts().
"""
import glob
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

SPLITS = ["", "_split3", "_split15", "_split27", "_split97"]
X, Y = torch.load("data/ConvMixerEmbeddings/CIFAR10/all_data_test.pt", map_location="cpu")
X = F.relu(X.flatten(1).float())
X = X / X.norm(dim=1, keepdim=True)
Y = torch.as_tensor(Y).long()


def gini(x):
    x = np.sort(x)
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else float("nan")


def plugin(method):
    """A new method whose inference differs from the rules below supplies analysis/e7_scorers/<method>.py with
    post_acts(ck, k, s, X) -> (post [M, N], alive [N] bool). The self-check in score_run still applies."""
    path = f"analysis/e7_scorers/{method}.py"
    if not os.path.exists(path):
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"e7_scorer_{method}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.post_acts


@torch.no_grad()
def post_acts(ck, k, s, method=None):
    """Post-inhibition activations of all N neurons on the test set, with the run's own inference rule."""
    pl_fn = plugin(method) if method else None
    if pl_fn is not None:
        return pl_fn(ck, k, s, X)
    sd = ck["state_dict"]
    W = sd["sdm_module.fc1.weight"]
    C = ck["gaba_neuron_activation_counters"].flatten().float()
    a = F.relu(X @ W.T)
    known = {"sdm_module.fc1.weight", "sdm_module.purkinje_layer.weight"}
    if "sdm_module.top_k.theta" in sd:                      # maturation / homeostatic threshold
        a = F.relu(a - sd["sdm_module.top_k.theta"].view(1, -1))
        known.add("sdm_module.top_k.theta")
    alive = torch.ones(W.shape[0], dtype=torch.bool)
    if "sdm_module.top_k.birth_epoch" in sd:                # neurogenesis: unborn neurons are silent
        alive = sd["sdm_module.top_k.birth_epoch"].flatten() <= ck["epoch"]
        a = a * alive.float()
        known.add("sdm_module.top_k.birth_epoch")
    unknown = set(sd) - known
    assert not unknown, f"state_dict has keys this scorer does not model: {unknown}; add the rule to post_acts()"
    inhib = torch.topk(a, k + 1, dim=1).values[:, -1:]
    gr = torch.clamp(-1 + 2 * C / s, -1, 1).view(1, -1)
    return F.relu(a - gr * inhib) * alive.float().view(1, -1), alive   # unborn neurons silent after inhibition too


def acc_per_task(post, head, task_classes):
    pred = (post @ head.T).argmax(1)
    out = []
    for c in task_classes:
        m = (Y.unsqueeze(1) == torch.tensor(c)).any(1)   # torch 1.9 has no torch.isin
        out.append(float((pred[m] == Y[m]).float().mean()))
    return out


def score_run(d, method=None):
    cfg = json.load(open(f"{d}/config.json"))
    hp = cfg["hyperparameters"]
    k, s = int(hp["k"]), float(hp["num_binary_activations_for_gaba_switch"])
    tc = cfg["task_split"]
    R = np.load(f"{d}/acc_matrix.npy")
    T = R.shape[0]
    out = dict(A=float(np.mean(R[T - 1])),
               F=float(np.mean([max(R[l, j] - R[T - 1, j] for l in range(j, T - 1)) for j in range(T - 1)])),
               BWT=float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)])),
               plast=float(np.mean(np.diag(R))))
    ever = None
    for t in range(T):
        ck = torch.load(f"{d}/checkpoints/task_{t}.pt", map_location="cpu")
        post, alive = post_acts(ck, k, s, method)
        rate = (post[:, alive] > 0).float().mean(0).numpy()
        now = np.zeros(alive.shape[0], bool)
        now[alive.numpy()] = rate > 0
        if t == T - 1:
            head = ck["state_dict"]["sdm_module.purkinje_layer.weight"]
            rec = acc_per_task(post, head, tc)
            assert np.allclose(rec, R[T - 1], atol=1e-3), f"{d}: re-scored {np.round(rec, 4)} != logged {np.round(R[T - 1], 4)}"
            Na = int(alive.sum())
            dead = rate == 0
            died = dead & ever[alive.numpy()]
            out.update(dead=int(dead.sum()) / Na, died=int(died.sum()) / Na,
                       near_dead=int(((rate > 0) & (rate < 0.1 * k / Na)).sum()) / Na, gini=gini(rate), n_alive=Na)
            post_r, _ = post_acts(ck, min(10 * k, Na - 1), s, method)
            out["A_readk"] = float(np.mean(acc_per_task(post_r, head, tc)))
        ever = now if ever is None else (ever | now)
    return out


def main():
    runs = sorted(d for d in glob.glob("runs/e7_*") if os.path.isdir(d) and "_iid_" not in d)
    cfgs = {}
    for d in runs:
        m = re.match(r"runs/e7_(.+)_k(\d+)_rho([\d.]+?)(_split\d+)?$", d)
        if not m or not os.path.exists(f"{d}/checkpoints/task_4.pt"):
            continue
        cfgs.setdefault((m.group(1), int(m.group(2)), m.group(3)), {})[m.group(4) or ""] = score_run(d, m.group(1))
    keys = ["A", "F", "BWT", "plast", "dead", "died", "near_dead", "gini", "A_readk"]
    table = []
    for (meth, k, rho), per in sorted(cfgs.items()):
        row = dict(method=meth, k=k, rho=rho, n=len(per))
        for key in keys:
            v = [per[s][key] for s in SPLITS if s in per]
            row[key] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None)
        base = cfgs.get(("sdmlp", k, rho), {})
        common = [s for s in SPLITS if s in per and s in base]
        if meth != "sdmlp" and common:
            dA = [per[s]["A"] - base[s]["A"] for s in common]
            row["dA_vs_sdmlp"] = (float(np.mean(dA)), float(np.std(dA, ddof=1)) if len(dA) > 1 else None,
                                  int(sum(x > 0 for x in dA)), len(dA))
        table.append(row)
    iid = {}
    for d in sorted(glob.glob("runs/e7_iid_k*_rho0.01")):
        ev = [json.loads(l) for l in open(f"{d}/iid_metrics.jsonl") if '"type": "eval"' in l]
        if ev:
            iid[d.split("/")[-1]] = ev[-1]["test_acc"]
    json.dump(dict(table=table, iid=iid), open("analysis/e7_results.json", "w"), indent=1)
    f = lambda t: "–" if t[0] is None else (f"{t[0]:.3f}" + (f" ± {t[1]:.3f}" if t[1] is not None else ""))
    lines = ["| method | k | ρ | n | A | F | plasticity | dead | near-dead | Gini | A, read 10k | ΔA vs SDMLP (wins) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        dv = r.get("dA_vs_sdmlp")
        ds = f"{dv[0]:+.3f} ± {dv[1]:.3f} ({dv[2]}/{dv[3]})" if dv and dv[1] is not None else "–"
        lines.append(f"| {r['method']} | {r['k']} | {r['rho']} | {r['n']} | {f(r['A'])} | {f(r['F'])} | {f(r['plast'])} | "
                     f"{f(r['dead'])} | {f(r['near_dead'])} | {r['gini'][0]:.2f} | {f(r['A_readk'])} | {ds} |")
    lines += ["", "Joint-training upper bound (final test accuracy): " + ", ".join(f"{k}: {v:.3f}" for k, v in iid.items())]
    open("analysis/e7_results.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
