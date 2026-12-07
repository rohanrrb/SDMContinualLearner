"""E4e: Kanerva's write-small / read-large radius. Evaluate final checkpoints (trained, i.e. written,
with k_write) on the CIFAR-10 test set while reading with a different k_read. No training.

Kanerva (1993, Sec. 3.3.6): with noisy or clustered data "it makes sense to store words within a
smaller radius and to retrieve them within a larger".

  .venv/bin/python -I analysis/kanerva_readk.py runs/<prefix> [runs/<prefix> ...] --out analysis/kanerva_readk.json
Each <prefix> is a run id without the _splitS suffix; all 5 splits are evaluated.
Same math as Top_K.forward (subtractive inhibition, GABA response from the saved counters), plus
the per-neuron threshold theta when the checkpoint has one (run_variant.py).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

SPLITS = ["", "_split3", "_split15", "_split27", "_split97"]
KS = [1, 2, 5, 10, 20, 50, 100, 200]

ap = argparse.ArgumentParser()
ap.add_argument("prefixes", nargs="+")
ap.add_argument("--out", default=None)
args = ap.parse_args()

X, y = torch.load("data/ConvMixerEmbeddings/CIFAR10/all_data_test.pt", map_location="cpu")
X = F.relu(X.flatten(1).float())
X = X / X.norm(dim=1, keepdim=True)
y = y.long()


@torch.no_grad()
def acc(sd, C, s, k):
    W = sd["sdm_module.fc1.weight"]
    Wout = sd["sdm_module.purkinje_layer.weight"]
    a = F.relu(X @ W.T)
    if "sdm_module.top_k.theta" in sd:
        a = F.relu(a - sd["sdm_module.top_k.theta"].view(1, -1))
    if "sdm_module.top_k.birth_epoch" in sd:  # all neurons are born by the end of training
        pass
    vals = torch.topk(a, k + 1, dim=1).values
    inhib = vals[:, -1:]
    gr = torch.clamp(-1 + 2 * C / s, -1, 1).view(1, -1)
    post = F.relu(a - gr * inhib)
    return float((((post @ Wout.T).argmax(1)) == y).float().mean())


res = {}
for pre in args.prefixes:
    name = os.path.basename(pre.rstrip("/"))
    rows = []
    for sp in SPLITS:
        d = f"{pre}{sp}"
        ck = torch.load(f"{d}/checkpoints/task_4.pt", map_location="cpu")
        cfg = json.load(open(f"{d}/config.json"))
        hp = cfg.get("all_params", cfg)
        s = float(hp["num_binary_activations_for_gaba_switch"])
        kw = int(hp["k_min"])
        C = ck["gaba_neuron_activation_counters"].flatten().float()
        rows.append([acc(ck["state_dict"], C, s, k) for k in KS])
    r = np.array(rows)
    res[name] = dict(k_write=kw, k_read=KS, mean=r.mean(0).round(4).tolist(), std=r.std(0, ddof=1).round(4).tolist(),
                     per_split=r.round(4).tolist())
    print(f"{name} (k_write={kw}):  " + "  ".join(f"k{k}={m:.3f}" for k, m in zip(KS, r.mean(0))), flush=True)
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
