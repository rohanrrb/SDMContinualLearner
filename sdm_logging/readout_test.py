"""Test 6: is forgetting in the hidden layer or in the output layer?

For each run and each task-end checkpoint, keep the hidden layer (fc1 + top-k) fixed
and compare old-class test accuracy under four readouts:
  model   - the model's own output layer (predictions restricted to seen classes)
  ncm     - nearest class mean (cosine) of hidden activations, means from train data
  refit   - output layer refit (no bias, softmax) on hidden activations of all seen
            classes' train data. Diagnostic only: it uses old data, so it is not a CL method.
  input   - nearest class mean on the raw normalized embeddings (what the frozen encoder
            alone gives; reference ceiling for a prototype readout)

  .venv/bin/python -m sdm_logging.readout_test runs/<run_a> runs/<run_b> ... --out analysis/readout.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from py_scripts.combine_params import get_params_net_dataloader
from py_scripts.dataset_params import DataSet
from py_scripts.model_params import ModelStyles
from sdm_logging.callback import readonly_forward

torch.set_num_threads(4)


def split_dir_for(cfg):
    name = cfg["dataset"]
    if "RandSeed" in name:
        return "data/splits/ConvMixerEmbeddings/CIFAR10_RandSeed_" + name.rsplit("_", 1)[1]
    return "data/splits/ConvMixerEmbeddings/CIFAR10"


def load_split(sd, kind, t):
    x, y = torch.load(os.path.join(sd, f"split_{kind}_{t}.pt"))
    return x.float(), torch.as_tensor(y).long()


def ncm_acc(tr_x, tr_y, te_x, te_y, classes):
    means = torch.stack([F.normalize(tr_x[tr_y == c].mean(0), dim=0) for c in classes])
    pred = torch.as_tensor(classes)[(F.normalize(te_x, dim=1) @ means.T).argmax(1)]
    return pred


def refit_pred(tr_x, tr_y, te_x, classes, iters=300):
    cls = torch.as_tensor(classes)
    remap = {c: i for i, c in enumerate(classes)}
    yy = torch.tensor([remap[int(c)] for c in tr_y])
    # per-feature scale so inactive-ish features don't dominate conditioning
    s = tr_x.std(0).clamp_min(1e-6)
    W = torch.zeros(len(classes), tr_x.shape[1], requires_grad=True)
    opt = torch.optim.Adam([W], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        loss = F.cross_entropy((tr_x / s) @ W.T, yy) + 1e-4 * (W ** 2).sum()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss), "refit diverged"
    with torch.no_grad():
        return cls[((te_x / s) @ W.T).argmax(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = None
    results = {}
    for rd in args.runs:
        cfg = json.load(open(os.path.join(rd, "config.json")))
        sd = split_dir_for(cfg)
        task_split = cfg["task_split"]
        T = len(task_split)
        if model is None:
            _, model, _ = get_params_net_dataloader(
                ModelStyles.SDM, DataSet[cfg["dataset"]], verbose=False, num_workers=0, classification=True,
                adversarial_attacks=False, nneurons=[cfg["hyperparameters"]["N"]], k_min=cfg["hyperparameters"]["k"],
                k_approach="GABA_SWITCH_ACT_BIN", alex_net_freeze_layer_swap=False)
            model.eval()
        tr = [load_split(sd, "train", t) for t in range(T)]
        te = [load_split(sd, "test", t) for t in range(T)]
        run_res = []
        for t in range(T):
            ck = torch.load(os.path.join(rd, "checkpoints", f"task_{t}.pt"))
            model.load_state_dict(ck["state_dict"])
            model.sdm_module.top_k.neuron_activation_counters = ck["gaba_neuron_activation_counters"].clone()
            seen = sorted(c for tt in range(t + 1) for c in task_split[tt])
            old = [c for tt in range(t) for c in task_split[tt]]
            mask_seen = torch.full((10,), -1e9)
            mask_seen[seen] = 0
            with torch.no_grad():
                trx = torch.cat([tr[j][0] for j in range(t + 1)])
                tryy = torch.cat([tr[j][1] for j in range(t + 1)])
                tex = torch.cat([te[j][0] for j in range(t + 1)])
                tey = torch.cat([te[j][1] for j in range(t + 1)])
                _, tr_post, _ = readonly_forward(model, trx)
                _, te_post, te_logits = readonly_forward(model, tex)
                preds = {
                    "model": (te_logits + mask_seen).argmax(1),
                    "ncm": ncm_acc(tr_post, tryy, te_post, tey, seen),
                    "input": ncm_acc(F.normalize(F.relu(trx), dim=1), tryy, F.normalize(F.relu(tex), dim=1), tey, seen),
                }
            preds["refit"] = refit_pred(tr_post, tryy, te_post, seen)
            is_old = torch.tensor([int(c) in old for c in tey])
            row = dict(task=t)
            for k, p in preds.items():
                ok = (p == tey).float()
                row[f"{k}_all"] = float(ok.mean())
                row[f"{k}_old"] = float(ok[is_old].mean()) if is_old.any() else None
                row[f"{k}_new"] = float(ok[~is_old].mean())
                row[f"{k}_per_class"] = {int(c): float(ok[tey == c].mean()) for c in seen}
            # hidden-layer reach: fraction of old-class test inputs that still share >=1 winner with
            # their own class's assembly is computed elsewhere; here record output-row norms
            W = model.sdm_module.purkinje_layer.weight.detach()
            row["out_row_norm"] = {int(c): float(W[c].norm()) for c in range(10)}
            run_res.append(row)
            print(os.path.basename(rd), t, {k: round(row[f"{k}_old"], 3) if row[f"{k}_old"] is not None else None
                                           for k in preds}, flush=True)
        # Hidden-layer forgetting with the classification problem held fixed: all T tasks' classes,
        # output refit on (a) the hidden layer at the end of task j vs (b) the final hidden layer.
        # Accuracy is reported on task j's test classes. (a)-(b) = what later training of the hidden
        # layer cost task j, independent of output-layer bias and of the number of classes.
        all_classes = sorted(c for tt in range(T) for c in task_split[tt])
        trx = torch.cat([tr[j][0] for j in range(T)])
        tryy = torch.cat([tr[j][1] for j in range(T)])
        tex = torch.cat([te[j][0] for j in range(T)])
        tey = torch.cat([te[j][1] for j in range(T)])
        frozen = {}
        for h in range(T):
            ck = torch.load(os.path.join(rd, "checkpoints", f"task_{h}.pt"))
            model.load_state_dict(ck["state_dict"])
            model.sdm_module.top_k.neuron_activation_counters = ck["gaba_neuron_activation_counters"].clone()
            with torch.no_grad():
                _, tr_post, _ = readonly_forward(model, trx)
                _, te_post, _ = readonly_forward(model, tex)
            p = refit_pred(tr_post, tryy, te_post, all_classes)
            frozen[h] = {j: float((p == tey)[torch.tensor([int(c) in task_split[j] for c in tey])].float().mean())
                         for j in range(T)}
        hidden_cost = {j: dict(at_own_task=frozen[j][j], final=frozen[T - 1][j],
                               cost=frozen[j][j] - frozen[T - 1][j]) for j in range(T - 1)}
        print(os.path.basename(rd), "hidden-layer cost per old task:",
              {j: round(v["cost"], 3) for j, v in hidden_cost.items()}, flush=True)
        results[os.path.basename(rd)] = dict(task_split=task_split, rows=run_res, refit_by_hidden_ckpt=frozen,
                                             hidden_cost=hidden_cost)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
