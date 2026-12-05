"""Steady-state neuron selection rates from checkpoints.

For each run and each checkpoint h in [pretrain, task_0 .. task_{T-1}], count how often each
neuron is in the active set for each class's training inputs. Saves
  analysis/usage/<run>.npz  with  rate[h, c, n] = fraction of class-c train inputs for which
  neuron n is active under checkpoint h (h=0 is pretrain, h=t+1 is end of task t),
  plus task_split and class order.

  .venv/bin/python -m sdm_logging.usage runs/<run> ...
"""
import json
import os
import sys

import numpy as np
import torch

from py_scripts.combine_params import get_params_net_dataloader
from py_scripts.dataset_params import DataSet
from py_scripts.model_params import ModelStyles
from sdm_logging.callback import readonly_forward
from sdm_logging.readout_test import load_split, split_dir_for

torch.set_num_threads(4)


def main(runs, out_dir="analysis/usage"):
    os.makedirs(out_dir, exist_ok=True)
    model = None
    for rd in runs:
        cfg = json.load(open(os.path.join(rd, "config.json")))
        if model is None:
            _, model, _ = get_params_net_dataloader(
                ModelStyles.SDM, DataSet[cfg["dataset"]], verbose=False, num_workers=0, classification=True,
                adversarial_attacks=False, nneurons=[cfg["hyperparameters"]["N"]], k_min=cfg["hyperparameters"]["k"],
                k_approach="GABA_SWITCH_ACT_BIN", alex_net_freeze_layer_swap=False)
            model.eval()
        sd = split_dir_for(cfg)
        ts = cfg["task_split"]
        T = len(ts)
        xs, ys = zip(*[load_split(sd, "train", t) for t in range(T)])
        x, y = torch.cat(xs), torch.cat(ys)
        N = cfg["hyperparameters"]["N"]
        names = ["pretrain"] + [f"task_{t}" for t in range(T)]
        rate = np.zeros((len(names), 10, N), dtype=np.float32)
        for h, nm in enumerate(names):
            ck = torch.load(os.path.join(rd, "checkpoints", f"{nm}.pt"))
            model.load_state_dict(ck["state_dict"])
            model.sdm_module.top_k.neuron_activation_counters = ck["gaba_neuron_activation_counters"].clone()
            with torch.no_grad():
                _, post, _ = readonly_forward(model, x)
                act = (post > 0).float()
                for c in range(10):
                    rate[h, c] = act[y == c].mean(0).numpy()
        out = os.path.join(out_dir, os.path.basename(rd.rstrip("/")) + ".npz")
        np.savez_compressed(out, rate=rate, task_split=np.array(ts), names=np.array(names))
        print("saved", out, "mean active per input:", rate[-1].sum(1).round(2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
