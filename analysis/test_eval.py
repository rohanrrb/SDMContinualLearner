"""Score a run's final checkpoint (task_4.pt) on the real CIFAR-10 test set (ordinal split).
Used for runs trained on the tune split (held-out training images as their 'test'),
so their number can be compared with the ordinal column of results.md.
  .venv/bin/python -m analysis.test_eval runs/<a> runs/<b> ...
"""
import json, os, sys
import torch
from py_scripts.combine_params import get_params_net_dataloader
from py_scripts.dataset_params import DataSet
from py_scripts.model_params import ModelStyles
from sdm_logging.callback import readonly_forward
from sdm_logging.readout_test import load_split

SD = "data/splits/ConvMixerEmbeddings/CIFAR10"
model = None
for rd in sys.argv[1:]:
    cfg = json.load(open(os.path.join(rd, "config.json")))
    if model is None:
        _, model, _ = get_params_net_dataloader(
            ModelStyles.SDM, DataSet[cfg["dataset"]], verbose=False, num_workers=0, classification=True,
            adversarial_attacks=False, nneurons=[cfg["hyperparameters"]["N"]], k_min=cfg["hyperparameters"]["k"],
            k_approach="GABA_SWITCH_ACT_BIN", alex_net_freeze_layer_swap=False)
        model.eval()
    ck = torch.load(os.path.join(rd, "checkpoints", "task_4.pt"))
    model.load_state_dict(ck["state_dict"], strict=False)
    model.sdm_module.top_k.neuron_activation_counters = ck["gaba_neuron_activation_counters"].clone()
    accs = []
    with torch.no_grad():
        for t in range(5):
            x, y = load_split(SD, "test", t)
            _, _, logits = readonly_forward(model, x)
            accs.append((logits.argmax(1) == y).float().mean().item())
    print(f"{os.path.basename(rd):28s} test_overall={sum(accs)/5:.4f} per_task={[round(a,3) for a in accs]}")
