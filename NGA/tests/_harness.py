"""Shared, dataset-free test harness: builds a real SDM model (SDMBase/Top_K/BaseModel, exactly
the classes NGA patches) from hand-built params, with no Lightning Trainer and no dataset files --
tests that need a real model import this instead of going through get_params_net_dataloader.
Needs a working pytorch_lightning install (py_scripts/models import it); tests that don't need a
real model should import `check` from NGA.tests._check instead, to avoid that dependency.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from py_scripts.model_params import default_settings, default_top_k_sdm_fnn_settings, sdm_settings  # noqa: E402
from NGA.tests._check import check  # noqa: E402,F401


def make_params(nneurons=50, k=10, gaba_T=5000, output_size=10, input_size=16, **overrides):
    d = {}
    d.update(default_settings)
    d.update(default_top_k_sdm_fnn_settings)
    d.update(sdm_settings)
    d.update(dict(
        nneurons=[nneurons], k_min=k, k_max=None, k_approach="GABA_SWITCH_ACT_BIN",
        num_binary_activations_for_gaba_switch=gaba_T, device=torch.device("cpu"),
        input_size=input_size, output_size=output_size, nclasses=output_size, img_dim=None,
        log_metrics=False, log_for_dead_neurons=False, count_dead_train_neurons=False,
        log_gradients=False, validation_neuron_logger=False, use_top_k=True,
        continual_learning=False, load_from_checkpoint=None, alex_net_freeze_layer_swap=False,
        logger=None, investigate_cont_learning=False,
    ))
    d.update(overrides)
    return SimpleNamespace(**d)


def make_sdm(params):
    from models.SDM import SDM
    return SDM(params)
