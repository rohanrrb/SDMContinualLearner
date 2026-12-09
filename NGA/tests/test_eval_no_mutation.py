"""Validation/test forward passes (eval-mode and the logger's readonly_forward) must never mutate
commitment (neuron_activation_counters) or novelty-calibration running stats; a plain train-mode
forward must (contrast check, so the eval-mode result isn't vacuously true)."""
import torch

import NGA.layer as nga_layer
from NGA.config import NGAConfig
from NGA.tests._harness import check, make_params, make_sdm

N, IN, OUT, GABA_T = 10, 8, 3, 2000
cfg = NGAConfig(gaba_mode="off", commitment_kind="activation_count",
                novelty_calibration="running_meanvar", breadth_mode="fixed",
                k_fixed=5, breadth_min=5, breadth_max=5)
nga_layer.install(cfg)

params = make_params(nneurons=N, k=5, gaba_T=GABA_T, output_size=OUT, input_size=IN)
model = make_sdm(params)
top_k = model.sdm_module.top_k

x = torch.rand(6, IN)
model.eval()
before_counters = top_k.neuron_activation_counters.clone()
before_mean = top_k._nga_state.novelty_mean.clone()
with torch.no_grad():
    model.sdm_module(x)
    model.sdm_module(x)
check(torch.equal(before_counters, top_k.neuron_activation_counters),
      "eval-mode forward does not mutate neuron_activation_counters")
check(torch.equal(before_mean, top_k._nga_state.novelty_mean),
      "eval-mode forward does not mutate novelty calibration stats")

import sdm_logging.callback as cb  # noqa: E402 (resolved only after NGA.layer.install patches it)
cb.readonly_forward(model, x)
check(torch.equal(before_counters, top_k.neuron_activation_counters),
      "readonly_forward does not mutate neuron_activation_counters")
check(torch.equal(before_mean, top_k._nga_state.novelty_mean),
      "readonly_forward does not mutate novelty calibration stats")

model.train()
model.sdm_module(x)
check(not torch.equal(before_counters, top_k.neuron_activation_counters),
      "train-mode forward DOES mutate neuron_activation_counters (contrast check)")

print("PASS test_eval_no_mutation")
