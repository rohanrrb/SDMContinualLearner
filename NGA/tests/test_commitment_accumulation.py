"""Each commitment measure x normalizer pairing must match its closed-form definition exactly."""
import torch
from types import SimpleNamespace

from NGA import commitment as commitment_mod
from NGA.config import NGAConfig
from NGA.state import NGAState
from NGA.tests._check import check

N = 5
counters = torch.tensor([[0.0, 100.0, 500.0, 1000.0, 1e6]])
top_k = SimpleNamespace(neuron_activation_counters=counters)
state = NGAState(NGAConfig(), N, torch.device("cpu"))

cfg = NGAConfig(commitment_kind="activation_count", commitment_normalizer="saturating", commitment_c0=500.0)
check(torch.allclose(commitment_mod.c_hat(top_k, state, cfg), counters / (counters + 500.0)),
      "activation_count + saturating matches closed form")

cfg = NGAConfig(commitment_kind="activation_count", commitment_normalizer="exponential", commitment_c0=500.0)
check(torch.allclose(commitment_mod.c_hat(top_k, state, cfg), 1 - torch.exp(-counters / 500.0)),
      "activation_count + exponential matches closed form")

cfg = NGAConfig(commitment_kind="activation_count", commitment_normalizer="relative_max", commitment_c0=500.0)
check(torch.allclose(commitment_mod.c_hat(top_k, state, cfg), counters / counters.max()),
      "activation_count + relative_max matches closed form")

state.gate_mass = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
cfg = NGAConfig(commitment_kind="gate_mass", commitment_normalizer="saturating", commitment_c0=2.0)
check(torch.allclose(commitment_mod.c_hat(top_k, state, cfg), state.gate_mass / (state.gate_mass + 2.0)),
      "gate_mass + saturating matches closed form")

state.ema_activity = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5]])
cfg = NGAConfig(commitment_kind="ema_activity", commitment_normalizer="saturating", commitment_c0=0.2)
check(torch.allclose(commitment_mod.c_hat(top_k, state, cfg), state.ema_activity / (state.ema_activity + 0.2)),
      "ema_activity + saturating matches closed form")

state.weighted_activity = torch.tensor([[2.0, 4.0, 6.0, 8.0, 10.0]])
cfg = NGAConfig(commitment_kind="weighted_activity", commitment_normalizer="relative_max")
check(torch.allclose(commitment_mod.c_hat(top_k, state, cfg),
                      state.weighted_activity / state.weighted_activity.max()),
      "weighted_activity + relative_max matches closed form")

check(float(commitment_mod.c_hat(top_k, state, NGAConfig(commitment_kind="activation_count",
                                                          commitment_normalizer="saturating",
                                                          commitment_c0=500.0)).max()) <= 1.0,
      "c_hat is always clamped to [0, 1]")

print("PASS test_commitment_accumulation")
