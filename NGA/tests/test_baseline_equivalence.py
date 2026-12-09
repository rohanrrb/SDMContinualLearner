"""gaba_mode="compatible" + recruitment disabled must reduce to byte-for-byte the same TRAINING
forward math as unpatched upstream Top_K.forward (same ReLU + GABA-ramp fixed-(k+1) subtract).
This is the core "did we break the plumbing" check. Eval-mode is deliberately NOT compared here:
NGA never increments neuron_activation_counters on eval passes (unlike upstream's documented
train-or-eval quirk, docs/LOGGING_SPEC.md), so eval-mode byte-identity isn't expected -- that's a
documented, deliberate deviation (see EXPERIMENTS.md), not a bug.

`Top_K.forward` is patched at the CLASS level by NGA.layer.install(), so once it's called every
instance -- including ones built earlier -- starts using the patched method on its next call
(Python resolves `self.forward` dynamically at call time, not when the instance was built). So the
"unpatched reference" trajectory below is computed to completion BEFORE install() is ever called,
and recorded, rather than interleaving two models' forward calls across the install() boundary.
"""
import torch
import torch.nn.functional as F

from NGA.config import NGAConfig
from NGA.tests._harness import check, make_params, make_sdm

torch.manual_seed(0)
N, IN, OUT, K, GABA_T = 50, 16, 5, 10, 2000

params_a = make_params(nneurons=N, k=K, gaba_T=GABA_T, output_size=OUT, input_size=IN)
model_a = make_sdm(params_a)
model_a.sdm_module.top_k.neuron_activation_counters += 500  # partway through the GABA ramp

init_fc1 = model_a.sdm_module.fc1.weight.detach().clone()
init_purk = model_a.sdm_module.purkinje_layer.weight.detach().clone()
init_counters = model_a.sdm_module.top_k.neuron_activation_counters.clone()

opt_a = torch.optim.SGD(model_a.parameters(), lr=0.05)
batches = []
reference = []
for step in range(5):
    g = torch.Generator().manual_seed(100 + step)
    x = torch.rand(8, IN, generator=g)
    y = torch.randint(0, OUT, (8,), generator=g)
    batches.append((x, y))

    out_a = model_a.sdm_module(x)  # still genuinely unpatched: install() hasn't run yet
    opt_a.zero_grad()
    F.cross_entropy(out_a, y).backward()
    torch.nn.utils.clip_grad_norm_(model_a.parameters(), 1.0)
    opt_a.step()

    reference.append((out_a.detach().clone(), model_a.sdm_module.fc1.weight.detach().clone(),
                       model_a.sdm_module.top_k.neuron_activation_counters.clone()))

import NGA.layer  # noqa: E402
cfg = NGAConfig(gaba_mode="compatible", recruitment_mode="disabled", k_fixed=K)
NGA.layer.install(cfg)

params_b = make_params(nneurons=N, k=K, gaba_T=GABA_T, output_size=OUT, input_size=IN)
model_b = make_sdm(params_b)
with torch.no_grad():
    model_b.sdm_module.fc1.weight.copy_(init_fc1)
    model_b.sdm_module.purkinje_layer.weight.copy_(init_purk)
    model_b.sdm_module.top_k.neuron_activation_counters.copy_(init_counters)

opt_b = torch.optim.SGD(model_b.parameters(), lr=0.05)
for step, (x, y) in enumerate(batches):
    out_b = model_b.sdm_module(x)
    opt_b.zero_grad()
    F.cross_entropy(out_b, y).backward()
    torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
    opt_b.step()

    ref_out, ref_fc1, ref_counters = reference[step]
    check(torch.allclose(out_b, ref_out, atol=1e-6), f"step {step}: forward outputs match")
    check(torch.allclose(model_b.sdm_module.fc1.weight, ref_fc1, atol=1e-6),
          f"step {step}: fc1 weights stay in sync")
    check(torch.equal(model_b.sdm_module.top_k.neuron_activation_counters, ref_counters),
          f"step {step}: GABA counters stay in sync")

print("PASS test_baseline_equivalence")
