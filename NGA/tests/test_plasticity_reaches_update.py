"""Per-neuron plasticity scaling must survive gradient clipping and (SGD/SGDM) the optimizer's
momentum buffer, showing up in the actual parameter update after several steps -- not just in the
instantaneous gradient. Isolates the effect by comparing two model instances that differ only in
initial commitment (hence plasticity), with identical inputs/labels/weight-init otherwise; a third
pair with equal (zero) commitment on both neurons is the no-differential-effect control.
"""
import torch
import torch.nn.functional as F

from NGA.config import NGAConfig
from NGA.tests._harness import check, make_params, make_sdm

N, IN, OUT, GABA_T = 20, 12, 4, 2000

import NGA.layer  # noqa: E402
cfg = NGAConfig(gaba_mode="off", recruitment_mode="disabled", breadth_mode="fixed",
                k_fixed=N, breadth_min=N, breadth_max=N, gate_kind="adaptive_topk",
                plasticity_scope="both", plasticity_mode="linear", plasticity_p_min=0.1,
                commitment_c0=500.0)
NGA.layer.install(cfg)


def build(counter0, counter1, seed):
    torch.manual_seed(seed)
    params = make_params(nneurons=N, k=N, gaba_T=GABA_T, output_size=OUT, input_size=IN)
    model = make_sdm(params)
    with torch.no_grad():
        model.sdm_module.top_k.neuron_activation_counters[0, 0] = counter0
        model.sdm_module.top_k.neuron_activation_counters[0, 1] = counter1
    return model


def run_steps(model, opt, steps=3, seed=0):
    fc1_start = model.sdm_module.fc1.weight.detach().clone()
    for step in range(steps):
        g = torch.Generator().manual_seed(seed * 1000 + step)
        x = torch.rand(8, IN, generator=g)
        y = torch.randint(0, OUT, (8,), generator=g)
        opt.zero_grad()
        out = model.sdm_module(x)
        F.cross_entropy(out, y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    delta = (model.sdm_module.fc1.weight.detach() - fc1_start).norm(dim=1)
    return float(delta[0]), float(delta[1])


for opt_name, make_opt in [("SGD", lambda m: torch.optim.SGD(m.parameters(), lr=0.05)),
                           ("SGDM", lambda m: torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9))]:
    diff_model = build(counter0=0.0, counter1=5_000.0, seed=1)   # neuron 0 uncommitted, neuron 1 committed
    d0_diff, d1_diff = run_steps(diff_model, make_opt(diff_model), seed=42)

    ctrl_model = build(counter0=0.0, counter1=0.0, seed=1)        # both uncommitted: no differential effect expected
    d0_ctrl, d1_ctrl = run_steps(ctrl_model, make_opt(ctrl_model), seed=42)

    ratio_diff = d0_diff / max(d1_diff, 1e-12)
    ratio_ctrl = d0_ctrl / max(d1_ctrl, 1e-12)
    check(d1_diff < d1_ctrl * 0.9,
          f"{opt_name}: the committed neuron's actual weight update shrinks vs the no-differential control "
          f"({d1_diff:.4g} vs {d1_ctrl:.4g})")
    check(ratio_diff > ratio_ctrl * 1.5,
          f"{opt_name}: plasticity ratio (uncommitted/committed) is larger with a real commitment "
          f"gap ({ratio_diff:.2f}) than the equal-commitment control ({ratio_ctrl:.2f})")

print("PASS test_plasticity_reaches_update")
