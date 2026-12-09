"""Full NGA state (commitment buffers beyond neuron_activation_counters, novelty-calibration
stats) must round-trip through the Lightning checkpoint path (on_save_checkpoint /
reload_neuron_activation_counters), including the explicit retain-vs-reset choice on reload.
"""
import os
import tempfile

import torch
import torch.nn.functional as F

from NGA.config import NGAConfig
from NGA.state import NGAState
from NGA.tests._harness import check, make_params, make_sdm

# --- 1. pure NGAState round-trip (no model needed) ---
cfg0 = NGAConfig()
s1 = NGAState(cfg0, nneurons=10, device=torch.device("cpu"))
s1.ema_activity += 0.37
s1.novelty_mean.fill_(0.6)
s1.novelty_q_hi.fill_(0.8)
saved = s1.collect_state_dict()
s2 = NGAState(cfg0, nneurons=10, device=torch.device("cpu"))
s2.restore_state_dict(saved)
check(torch.equal(s1.ema_activity, s2.ema_activity), "NGAState round-trip: ema_activity")
check(torch.equal(s1.novelty_mean, s2.novelty_mean), "NGAState round-trip: novelty_mean")

# --- 2. integration through on_save_checkpoint / reload_neuron_activation_counters ---
N, IN, OUT, GABA_T = 16, 10, 4, 2000
import NGA.layer  # noqa: E402
cfg = NGAConfig(gaba_mode="off", commitment_kind="ema_activity", commitment_c0=0.1,
                novelty_calibration="running_meanvar", breadth_mode="fixed", k_fixed=5,
                breadth_min=5, breadth_max=5)
NGA.layer.install(cfg)

params = make_params(nneurons=N, k=5, gaba_T=GABA_T, output_size=OUT, input_size=IN)
model = make_sdm(params)
opt = torch.optim.SGD(model.parameters(), lr=0.05)
for step in range(4):
    g = torch.Generator().manual_seed(step)
    x = torch.rand(8, IN, generator=g)
    y = torch.randint(0, OUT, (8,), generator=g)
    opt.zero_grad()
    F.cross_entropy(model.sdm_module(x), y).backward()
    opt.step()
    # the real post-batch commitment update only runs inside the patched BaseModel.training_step
    # (which needs a live Trainer for manual_backward); this test drives forward/backward/step by
    # hand, so it calls the same update explicitly, exactly mirroring what that wrapper does.
    model.sdm_module.top_k._nga_state.update_commitment_post_batch(model.sdm_module.top_k)

top_k = model.sdm_module.top_k
check(float(top_k._nga_state.ema_activity.abs().sum()) > 0, "ema_activity became nonzero after training")

ckpt = {}
model.on_save_checkpoint(ckpt)
check("nga_state" in ckpt, "on_save_checkpoint adds an nga_state key")
ckpt["state_dict"] = model.state_dict()

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "ckpt.pt")
    torch.save(ckpt, path)

    params2 = make_params(nneurons=N, k=5, gaba_T=GABA_T, output_size=OUT, input_size=IN,
                           load_from_checkpoint=path)
    model2 = make_sdm(params2)
    model2.params.load_from_checkpoint = path
    model2.reload_neuron_activation_counters()
    check(torch.equal(top_k.neuron_activation_counters, model2.sdm_module.top_k.neuron_activation_counters),
          "neuron_activation_counters restored")
    check(torch.allclose(top_k._nga_state.ema_activity, model2.sdm_module.top_k._nga_state.ema_activity),
          "ema_activity restored via nga_state")
    check(torch.allclose(top_k._nga_state.novelty_mean, model2.sdm_module.top_k._nga_state.novelty_mean),
          "novelty calibration stats restored via nga_state")

    # retain-vs-reset: reset_commitment_on_load=True must zero everything instead of restoring
    cfg.reset_commitment_on_load = True
    params3 = make_params(nneurons=N, k=5, gaba_T=GABA_T, output_size=OUT, input_size=IN,
                           load_from_checkpoint=path)
    model3 = make_sdm(params3)
    model3.params.load_from_checkpoint = path
    model3.reload_neuron_activation_counters()
    check(float(model3.sdm_module.top_k.neuron_activation_counters.abs().sum()) == 0.0,
          "reset_commitment_on_load=True zeroes neuron_activation_counters instead of restoring")
    check(float(model3.sdm_module.top_k._nga_state.ema_activity.abs().sum()) == 0.0,
          "reset_commitment_on_load=True zeroes nga_state buffers instead of restoring")
    cfg.reset_commitment_on_load = False

print("PASS test_checkpoint_roundtrip")
