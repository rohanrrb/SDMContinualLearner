"""E7 scorer plugin for NGA (NGA-4-no_breadth). Mirrors NGA/layer.py's readonly_forward, as Thilina's
analysis/fourmeth_cpga_sparsity_dead.py:post_acts_nga does. The run's nga_config.json is found from the
calling score_run frame (its local `d`). k overrides k_fixed so the read-k rule (10k) applies."""
import inspect, json, dataclasses
import torch
from NGA import breadth as breadth_mod, commitment as commitment_mod, gates as gates_mod
from NGA import novelty as novelty_mod, recruitment as recruitment_mod
from NGA.config import NGAConfig
from NGA.state import NGAState


def _run_dir():
    for fr in inspect.stack():
        if fr.function == "score_run":
            return fr.frame.f_locals["d"]
    raise RuntimeError("called outside score_run")


@torch.no_grad()
def post_acts(ck, k, s, X):
    cfg_dict = json.load(open(f"{_run_dir()}/nga_config.json"))["config"]
    trained_k = cfg_dict.get("k_fixed")
    cfg = NGAConfig(**cfg_dict)
    if k != trained_k:  # read-k: widen the fixed breadth only
        cfg = dataclasses.replace(cfg, k_fixed=k, breadth_min=min(cfg.breadth_min, k), breadth_max=max(cfg.breadth_max, k))
    W = ck["state_dict"]["sdm_module.fc1.weight"]
    N = W.shape[0]
    state = NGAState(cfg, N, W.device)
    state.restore_state_dict(ck["nga_state"])
    top_k = type("TopKStub", (), {})()
    top_k.neuron_activation_counters = ck["gaba_neuron_activation_counters"]
    sims = X @ W.T
    a = torch.relu(sims)
    c_hat = commitment_mod.c_hat(top_k, state, cfg)
    nu = novelty_mod.novelty(a, cfg, state, update=False)
    s_adj = recruitment_mod.recruit(a, nu, c_hat, cfg)
    if cfg.gaba_mode == "compatible":
        post, _ = gates_mod.upstream_gaba_subtract(top_k, s_adj, cfg)
    else:
        post, _ = gates_mod.gate(s_adj, breadth_mod.breadth(nu, cfg, state), a, cfg)
    return post, torch.ones(N, dtype=torch.bool)
