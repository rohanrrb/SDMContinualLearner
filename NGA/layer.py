"""Monkeypatch glue that installs NGA over the upstream SDM model, following run_variant.py's
established pattern (patch classes at runtime, never edit files on disk). install(cfg) is
idempotent-guarded (raises on a second call) since it patches global class state.

Patches, and why each is needed:
  - models.SDM_Base.SDMBase.__init__   per-instance state: NGAState, the weighted_activity
                                        cross-module hook, and the plasticity grad hooks all need
                                        a live model instance's fc1/top_k/purkinje_layer, which a
                                        class-level Top_K.forward patch alone can't reach.
  - models.TopK_Act.Top_K.forward      the actual NGA forward pass (see docstring below).
  - models.Base_Model.BaseModel.training_step   post-opt.step() commitment update.
  - models.Base_Model.BaseModel.on_save_checkpoint /
    reload_neuron_activation_counters  persist/restore NGA state beyond the reused
                                        neuron_activation_counters buffer (see NGA/state.py).
  - sdm_logging.callback.readonly_forward   side-effect-free re-derivation of NGA's forward math,
                                        exactly mirroring how run_variant.py replaces this for its
                                        own variants.
"""
import dataclasses

import torch
import torch.nn.functional as F

from NGA import breadth as breadth_mod
from NGA import commitment as commitment_mod
from NGA import gates as gates_mod
from NGA import novelty as novelty_mod
from NGA import plasticity as plasticity_mod
from NGA import recruitment as recruitment_mod
from NGA.state import NGAState

_INSTALLED = False


def install(cfg):
    global _INSTALLED
    if _INSTALLED:
        raise RuntimeError("NGA.layer.install() called twice in one process")
    _INSTALLED = True
    cfg.validate()

    import models.Base_Model as bm
    import models.SDM_Base as sdmb
    import models.TopK_Act as tk
    import sdm_logging.callback as cb

    orig_sdmbase_init = sdmb.SDMBase.__init__

    def sdmbase_init(self, *args, **kwargs):
        orig_sdmbase_init(self, *args, **kwargs)
        self.top_k._nga_cfg = cfg
        self.top_k._nga_state = NGAState(cfg, self.nneurons, self.params.device)
        commitment_mod.install_outgoing_weight_fn(self.top_k, self.purkinje_layer)
        plasticity_mod.install_plasticity_hooks(cfg, self.top_k, self.fc1, self.purkinje_layer)
    sdmb.SDMBase.__init__ = sdmbase_init

    def forward(self, x, k_dim=1, layer_ind=None):
        assert k_dim == 1 and "GABA_SWITCH" in self.params.k_approach
        state = self._nga_state
        s = F.relu(x)
        c_raw = commitment_mod.read(self, state, cfg)
        c_hat = commitment_mod.normalize(c_raw, cfg)
        nu_raw = novelty_mod.compute_raw(s, cfg, state)
        nu = novelty_mod.calibrate(nu_raw, cfg, state, update=self.training)
        s_adj = recruitment_mod.recruit(s, nu, c_hat, cfg)
        if cfg.gaba_mode == "compatible":
            h, meta = gates_mod.upstream_gaba_subtract(self, s_adj, cfg)
        else:
            b = breadth_mod.breadth(nu, cfg, state)
            h, meta = gates_mod.gate(s_adj, b, s, cfg)
        fired = (h > 0)
        if self.training:
            # counter/commitment mutations are train-only (unlike upstream Top_K.forward, which
            # increments neuron_activation_counters on every pass, train or eval -- a known,
            # documented quirk in docs/LOGGING_SPEC.md that all prior SDMLP/E4 results share. NGA
            # deliberately does not replicate it: the spec explicitly requires eval passes never
            # mutate commitment/novelty state, which matters more here since commitment actively
            # drives recruitment/breadth/plasticity, not just a GABA-ramp threshold.
            self.neuron_activation_counters += torch.sum(fired, dim=0, keepdim=True)
            if cfg.commitment_kind == "grad_importance" and h.requires_grad:
                commitment_mod.install_grad_importance_hook(h, self)
            state.stash_batch_activity(fired, s, h)
        self._nga_plasticity_vec = (plasticity_mod.plasticity_scale(c_hat, c_raw, cfg)
                                     if cfg.plasticity_scope != "disabled" else None)
        self._nga_last_meta = dict(novelty_raw=nu_raw.detach(), novelty=nu.detach(),
                                    commitment=c_hat.detach(), **meta)
        return h
    tk.Top_K.forward = forward

    orig_training_step = bm.BaseModel.training_step

    def training_step(self, batch, batch_idx):
        loss = orig_training_step(self, batch, batch_idx)
        top_k = self.sdm_module.top_k
        top_k._nga_state.update_commitment_post_batch(top_k)
        return loss
    bm.BaseModel.training_step = training_step

    orig_on_save = bm.BaseModel.on_save_checkpoint

    def on_save_checkpoint(self, checkpoint):
        orig_on_save(self, checkpoint)
        checkpoint["nga_state"] = self.sdm_module.top_k._nga_state.collect_state_dict()
        checkpoint["nga_config"] = dataclasses.asdict(cfg)
    bm.BaseModel.on_save_checkpoint = on_save_checkpoint

    orig_reload = bm.BaseModel.reload_neuron_activation_counters

    def reload_neuron_activation_counters(self):
        orig_reload(self)  # upstream: reloads neuron_activation_counters under its own guards
        top_k = self.sdm_module.top_k
        if cfg.reset_commitment_on_load:
            top_k._nga_state.reset_commitment(top_k)
            return
        full_cpkt = torch.load(self.params.load_from_checkpoint, map_location=self.device)
        nga_state_dict = full_cpkt.get("nga_state")
        if nga_state_dict is not None:
            top_k._nga_state.restore_state_dict(nga_state_dict)
        del full_cpkt
    bm.BaseModel.reload_neuron_activation_counters = reload_neuron_activation_counters

    @torch.no_grad()
    def readonly_forward(model, x):
        p = model.params
        m = model.sdm_module
        top_k = m.top_k
        state = top_k._nga_state
        x = x.flatten(start_dim=1)
        if p.all_positive_weights:
            x = F.relu(x)
        if p.norm_addresses:
            x = x / torch.norm(x, dim=1, keepdim=True)
        sims = m.fc1(x)
        s = F.relu(sims)
        c_hat = commitment_mod.c_hat(top_k, state, cfg)
        nu = novelty_mod.novelty(s, cfg, state, update=False)
        s_adj = recruitment_mod.recruit(s, nu, c_hat, cfg)
        if cfg.gaba_mode == "compatible":
            post, _ = gates_mod.upstream_gaba_subtract(top_k, s_adj, cfg)
        else:
            b = breadth_mod.breadth(nu, cfg, state)
            post, _ = gates_mod.gate(s_adj, b, s, cfg)
        logits = m.purkinje_layer(post)
        return sims, post, logits

    import inspect
    assert list(inspect.signature(cb.readonly_forward).parameters) == ["model", "x"], "logger signature changed"
    cb.readonly_forward = readonly_forward

    return cfg
