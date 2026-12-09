"""Persistent NGA state: commitment buffers beyond the reused `neuron_activation_counters`,
novelty-calibration running statistics, and the post-batch commitment update.

Deliberately NOT registered via nn.Module.register_buffer: that would make these tensors part of
model.state_dict() under strict-key-matching rules, which breaks the moment a checkpoint is
loaded that didn't have these exact keys (e.g. a plain, non-NGA pretrained checkpoint). Instead
this state is saved/restored explicitly by monkeypatched checkpoint hooks (see layer.py), so it
never interacts with torch's strict load_state_dict matching.
"""
import torch


class NGAState:
    def __init__(self, cfg, nneurons, device):
        self.cfg = cfg
        self.N = nneurons
        self.device = device
        z = lambda: torch.zeros(1, nneurons, device=device)
        # alternative commitment measures (activation_count reuses Top_K.neuron_activation_counters)
        self.gate_mass = z()
        self.ema_activity = z()
        self.grad_importance = z()
        self.weighted_activity = z()
        # novelty calibration running stats (causal: always read before being updated)
        self.novelty_mean = torch.tensor(0.5, device=device)
        self.novelty_var = torch.tensor(1.0, device=device)
        self.novelty_q_lo = torch.tensor(cfg.novelty_fixed_lo, device=device)
        self.novelty_q_hi = torch.tensor(cfg.novelty_fixed_hi, device=device)
        self._shuffle_gens = {}
        # per-batch scratch, consumed by update_commitment_post_batch()
        self._pending = None

    def shuffle_gen(self, seed):
        if seed not in self._shuffle_gens:
            g = torch.Generator(device="cpu")
            g.manual_seed(seed)
            self._shuffle_gens[seed] = g
        return self._shuffle_gens[seed]

    def stash_batch_activity(self, fired, s, h, grad_hook_target=None):
        """Called once per training forward. `fired`/`s`/`h` are detached; the actual post-batch
        update (update_commitment_post_batch) runs after opt.step() so measures that depend on
        gradients (grad_importance) see this batch's realized update, per the spec's "commitment
        update from current assembly's activity" (post-batch, using this batch's actual activity).
        """
        self._pending = dict(fired=fired.detach(), s=s.detach(), h=h.detach())

    def update_commitment_post_batch(self, top_k):
        if self._pending is None:
            return
        p = self._pending
        self._pending = None
        with torch.no_grad():
            fired = p["fired"].float()
            self.gate_mass += p["h"].sum(0, keepdim=True)
            rate = self.cfg.commitment_ema_rate
            self.ema_activity.mul_(1 - rate).add_(rate * fired.mean(0, keepdim=True))
            w = top_k._nga_outgoing_weight_norm_fn() if hasattr(top_k, "_nga_outgoing_weight_norm_fn") else None
            if w is not None:
                self.weighted_activity += (fired.sum(0, keepdim=True) * w)
            gi = getattr(top_k, "_nga_grad_importance_batch", None)
            if gi is not None:
                self.grad_importance += gi
                top_k._nga_grad_importance_batch = None

    def collect_state_dict(self):
        out = {k: v.clone() for k, v in vars(self).items() if torch.is_tensor(v)}
        out["novelty_q_lo"] = self.novelty_q_lo.clone()
        out["novelty_q_hi"] = self.novelty_q_hi.clone()
        return out

    def restore_state_dict(self, d):
        for k, v in d.items():
            cur = getattr(self, k, None)
            if torch.is_tensor(cur) and torch.is_tensor(v) and cur.shape == v.shape:
                cur.copy_(v.to(cur.device))

    def reset_commitment(self, top_k):
        top_k.neuron_activation_counters.zero_()
        self.gate_mass.zero_()
        self.ema_activity.zero_()
        self.grad_importance.zero_()
        self.weighted_activity.zero_()
