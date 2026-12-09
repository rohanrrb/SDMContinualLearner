"""Neuronal commitment measures + normalizers (spec section 3C).

All measures return a raw per-neuron commitment tensor shaped [1, N]; normalizers map that to
c_hat in [0,1]. `read(top_k, state)` is called fresh every forward (train and eval) and must not
itself mutate state -- only `update_commitment_post_batch` (called post-opt.step(), train only)
accumulates new commitment. This is what keeps validation/test passes non-mutating.
"""
import torch

EPS = 1e-6


def _read_activation_count(top_k, state):
    return top_k.neuron_activation_counters


def _read_gate_mass(top_k, state):
    return state.gate_mass


def _read_ema_activity(top_k, state):
    return state.ema_activity


def _read_grad_importance(top_k, state):
    return state.grad_importance


def _read_weighted_activity(top_k, state):
    return state.weighted_activity


_READ_FNS = {
    "activation_count": _read_activation_count,
    "gate_mass": _read_gate_mass,
    "ema_activity": _read_ema_activity,
    "grad_importance": _read_grad_importance,
    "weighted_activity": _read_weighted_activity,
}


def read(top_k, state, cfg):
    with torch.no_grad():
        return _READ_FNS[cfg.commitment_kind](top_k, state).detach()


def _norm_saturating(c, c0):
    return c / (c + c0)


def _norm_exponential(c, c0):
    return 1.0 - torch.exp(-c / max(c0, EPS))


def _norm_relative_max(c, c0):
    m = c.max().clamp(min=EPS)
    return c / m


_NORM_FNS = {
    "saturating": _norm_saturating,
    "exponential": _norm_exponential,
    "relative_max": _norm_relative_max,
}


def normalize(c, cfg):
    with torch.no_grad():
        return _NORM_FNS[cfg.commitment_normalizer](c, cfg.commitment_c0).clamp(0.0, 1.0)


def c_hat(top_k, state, cfg):
    return normalize(read(top_k, state, cfg), cfg)


def install_grad_importance_hook(h, top_k):
    """Stash abs(h_i * dL/dh_i), summed over the batch, for update_commitment_post_batch to pick
    up after opt.step(). Only called when commitment_kind=="grad_importance" and self.training.
    """
    def _hook(grad):
        contrib = (h.detach() * grad.detach()).abs().sum(0, keepdim=True)
        prev = getattr(top_k, "_nga_grad_importance_batch", None)
        top_k._nga_grad_importance_batch = contrib if prev is None else prev + contrib
    h.register_hook(_hook)


def install_outgoing_weight_fn(top_k, purkinje_layer):
    """Wires up the weighted_activity measure's cross-module dependency (outgoing-weight norm
    lives on the sibling purkinje_layer, not on Top_K); see NGA/layer.py's SDMBase.__init__ patch.
    """
    top_k._nga_outgoing_weight_norm_fn = lambda: purkinje_layer.weight.detach().norm(dim=0, keepdim=True)
