"""Selective (commitment-dependent) plasticity (spec section 3G).

Hooks are registered once per model instance, on fc1.weight / purkinje_layer.weight, by
NGA/layer.py's SDMBase.__init__ patch (needs live per-instance parameter tensors, so this can't
be a pure class-level monkeypatch like the Top_K.forward patch). They fire inside
`manual_backward`, i.e. *before* `clip_grad_norm_` and `opt.step()` in Base_Model.training_step --
this is what makes grad clipping and (for SGDM) the optimizer's momentum buffer act on the
already-scaled gradient, so the intended per-neuron update scaling actually reaches the parameter,
not just the instantaneous gradient.

The hook reads `top_k._nga_plasticity_vec`, stashed fresh every forward pass (in NGA/layer.py's
patched Top_K.forward, using the SAME c_hat already computed for recruitment that step) -- so
plasticity decisions use pre-batch commitment, exactly like recruitment and novelty.
"""
import torch


def _linear(c_hat, c_raw, cfg):
    return cfg.plasticity_p_min + (1.0 - cfg.plasticity_p_min) * (1.0 - c_hat)


def _inverse(c_hat, c_raw, cfg):
    return cfg.plasticity_p_min + (1.0 - cfg.plasticity_p_min) / (1.0 + c_raw / max(cfg.plasticity_c0, 1e-6))


def _exponential(c_hat, c_raw, cfg):
    return cfg.plasticity_p_min + (1.0 - cfg.plasticity_p_min) * torch.exp(-c_raw / max(cfg.plasticity_c0, 1e-6))


_FNS = {"linear": _linear, "inverse": _inverse, "exponential": _exponential}


def plasticity_scale(c_hat, c_raw, cfg):
    """Returns a [1, N] tensor in [p_min, 1]. c_hat: normalized commitment (default path).
    c_raw: raw (unnormalized) commitment, used by the inverse/exponential alternatives so they
    can be tuned on their own independent timescale (plasticity_c0) rather than reusing
    recruitment's c_hat normalization.
    """
    with torch.no_grad():
        return _FNS[cfg.plasticity_mode](c_hat, c_raw, cfg).clamp(cfg.plasticity_p_min, 1.0)


def install_plasticity_hooks(cfg, top_k, fc1, purkinje_layer):
    if cfg.plasticity_scope == "disabled":
        return

    def scale_rows(grad):
        vec = getattr(top_k, "_nga_plasticity_vec", None)
        if vec is None:
            return grad
        return grad * vec.t().to(grad.device)   # [N,1] broadcasts over fc1.weight's [N, input_size]

    def scale_cols(grad):
        vec = getattr(top_k, "_nga_plasticity_vec", None)
        if vec is None:
            return grad
        return grad * vec.to(grad.device)        # [1,N] broadcasts over purkinje_layer.weight's [n_classes, N]

    if cfg.plasticity_scope in ("input", "both"):
        fc1.weight.register_hook(scale_rows)
    if cfg.plasticity_scope in ("output", "both"):
        purkinje_layer.weight.register_hook(scale_cols)
