"""Assembly breadth: how many (or how diffusely) neurons fire, as a bounded function of novelty
(spec section 3E). Returns a float tensor [B] in [breadth_min, breadth_max]; gates.py rounds this
to an integer per-row k for adaptive top-k, or maps it to a temperature for sparsemax/entmax.
"""
import torch


def _fixed(nu, cfg, state):
    return torch.full_like(nu, float(cfg.k_fixed)).clamp(cfg.breadth_min, cfg.breadth_max)


def _linear(nu, cfg, state):
    return cfg.breadth_min + nu * (cfg.breadth_max - cfg.breadth_min)


def _sigmoid(nu, cfg, state):
    z = torch.sigmoid((nu - 0.5) / max(cfg.breadth_sigmoid_temp, 1e-6))
    return cfg.breadth_min + z * (cfg.breadth_max - cfg.breadth_min)


def _threshold(nu, cfg, state):
    return torch.where(nu >= cfg.breadth_threshold,
                        torch.full_like(nu, float(cfg.breadth_max)),
                        torch.full_like(nu, float(cfg.breadth_min)))


def _shuffled(nu, cfg, state):
    real = _linear(nu, cfg, state)
    perm = torch.randperm(real.shape[0], generator=state.shuffle_gen(cfg.breadth_shuffle_seed)).to(real.device)
    return real[perm]


_FNS = {
    "fixed": _fixed,
    "linear": _linear,
    "sigmoid": _sigmoid,
    "threshold": _threshold,
    "shuffled": _shuffled,
}


def breadth(nu, cfg, state):
    with torch.no_grad():
        b = _FNS[cfg.breadth_mode](nu, cfg, state)
        return b.clamp(cfg.breadth_min, cfg.breadth_max)


def breadth_to_k(b, cfg, max_n):
    with torch.no_grad():
        return b.round().long().clamp(1, max_n)


def breadth_to_temperature(b, cfg):
    with torch.no_grad():
        if not cfg.gate_temp_from_breadth:
            return torch.full_like(b, cfg.gate_temperature)
        return (cfg.gate_temperature / b.clamp(min=1.0))
