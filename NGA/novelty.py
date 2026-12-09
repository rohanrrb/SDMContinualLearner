"""Novelty estimation + calibration (spec section 3B).

Every function here takes `s` = post-ReLU similarity scores (already detached by the caller in
NGA/layer.py, and detached again here defensively since the spec requires novelty be detached
from the computational graph). `calibrate(..., update=...)` must be called with `update=False` on
every eval/validation/readonly path -- that is the hard no-leakage/no-mutation requirement.
"""
import torch

EPS = 1e-6


def _raw_max_sim(s, cfg, state):
    return 1.0 - s.max(dim=1).values


def _raw_topm_mean(s, cfg, state):
    m = min(cfg.novelty_topm, s.shape[1])
    return 1.0 - s.topk(m, dim=1).values.mean(dim=1)


def _raw_constant(s, cfg, state):
    return torch.full((s.shape[0],), cfg.novelty_constant, device=s.device, dtype=s.dtype)


def _raw_shuffled(s, cfg, state):
    raw = _raw_max_sim(s, cfg, state)
    perm = torch.randperm(raw.shape[0], generator=state.shuffle_gen(cfg.novelty_shuffle_seed)).to(raw.device)
    return raw[perm]


_RAW_FNS = {
    "max_sim": _raw_max_sim,
    "topm_mean": _raw_topm_mean,
    "constant": _raw_constant,
    "shuffled": _raw_shuffled,
}


def compute_raw(s, cfg, state):
    with torch.no_grad():
        return _RAW_FNS[cfg.novelty_kind](s.detach(), cfg, state)


def _calibrate_none(raw, cfg, state, update):
    return raw.clamp(0.0, 1.0)


def _calibrate_fixed(raw, cfg, state, update):
    lo, hi = cfg.novelty_fixed_lo, cfg.novelty_fixed_hi
    return ((raw - lo) / max(hi - lo, EPS)).clamp(0.0, 1.0)


def _calibrate_meanvar(raw, cfg, state, update):
    mean, var = state.novelty_mean, state.novelty_var   # read PRE-batch stats (causal)
    z = (raw - mean) / torch.sqrt(var + EPS)
    out = torch.sigmoid(z)
    if update:
        rate = cfg.novelty_ema_rate
        batch_mean = raw.mean()
        batch_var = raw.var(unbiased=False)
        state.novelty_mean.mul_(1 - rate).add_(rate * batch_mean)
        state.novelty_var.mul_(1 - rate).add_(rate * batch_var)
    return out


def _calibrate_quantile(raw, cfg, state, update):
    lo, hi = state.novelty_q_lo, state.novelty_q_hi    # read PRE-batch stats (causal)
    out = ((raw - lo) / (hi - lo).clamp(min=EPS)).clamp(0.0, 1.0)
    if update:
        rate = cfg.novelty_ema_rate
        batch_lo = torch.quantile(raw, cfg.novelty_quantile_lo)
        batch_hi = torch.quantile(raw, cfg.novelty_quantile_hi)
        state.novelty_q_lo.mul_(1 - rate).add_(rate * batch_lo)
        state.novelty_q_hi.mul_(1 - rate).add_(rate * batch_hi)
    return out


_CALIBRATE_FNS = {
    "none": _calibrate_none,
    "fixed_threshold": _calibrate_fixed,
    "running_meanvar": _calibrate_meanvar,
    "running_quantile": _calibrate_quantile,
}


def calibrate(raw, cfg, state, update: bool):
    with torch.no_grad():
        return _CALIBRATE_FNS[cfg.novelty_calibration](raw, cfg, state, update).clamp(0.0, 1.0)


def novelty(s, cfg, state, update: bool):
    """Full pipeline: raw novelty -> calibrated novelty in [0,1], shape [B]."""
    return calibrate(compute_raw(s, cfg, state), cfg, state, update)
