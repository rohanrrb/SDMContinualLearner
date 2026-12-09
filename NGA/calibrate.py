"""Read-only calibration: tune one NGAConfig field (typically breadth_max, or gate_temperature for
sparsemax/entmax) so the average number of active neurons matches a sparsity budget (k=10 or
k=1), exactly as EXPERIMENTS.md's evaluation grid already asks for non-fixed-k methods ("tune it
so the average number of active neurons per input is 10 and 1, in place of k").

Must only be called with validation (or training) data -- never test data -- and must run after
NGA.layer.install(cfg) so sdm_logging.callback.readonly_forward is already the NGA version.
Mutates `cfg` in place (the same object every patched function closes over), so the calibrated
value is what the subsequent training run actually uses.
"""
import torch

import sdm_logging.callback as cb


def avg_active(model, x):
    with torch.no_grad():
        _, post, _ = cb.readonly_forward(model, x)
    return (post > 0).float().sum(dim=1).mean().item()


def calibrate_param(model, val_x, target_avg_active, cfg, field_name="breadth_max", lo=None, hi=None, iters=20):
    """Bisects `field_name` so avg_active(model, val_x) ~= target_avg_active. Assumes avg_active is
    monotonically non-decreasing in the field (true for breadth_max; for gate_temperature, which
    has the opposite relationship for sparsemax/entmax, pass lo > hi to bisect the other way).
    """
    orig = getattr(cfg, field_name)
    caster = type(orig)
    lo_v = float(lo) if lo is not None else 1.0
    hi_v = float(hi) if hi is not None else float(orig) * 4
    increasing = avg_active_at(model, val_x, cfg, field_name, hi_v, caster) >= \
        avg_active_at(model, val_x, cfg, field_name, lo_v, caster)
    for _ in range(iters):
        mid = (lo_v + hi_v) / 2
        a = avg_active_at(model, val_x, cfg, field_name, mid, caster)
        go_up = (a < target_avg_active) if increasing else (a > target_avg_active)
        if go_up:
            lo_v = mid
        else:
            hi_v = mid
    final = caster(round((lo_v + hi_v) / 2))
    setattr(cfg, field_name, final)
    return final, avg_active(model, val_x)


def avg_active_at(model, val_x, cfg, field_name, value, caster):
    setattr(cfg, field_name, caster(round(value)) if caster is int else caster(value))
    return avg_active(model, val_x)
