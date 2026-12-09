"""Recruitment: adjust similarity scores to preferentially route activity toward uncommitted
neurons (spec section 3D). Pure functions of (s, nu, c_hat) -- no state of their own.

s: [B, N] similarity scores. nu: [B] novelty in [0,1]. c_hat: [1, N] commitment in [0,1].
"""
import torch
import torch.nn.functional as F


def _disabled(s, nu, c_hat, cfg):
    return s


def _additive(s, nu, c_hat, cfg):
    return s + cfg.recruitment_lambda * nu.unsqueeze(1) * (1.0 - c_hat)


def _commitment_only(s, nu, c_hat, cfg):
    return s + cfg.recruitment_lambda * (1.0 - c_hat)


def _multiplicative(s, nu, c_hat, cfg):
    return s * (1.0 + cfg.recruitment_lambda * nu.unsqueeze(1) * (1.0 - c_hat))


def _threshold(s, nu, c_hat, cfg):
    return F.relu(s - cfg.recruitment_lambda * c_hat)


_FNS = {
    "disabled": _disabled,
    "additive": _additive,
    "commitment_only": _commitment_only,
    "multiplicative": _multiplicative,
    "threshold": _threshold,
}


def recruit(s, nu, c_hat, cfg):
    return _FNS[cfg.recruitment_mode](s, nu, c_hat, cfg)
