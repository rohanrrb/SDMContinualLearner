"""Sparsemax/entmax at support size 1: `gate_mode="direct"` must give exactly zero gradient (the
documented failure mode, verified here rather than assumed), and `gate_mode="multiplicative"`
(h = g * relu(raw)) must give nonzero gradient in the same configuration.
"""
import torch

from NGA.gates import entmax_bisect, sparsemax
from NGA.tests._check import check


def support1_input():
    z = torch.tensor([[10.0, 0.0, -1.0, -2.0, -3.0]], requires_grad=True)
    return z


for name, fn in [("sparsemax", lambda z: sparsemax(z, dim=1)),
                  ("entmax(alpha=1.5)", lambda z: entmax_bisect(z, 1.5, dim=1))]:
    z = support1_input()
    g = fn(z)
    check(int((g > 0).sum()) == 1, f"{name}: support size is 1 for this input")
    check(abs(float(g.max()) - 1.0) < 1e-5, f"{name}: the single active entry is ~1.0")

    # direct mode: h = g, loss = g.sum() -> gradient must be (numerically) zero
    z_direct = support1_input()
    g_direct = fn(z_direct)
    g_direct.sum().backward()
    check(float(z_direct.grad.abs().max()) < 1e-5,
          f"{name} direct mode: zero gradient at support size 1 (documented failure mode)")

    # multiplicative mode: h = g * relu(raw), raw == z here -> gradient must be nonzero
    z_mult = support1_input()
    g_mult = fn(z_mult)
    h_mult = g_mult * torch.relu(z_mult)
    h_mult.sum().backward()
    check(float(z_mult.grad.abs().max()) > 1e-3,
          f"{name} multiplicative mode: nonzero gradient at support size 1 (the fix)")

print("PASS test_gate_support1_grad")
