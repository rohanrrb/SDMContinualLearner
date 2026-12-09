"""Breadth must be monotone/bounded per mode, the breadth_max regression guard against the
documented s=5M/0.294 dense-phase failure must actually reject wide configs, and the shuffled
control must permute (not alter) the realized value distribution."""
import torch

from NGA import breadth as breadth_mod
from NGA.config import NGAConfig
from NGA.state import NGAState
from NGA.tests._check import check

state = NGAState(NGAConfig(), 1000, torch.device("cpu"))
nu = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])

cfg = NGAConfig(breadth_mode="linear", breadth_min=10, breadth_max=50)
b = breadth_mod.breadth(nu, cfg, state)
check(bool((b[1:] >= b[:-1]).all()), "linear breadth is monotonically non-decreasing in novelty")
check(float(b.min()) >= 10 and float(b.max()) <= 50, "linear breadth stays within [breadth_min, breadth_max]")

cfg = NGAConfig(breadth_mode="sigmoid", breadth_min=10, breadth_max=50, breadth_sigmoid_temp=0.1)
b = breadth_mod.breadth(nu, cfg, state)
check(bool((b[1:] >= b[:-1] - 1e-6).all()), "sigmoid breadth is monotonically non-decreasing in novelty")

cfg = NGAConfig(breadth_mode="threshold", breadth_min=10, breadth_max=50, breadth_threshold=0.5)
b = breadth_mod.breadth(nu, cfg, state)
check(float(b[0]) == 10.0 and float(b[-1]) == 50.0, "threshold breadth switches cleanly between min and max")

cfg = NGAConfig(breadth_mode="fixed", k_fixed=20, breadth_min=10, breadth_max=50)
b = breadth_mod.breadth(nu, cfg, state)
check(bool((b == 20).all()), "fixed breadth ignores novelty entirely")

try:
    NGAConfig(breadth_max=1000).validate()
    raise AssertionError("expected breadth_max close to N=1000 to be rejected")
except ValueError:
    print("  ok: breadth_max regression guard rejects widths at/above N (the s=5M/0.294 failure mode)")

cfg = NGAConfig(breadth_mode="shuffled", breadth_min=10, breadth_max=50, breadth_shuffle_seed=7)
nu_rand = torch.rand(20)
b_real = breadth_mod._linear(nu_rand, cfg, state)
b_shuf = breadth_mod.breadth(nu_rand, cfg, state)
check(sorted(b_real.tolist()) == sorted(b_shuf.tolist()), "shuffled breadth preserves the value multiset")
check(not torch.equal(b_real, b_shuf), "shuffled breadth actually permutes rather than passing through unchanged")

print("PASS test_breadth_behavior")
