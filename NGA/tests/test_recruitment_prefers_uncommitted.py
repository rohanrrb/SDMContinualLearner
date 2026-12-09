"""Equal-similarity, unequal-commitment case: recruitment must favor the less-committed neuron
under every active mode, and be a strict no-op when disabled."""
import torch

from NGA import recruitment as recruitment_mod
from NGA.config import NGAConfig
from NGA.tests._check import check

s = torch.tensor([[0.5, 0.5, 0.5]])
nu = torch.tensor([0.8])
c_hat = torch.tensor([[0.0, 0.9, 0.0]])  # neuron 1 highly committed; 0 and 2 equally uncommitted

for mode in ["additive", "commitment_only", "multiplicative"]:
    cfg = NGAConfig(recruitment_mode=mode, recruitment_lambda=1.0)
    adj = recruitment_mod.recruit(s, nu, c_hat, cfg)
    check(float(adj[0, 0]) > float(adj[0, 1]),
          f"{mode}: equal-similarity, lower-commitment neuron gets a higher adjusted score")
    check(abs(float(adj[0, 0]) - float(adj[0, 2])) < 1e-6,
          f"{mode}: equal commitment -> equal adjusted score")

cfg_dis = NGAConfig(recruitment_mode="disabled")
check(torch.equal(recruitment_mod.recruit(s, nu, c_hat, cfg_dis), s), "disabled: recruitment is a no-op")

cfg_thresh = NGAConfig(recruitment_mode="threshold", recruitment_lambda=1.0)
adj_t = recruitment_mod.recruit(s, nu, c_hat, cfg_thresh)
check(float(adj_t[0, 1]) < float(adj_t[0, 0]), "threshold mode: the committed neuron's score is suppressed more")

# commitment_only must NOT depend on novelty (no nu term), unlike additive/multiplicative
cfg_co = NGAConfig(recruitment_mode="commitment_only", recruitment_lambda=1.0)
adj_lo_nu = recruitment_mod.recruit(s, torch.tensor([0.01]), c_hat, cfg_co)
adj_hi_nu = recruitment_mod.recruit(s, torch.tensor([0.99]), c_hat, cfg_co)
check(torch.equal(adj_lo_nu, adj_hi_nu), "commitment_only: recruitment ignores novelty entirely")

print("PASS test_recruitment_prefers_uncommitted")
