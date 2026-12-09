"""Sparse gating / activation (spec section 3F).

No `entmax` package is installed in this environment (requirements.txt has scipy, not entmax) and
there's no assumed path to install one here, so sparsemax and alpha-entmax are implemented inline.

Two different gradient conventions are used deliberately:
  - AdaptiveTopKGate: the upstream Top_K's own convention -- the inhibition/subtraction threshold
    is computed under `torch.no_grad()` (a plain tensor, like `vals.detach()` in the original
    models/TopK_Act.py and run_variant.py's `inhib.detach()`), giving a straight-through gradient
    of 1 on survivors and 0 elsewhere. This matches how every existing top-k-based method in this
    repo already trains, including at k=1.
  - Sparsemax/entmax: the textbook-exact analytical gradient (a custom autograd.Function,
    `_AlphaEntmaxFn` below), NOT a detached-threshold approximation. This is what actually produces
    the well-known "zero gradient at support size 1" failure the spec asks `gate_mode` to address:
    when support size is 1, sparsemax's output for the active entry is pinned at exactly 1.0 (to
    satisfy the sum-to-1 constraint), so its *gate* gradient is genuinely zero there --
    `gate_mode="multiplicative"` (`h = g * relu(raw)`) fixes this by routing gradient through the
    *value* term instead, which is never pinned. (A detached-threshold sparsemax, like
    AdaptiveTopKGate's convention, would not actually exhibit this problem, which would make the
    two gate_modes indistinguishable -- not what the spec is asking us to validate.)
"""
import torch
import torch.nn.functional as F

from NGA.breadth import breadth_to_temperature


class _AlphaEntmaxFn(torch.autograd.Function):
    """alpha-entmax via bisection (Peters, Niculae & Martins 2019); alpha=2 is exactly sparsemax.
    Forward is a plain (non-differentiable) bisection; backward uses the closed-form analytical
    Jacobian-vector product instead of differentiating through the bisection loop (which would be
    both expensive and, through its boolean branching, actually gradient-free).
    """
    @staticmethod
    def forward(ctx, z, alpha, dim, n_iter):
        with torch.no_grad():
            p = _bisect(z, alpha, dim, n_iter)
        ctx.save_for_backward(p)
        ctx.alpha, ctx.dim = alpha, dim
        return p

    @staticmethod
    def backward(ctx, dY):
        p, = ctx.saved_tensors
        alpha, dim = ctx.alpha, ctx.dim
        if alpha == 2.0:
            gppr = (p > 0).to(p.dtype)                       # 0^0 convention fix for sparsemax
        else:
            gppr = torch.where(p > 0, p.pow(2.0 - alpha), torch.zeros_like(p))
        dX = dY * gppr
        q = dX.sum(dim=dim, keepdim=True) / gppr.sum(dim=dim, keepdim=True).clamp(min=1e-12)
        return dX - q * gppr, None, None, None


def _bisect(z, alpha, dim, n_iter):
    zd = z * (alpha - 1.0)
    max_val = zd.max(dim=dim, keepdim=True).values
    tau_lo = max_val - 1.0
    tau_hi = max_val - float(z.shape[dim]) ** (1.0 - alpha)
    for _ in range(n_iter):
        tau_m = (tau_lo + tau_hi) / 2
        p_m = torch.clamp(zd - tau_m, min=0.0) ** (1.0 / (alpha - 1.0))
        go_up = (p_m.sum(dim=dim, keepdim=True) - 1.0) >= 0
        tau_lo = torch.where(go_up, tau_m, tau_lo)
        tau_hi = torch.where(go_up, tau_hi, tau_m)
    tau = (tau_lo + tau_hi) / 2
    p = torch.clamp(zd - tau, min=0.0) ** (1.0 / (alpha - 1.0))
    return p / p.sum(dim=dim, keepdim=True).clamp(min=1e-12)


def sparsemax(z, dim=-1, n_iter=50):
    return _AlphaEntmaxFn.apply(z, 2.0, dim, n_iter)


def entmax_bisect(z, alpha, dim=-1, n_iter=50):
    assert alpha > 1.0, "entmax requires alpha > 1 (alpha=1 is softmax, not supported here)"
    return _AlphaEntmaxFn.apply(z, alpha, dim, n_iter)


def _adaptive_topk(s_adj, b, raw, cfg):
    with torch.no_grad():
        sorted_vals, _ = torch.sort(s_adj.detach(), dim=1, descending=True)
        idx = b.round().long().clamp(0, s_adj.shape[1] - 1)
        inhib = sorted_vals.gather(1, idx.unsqueeze(1))
    out = F.relu(s_adj - inhib)
    support_size = (out > 0).sum(dim=1)
    return out, dict(support_size=support_size, breadth=b)


def _sparsemax_gate(s_adj, b, raw, cfg):
    temp = breadth_to_temperature(b, cfg)
    g = sparsemax(s_adj / temp.unsqueeze(1), dim=1)
    out = g if cfg.gate_mode == "direct" else g * F.relu(raw)
    support_size = (g > 0).sum(dim=1)
    return out, dict(support_size=support_size, breadth=b)


def _entmax_gate(s_adj, b, raw, cfg):
    temp = breadth_to_temperature(b, cfg)
    g = entmax_bisect(s_adj / temp.unsqueeze(1), cfg.entmax_alpha, dim=1, n_iter=cfg.entmax_n_iter)
    out = g if cfg.gate_mode == "direct" else g * F.relu(raw)
    support_size = (g > 0).sum(dim=1)
    return out, dict(support_size=support_size, breadth=b)


_GATE_FNS = {
    "adaptive_topk": _adaptive_topk,
    "sparsemax": _sparsemax_gate,
    "entmax": _entmax_gate,
}


def gate(s_adj, b, raw, cfg):
    """Returns (h, meta) where meta["support_size"] is an int tensor [B]."""
    return _GATE_FNS[cfg.gate_kind](s_adj, b, raw, cfg)


def upstream_gaba_subtract(top_k, s_adj, cfg):
    """gaba_mode=="compatible": the exact upstream GABA-ramp fixed-k subtract (models/TopK_Act.py),
    applied to NGA's recruitment-adjusted scores instead of the raw ones, holding breadth/gating
    fixed at the proven mechanism so only recruitment's effect is isolated.
    """
    x = s_adj
    curr_k = min(cfg.k_fixed + 1, x.shape[1])
    with torch.no_grad():
        vals, _ = torch.topk(x.detach(), curr_k, dim=1, sorted=False)
        inhib_amount = vals.min(dim=1, keepdim=True).values
        c = top_k.neuron_activation_counters
        lin = 2.0 / top_k.linear_coef_threshold
        gr = torch.clamp(-1.0 + lin * c, -1.0, 1.0).type_as(x)
    out = F.relu(x - gr * inhib_amount)
    support_size = (out > 0).sum(dim=1)
    b = torch.full((x.shape[0],), float(cfg.k_fixed), device=x.device)
    return out, dict(support_size=support_size, breadth=b, gaba_response=gr)
