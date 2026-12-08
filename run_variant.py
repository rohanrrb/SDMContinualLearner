"""
SDMLP with a per-neuron excitability threshold theta (a lifetime-sparsity notion on top of
Top-K's population sparsity). Everything else is run_logged.py unchanged: same model, data,
GABA switch, optimizer, schedule and logging. Upstream files are not modified; the Top-K
forward and the logger's read-only forward are patched at runtime.

  score_i = ReLU(a_i - theta_i)                      (a = ReLU(cosine similarity))
  out_i   = ReLU(score_i - lambda_i * I)             (I = (k+1)-th largest score; lambda = GABA response)

Variants (theta is a buffer, not trained by backprop):
  maturation : theta_i = beta * u_i / (u_i + U),  u_i = max(0, C_i - s)
               C_i = the GABA activation counter, s = GABA threshold. Excitability falls
               monotonically with use after the neuron has switched (matured); never recovers.
  homeostatic: theta_i += eta * (r_i - k/N) each training step for switched neurons,
               r_i = fraction of the batch the neuron fired for; clipped to [-clip, clip].
               Intrinsic homeostatic plasticity toward a target lifetime firing rate k/N.
  flyout     : theta = 0. Output learning is associative, as in the fly mushroom body: the loss
               gradient reaches only the target-class logit (dL/dlogit_j for j != target is set
               to 0), so active neurons' synapses to wrong classes are never decremented.
  neurogenesis: theta = 0. Neurons are born over training: --n0 at the start, then --cohort
               more every --every epochs (fixed schedule, not tied to task boundaries). Unborn
               neurons output 0, get no gradient and are not counted; a newborn starts with
               GABA counter 0, i.e. excitatory, and goes through its own GABA switch.
  aux        : theta = 0. Usage-weighted switch loss, a Switch-Transformer load-balancing loss adapted to
               continual learning:   L = CE + alpha * sum_i g(f_i) * P_i
                 P_i = mean over the batch of neuron i's post-activation (nonzero only for winners, so
                       the gradient still reaches winning neurons only, as in plain SDMLP)
                 f_i = N * u_i / sum_j u_j, the neuron's share of usage (mean 1);
                       --auxf life : u_i = max(0, C_i - s), lifetime use since its GABA switch (default)
                       --auxf batch: u_i = wins of switched neuron i in this batch (Switch Transformer's f)
                 --auxf cls  : class-conditional (E5 v4): for an input of class y, g_iy = o_iy / (o_iy + U) with
                               o_iy = neuron i's lifetime post-switch wins on classes other than y (labels are
                               used, task boundaries are not); idle neurons and neurons used for y are free
                 --auxf sat  : g = u_i / (u_i + U) (--auxU), replaces g(f) below: importance that saturates,
                               ~0 for idle neurons and ~1 for any established one (E5 v2, see EXPERIMENTS.md)
                 --aux_on threshold: the loss's gradient goes only to a per-neuron threshold theta (subtracted
                               before top-k, clipped to [0, --aux_bmax]), never to the weights (E5 v3)
                 g(f) = max(0, f - 1) with --aux_sided one (default): only over-used neurons are pushed;
                        f - 1 with --aux_sided two: under-used winners are also pulled toward the input.
               The gradient pushes an over-used winner's response to the current input down, so it loses
               the top-k competition for inputs it is not clearly best at, and the next-best (less-used)
               neuron wins. Nothing pulls silent neurons toward the data (the homeostatic trap).

  .venv/bin/python run_variant.py --variant maturation --seed 0 --k 10 --gaba_T 500000 --run_id X
"""
import json
import os
import runpy
import sys

import torch
import torch.nn.functional as F

VARIANT_ARGS = {"--variant": str, "--beta": float, "--U": float, "--eta": float, "--clip": float,
                "--n0": int, "--cohort": int, "--every": int,
                "--alpha": float, "--auxf": str, "--aux_sided": str, "--auxU": float, "--aux_on": str, "--aux_bmax": float}
DEFAULTS = {"--beta": 0.05, "--U": 1e6, "--eta": 1e-4, "--clip": 0.1, "--n0": 400, "--cohort": 50, "--every": 700,
            "--alpha": 0.05, "--auxf": "life", "--aux_sided": "one", "--auxU": 1e5, "--aux_on": "weights", "--aux_bmax": 0.1}

# split our args from run_logged.py's
argv, cfg = [sys.argv[0]], dict(DEFAULTS)
it = iter(sys.argv[1:])
for a in it:
    if a in VARIANT_ARGS:
        cfg[a] = VARIANT_ARGS[a](next(it))
    else:
        argv.append(a)
variant = cfg.get("--variant")
VARIANTS = ("maturation", "homeostatic", "flyout", "neurogenesis", "aux")
assert variant in VARIANTS, "--variant " + "|".join(VARIANTS)
BETA, U, ETA, CLIP = cfg["--beta"], cfg["--U"], cfg["--eta"], cfg["--clip"]
N0, COHORT, EVERY = cfg["--n0"], cfg["--cohort"], cfg["--every"]
ALPHA, AUXF, AUX_SIDED, AUXU = cfg["--alpha"], cfg["--auxf"], cfg["--aux_sided"], cfg["--auxU"]
AUX_ON, AUX_BMAX = cfg["--aux_on"], cfg["--aux_bmax"]
assert AUX_ON in ("weights", "threshold")
assert AUXF in ("life", "batch", "sat", "cls") and AUX_SIDED in ("one", "two")

import models.TopK_Act as tk  # noqa: E402
import sdm_logging.callback as cb  # noqa: E402
import models.Base_Model as bm  # noqa: E402


def gaba_resp(self, like):
    c = self.neuron_activation_counters
    return torch.clamp(-1 + (2 / self.linear_coef_threshold) * c, -1, 1).type_as(like)


def current_theta(self, like):
    if not hasattr(self, "theta"):
        self.register_buffer("theta", torch.zeros_like(self.neuron_activation_counters))
    if variant == "maturation":
        u = torch.clamp(self.neuron_activation_counters - self.linear_coef_threshold, min=0)
        self.theta = BETA * u / (u + U)
    return self.theta.type_as(like)


def alive_mask(self, like):
    if variant != "neurogenesis":
        return None
    n = like.shape[1]
    if not hasattr(self, "birth_epoch"):
        g = torch.Generator().manual_seed(12345)
        order = torch.randperm(n, generator=g)
        be = torch.zeros(n)
        for j, idx in enumerate(order[N0:].tolist()):
            be[idx] = (1 + j // COHORT) * EVERY
        self.register_buffer("birth_epoch", be.view(1, n))
    return (self.birth_epoch <= self.get_curr_ep()).type_as(like)


def score_and_inhibit(self, a):
    """a = ReLU(sims). Returns (post-activation, gaba response). No side effects."""
    alive = alive_mask(self, a)
    if alive is not None:
        a = a * alive
    theta = current_theta(self, a)
    score = F.relu(a - theta)
    k = self.get_curr_k()
    vals, _ = torch.topk(score, min(k, self.k_max), dim=1, sorted=False)
    inhib = vals.detach().min(dim=1, keepdim=True)[0]
    gr = gaba_resp(self, a)
    out = F.relu(score - gr * inhib)
    if alive is not None:
        out = out * alive
    return out, gr


def forward(self, x, k_dim=1, layer_ind=None):
    assert k_dim == 1 and "GABA_SWITCH" in self.params.k_approach and "MASK" not in self.params.k_approach
    a = F.relu(x)
    out, gr = score_and_inhibit(self, a)
    fired = (out > 0)
    # counters: same rule as upstream (post-inhibition activity, train and eval passes)
    self.neuron_activation_counters += torch.sum(fired, dim=0, keepdim=True)
    if variant == "homeostatic" and self.training:
        r = fired.float().mean(dim=0, keepdim=True)
        target = self.params.k_min / self.k_max
        switched = (gr >= 1).type_as(r)
        self.theta = torch.clamp(self.theta + ETA * (r - target) * switched, -CLIP, CLIP)
    if variant == "aux" and AUXF == "cls" and self.training and torch.is_grad_enabled():
        self._cls_out, self._cls_fired = out, (fired & (gr >= 1))
    elif variant == "aux" and self.training and torch.is_grad_enabled():
        switched = (gr >= 1)
        if AUXF in ("life", "sat"):
            u = torch.clamp(self.neuron_activation_counters - self.linear_coef_threshold, min=0).float()
        else:
            u = (fired & switched).sum(0, keepdim=True).float()
        tot = u.sum()
        g = None
        if AUXF == "sat":  # saturating importance: ~0 for idle neurons, ~1 for any established one
            g = u / (u + AUXU)
        elif tot > 0:
            f = u.shape[1] * u / tot
            g = F.relu(f - 1) if AUX_SIDED == "one" else f - 1
        if g is not None:
            g = g.detach()
            if AUX_ON == "weights":
                self._aux = ALPHA * (g * out.mean(0, keepdim=True)).sum()
                val = float(self._aux)
            else:
                # router-only: the same loss, but its gradient goes to the per-neuron threshold theta only
                # (the Switch loss trains the router, not the experts). d(out_bi)/d(theta_i) = -1 where active,
                # so one SGD step at the run's lr is theta_i += lr * alpha * g_i * (wins_i / B).
                with torch.no_grad():
                    wins = fired.float().mean(0, keepdim=True)
                    self.theta = torch.clamp(self.theta + self.params.lr * ALPHA * g * wins, 0, AUX_BMAX)
                val = float(ALPHA * (g * out.detach().mean(0, keepdim=True)).sum())
            self._aux_log = (self._aux_log[0] + val, self._aux_log[1] + 1) if hasattr(self, "_aux_log") else (val, 1)
    return out


@torch.no_grad()
def readonly_forward(model, x):
    p = model.params
    m = model.sdm_module
    x = x.flatten(start_dim=1)
    if p.all_positive_weights:
        x = F.relu(x)
    if p.norm_addresses:
        x = x / torch.norm(x, dim=1, keepdim=True)
    sims = m.fc1(x)
    post, _ = score_and_inhibit(m.top_k, F.relu(sims))
    return sims, post, m.purkinje_layer(post)


tk.Top_K.forward = forward


class TargetOnlyGrad(torch.autograd.Function):
    """Identity forward. Backward keeps only the target-class entry of dL/dlogits: for softmax
    cross-entropy that entry is p_y - 1 <= 0 and every other entry is p_j >= 0."""
    @staticmethod
    def forward(ctx, logits):
        return logits.clone()

    @staticmethod
    def backward(ctx, g):
        return g.clamp(max=0)


if variant == "flyout":
    _orig_loss = bm.BaseModel.compute_loss

    def compute_loss(self, logits, labels):
        return _orig_loss(self, TargetOnlyGrad.apply(logits) if torch.is_grad_enabled() else logits, labels)
    bm.BaseModel.compute_loss = compute_loss
if variant == "aux":
    _orig_loss2 = bm.BaseModel.compute_loss

    def compute_loss_aux(self, logits, labels):
        loss = _orig_loss2(self, logits, labels)
        tk_mod = self.sdm_module.top_k
        if AUXF == "cls" and self.training and torch.is_grad_enabled() and getattr(tk_mod, "_cls_out", None) is not None:
            out, fired = tk_mod._cls_out, tk_mod._cls_fired
            tk_mod._cls_out = None
            if not hasattr(tk_mod, "cls_use"):
                tk_mod.register_buffer("cls_use", torch.zeros(self.params.nclasses, out.shape[1]))
            with torch.no_grad():  # lifetime post-switch wins per (class, neuron)
                tk_mod.cls_use.index_add_(0, labels, fired.float())
                other = tk_mod.cls_use.sum(0, keepdim=True) - tk_mod.cls_use[labels]   # [B, N] use by classes != y_b
                g = other / (other + AUXU)
            aux = ALPHA * (g * out).sum(1).mean()
            loss = loss + aux
            v = float(aux)
            tk_mod._aux_log = (tk_mod._aux_log[0] + v, tk_mod._aux_log[1] + 1) if getattr(tk_mod, "_aux_log", None) else (v, 1)
        aux = getattr(tk_mod, "_aux", None)
        if self.training and torch.is_grad_enabled() and aux is not None:
            loss = loss + aux
        tk_mod._aux = None
        return loss
    bm.BaseModel.compute_loss = compute_loss_aux

    # print the mean aux-loss value once per epoch block, so runs can be checked from their logs
    _orig_ep_end = bm.BaseModel.on_train_epoch_end

    def on_train_epoch_end(self, *a):
        tk_mod = self.sdm_module.top_k
        if self.current_epoch % 50 == 0 and getattr(tk_mod, "_aux_log", None):
            s_, n_ = tk_mod._aux_log
            print(f"AUX epoch {self.current_epoch} mean_aux_loss {s_ / max(n_, 1):.5f}", flush=True)
        tk_mod._aux_log = (0.0, 0)
        return _orig_ep_end(self, *a)
    bm.BaseModel.on_train_epoch_end = on_train_epoch_end
import inspect  # noqa: E402
assert list(inspect.signature(cb.readonly_forward).parameters) == ["model", "x"], "logger signature changed"
cb.readonly_forward = readonly_forward

# record the variant next to the run
rid = argv[argv.index("--run_id") + 1] if "--run_id" in argv else None
if rid:
    os.makedirs(os.path.join("runs", rid), exist_ok=True)
    json.dump(dict(variant=variant, beta=BETA, U=U, eta=ETA, clip=CLIP, n0=N0, cohort=COHORT, every=EVERY,
                   alpha=ALPHA, auxf=AUXF, aux_sided=AUX_SIDED, auxU=AUXU, aux_on=AUX_ON, aux_bmax=AUX_BMAX, argv=sys.argv),
              open(os.path.join("runs", rid, "variant.json"), "w"), indent=1)
print("VARIANT", variant, dict(beta=BETA, U=U, eta=ETA, clip=CLIP, n0=N0, cohort=COHORT, every=EVERY,
                              alpha=ALPHA, auxf=AUXF, aux_sided=AUX_SIDED, auxU=AUXU, aux_on=AUX_ON, aux_bmax=AUX_BMAX), flush=True)

sys.argv = argv
runpy.run_path("run_logged.py", run_name="__main__")
