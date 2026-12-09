# NGA-4-no_breadth ("4c"): how it works

This describes exactly one configuration — `NGA-4-no_breadth`, nicknamed **"4c"** in this repo's
run names (`nga4c_nobreadth_*`) — which is what `scripts/nga4c_k_rho_queue.txt` and the earlier
`scripts/c0k_sweep_queue.txt` actually run. "4c" is "full NGA (`NGA-4`) with one piece switched
back off": every mechanism below is present and active *except* adaptive breadth, which is pinned
to a constant instead. Source: `NGA/layer.py`, `NGA/commitment.py`, `NGA/novelty.py`,
`NGA/recruitment.py`, `NGA/breadth.py`, `NGA/gates.py`, `NGA/plasticity.py`, `NGA/state.py`,
`NGA/config.py`.

## The one-paragraph idea

Vanilla SDMLP picks a fixed number of neurons to fire per example (top-k) and, at one single
pre-set moment during training (the "GABA switch"), flips from a generous, exploratory firing
rule to a strict, winner-take-all one — for every neuron, every example, forever after that one
moment. NGA replaces that single global switch with a **continuous, per-neuron memory of how much
each neuron has already fired** ("commitment"), and uses it two ways, every single batch, for
every neuron individually: (1) nudge each example's scores so it's more likely to recruit neurons
that *haven't* fired much yet, especially when the example looks unlike anything seen before
("novel"), and (2) shrink the gradient update to neurons that *have* fired a lot, so already-formed
associations stop getting overwritten by new tasks. Neither mechanism ever looks at a task
boundary, a label, or test data — only at each neuron's own firing history.

## Cast of variables (shapes, in order of appearance)

| symbol | shape | meaning |
|---|---|---|
| `x` | `[B, N]` | raw similarity scores from the address-matching layer (`fc1`), B=batch size, N=1000 neurons |
| `s` | `[B, N]` | `relu(x)` — never-negative similarity scores |
| `c_raw` | `[1, N]` | raw per-neuron commitment signal (for 4c: lifetime fire-count) |
| `c_hat` | `[1, N]` | `c_raw` squashed to `[0, 1]` — "how committed is neuron i, on a 0-1 scale" |
| `nu_raw` | `[B]` | raw per-example novelty signal (one number per example in the batch) |
| `nu` | `[B]` | `nu_raw` squashed to `[0, 1]` — "how novel does this example look, 0-1" |
| `s_adj` | `[B, N]` | similarity scores after the recruitment nudge |
| `b` | `[B]` | assembly breadth — how many neurons are allowed to fire for this example (constant = k for 4c) |
| `h` | `[B, N]` | final post-gate output — zero everywhere except the ~`b` neurons that fired |

## The forward pass, step by step

This runs on *every* forward pass — training and evaluation alike. Code: `NGA/layer.py`'s
patched `Top_K.forward`.

**Step 0 — similarity.** `s = relu(x)`. Same as vanilla SDMLP: how well does this example's
embedding match each of the 1000 neurons' learned "addresses" (`fc1` rows)?

**Step 1 — read commitment** (`NGA/commitment.py: read` → `normalize`).
For 4c, `commitment_kind="activation_count"`, so:
```
c_raw = neuron_activation_counters      # [1,N], a running total: how many times has
                                         # each neuron fired, summed over every training
                                         # batch so far this run (never reset)
```
This is the exact same buffer vanilla SDMLP's GABA switch uses — NGA doesn't add a new counter,
it just reads the existing one continuously instead of comparing it to one fixed threshold.
Then it's squashed into `[0,1]` by the **saturating** normalizer (4c's default):
```
c_hat_i = c_raw_i / (c_raw_i + c0)
```
`c0` is the half-saturation point: a neuron with exactly `c0` lifetime fires has `c_hat = 0.5`.
This is the knob the k×ρ sweep calls "ρ" (`--nga_commitment_c0`, computed as `ρ × 20,000,000`).
Small `c0` → neurons saturate (`c_hat → 1`) almost immediately after a handful of fires, so
recruitment/plasticity kick in fast. Large `c0` → it takes a lot of firing before a neuron is
treated as "committed."

**Step 2 — read novelty** (`NGA/novelty.py: compute_raw` → `calibrate`).
4c uses `novelty_kind="max_sim"`:
```
nu_raw_b = 1 - max_i(s_b,i)    # how badly does the BEST-matching neuron match this example?
```
High `nu_raw` = even this example's best-fitting neuron is a mediocre fit = "novel." Then it's
calibrated by `running_meanvar` (4c's default) against a running mean/variance of *past* novelty
scores (read **before** this batch updates them — causal, no leakage within a batch):
```
nu_b = sigmoid( (nu_raw_b - running_mean) / sqrt(running_var + eps) )
```
So "novel" is relative to what this run has typically seen so far, not an absolute scale. During
training only, the running mean/var are then nudged toward this batch's own mean/var by an EMA
with rate `novelty_ema_rate` (default 0.01) — eval passes read but never update these stats.

**Step 3 — recruitment** (`NGA/recruitment.py: recruit`). 4c uses `recruitment_mode="additive"`:
```
s_adj_b,i = s_b,i + λ · nu_b · (1 - c_hat_i)         # λ = recruitment_lambda, default 0.5
```
This is the whole trick in one line: a neuron gets a bonus added to its score for this example
in proportion to **both** (a) how novel the example is (`nu_b`, scalar per example) **and**
(b) how uncommitted that neuron still is (`1 - c_hat_i`, per neuron). A familiar example barely
nudges anything (`nu_b ≈ 0`). A novel example mostly boosts *fresh* neurons (`c_hat_i ≈ 0` →
boost ≈ `λ·nu_b`) and barely touches already-committed ones (`c_hat_i ≈ 1` → boost ≈ 0).

**Step 4 — breadth** (`NGA/breadth.py: breadth`). This is the one piece 4c turns **off** relative
to full `NGA-4`. 4c uses `breadth_mode="fixed"`:
```
b_b = k_fixed                      # same constant for every example, every batch, clamped to
                                    # [breadth_min, breadth_max] -- harmless here since
                                    # breadth_min is set equal to k_fixed too (see "k, synced")
```
Contrast with what full `NGA-4` does instead (`breadth_mode="linear"`, *not* used by 4c):
`b_b = breadth_min + nu_b · (breadth_max - breadth_min)` — a wider assembly (more neurons allowed
to fire) for novel examples, narrower for familiar ones. **4c's ablation is exactly this: always
let exactly k neurons fire, regardless of how novel the example looks.**

**Step 5 — gate** (`NGA/gates.py: gate`). 4c uses `gate_kind="adaptive_topk"`:
```
inhib_b = (b_b + 1)-th largest value of s_adj_b,·      # computed under no_grad, like vanilla
                                                        # SDMLP's own top-k inhibition threshold
h_b,i = relu( s_adj_b,i - inhib_b )
```
Only the top-`b` entries of `s_adj` survive (become nonzero); everything else is zeroed. Because
`inhib` is detached, gradients flow straight through unchanged to whichever neurons survive, and
zero to the rest — the same straight-through convention every top-k method in this repo already
trains with. `fired = (h > 0)` is this batch's literal win/loss mask.

**Step 6 — plasticity scale** (`NGA/plasticity.py: plasticity_scale`), computed every forward pass
but only *used* during the backward pass. 4c uses `plasticity_mode="linear"`:
```
plasticity_i = p_min + (1 - p_min) · (1 - c_hat_i)     # p_min = plasticity_p_min, default 0.1
```
A fresh neuron (`c_hat_i ≈ 0`) gets `plasticity_i ≈ 1` (full-strength learning). A fully
committed neuron (`c_hat_i ≈ 1`) gets `plasticity_i ≈ p_min = 0.1` (learning shrunk to 10%
strength) — this is the "protect what's already been learned" half of NGA.

**Step 7 — output.** `h` feeds into the same `purkinje_layer` (linear, 1000→10) every other
method here uses: `logits = purkinje_layer(h)`. Loss is plain cross-entropy — NGA never touches
the loss function itself (unlike `run_variant.py --variant aux`'s switch-loss, a different
method entirely).

## Train-only bookkeeping (steps that never run during evaluation)

Everything above runs identically whether `self.training` is `True` or `False`. These run
**only** when `self.training` is `True` — this is NGA's no-leakage guarantee: an eval/validation
pass reads the current commitment/novelty state to produce a prediction, but never changes it.

1. **Counter update**, inside the same forward call: `neuron_activation_counters += sum_batch(fired)`.
   For 4c (`commitment_kind="activation_count"`), this *is* the entire commitment update — it
   happens synchronously, inside `forward()`, not later.
2. **Stash for later**: this batch's `(fired, s, h)` are stored (detached) for step 3 below.
3. **Plasticity hooks fire during backward**, registered once on `fc1.weight` and
   `purkinje_layer.weight` (`NGA/plasticity.py: install_plasticity_hooks`). They run *before*
   gradient clipping and the optimizer step, multiplying each neuron's incoming gradient
   (`fc1.weight`'s rows) and outgoing gradient (`purkinje_layer.weight`'s columns) by that
   neuron's `plasticity_i` from step 6 above. This is why clipping/momentum act on the
   *already-scaled* gradient, so the intended per-neuron damping actually survives to the weights.
4. **Post-optimizer-step commitment update** (`BaseModel.training_step` patch, runs right after
   `opt.step()`): updates the *other* commitment measures (`gate_mass`, `ema_activity`,
   `weighted_activity`, `grad_importance`) from the batch stashed in step 2. **None of these
   matter for 4c** — they exist for the other `commitment_kind` options NGA supports but 4c
   doesn't use; 4c's only commitment signal (`activation_count`) was already updated in step 1.

## What "k" actually controls (and a subtlety worth knowing)

`run_nga.py` syncs `--k` (the same flag every other method in this repo uses) into **both**
`k_fixed` and `breadth_min` — unless either is explicitly overridden with `--nga_k_fixed` /
`--nga_breadth_min`. This matters because `breadth_mode="fixed"` computes
`b = clamp(k_fixed, breadth_min, breadth_max)`: if `breadth_min` weren't also synced to `k`, a
sweep's `k=1` run would get silently clamped up to `breadth_min`'s unsynced default of 10. Since
both are synced together, `b` really is exactly `k` for every `k` this sweep uses (1, 10, 25).

## 4c's full configuration (every switch, and what it's set to)

| switch | 4c's setting | what it would be instead |
|---|---|---|
| `gaba_mode` | `off` (pure NGA path) | `compatible` = reuse the exact upstream fixed GABA-ramp subtraction on `s_adj`, isolating recruitment's effect alone — not used here |
| `novelty_kind` | `max_sim` | `topm_mean`, `constant`, `shuffled` (control) |
| `novelty_calibration` | `running_meanvar` | `none`, `fixed_threshold`, `running_quantile` |
| `commitment_kind` | `activation_count` | `gate_mass`, `ema_activity`, `grad_importance`, `weighted_activity` |
| `commitment_normalizer` | `saturating` (`c/(c+c0)`) | `exponential`, `relative_max` |
| `commitment_c0` | **swept**: 200000 (ρ=0.01), 4000000 (ρ=0.2); ρ=0 → `c0=1` currently **fails validation** (see EXPERIMENTS.md bug note — needs `c0=100`, the lowest value the config's own range check allows, or `--nga_allow_scale_mismatch`) | — |
| `recruitment_mode` | `additive` | `disabled`, `commitment_only`, `multiplicative`, `threshold` |
| `recruitment_lambda` | `0.5` (default, not swept) | — |
| `breadth_mode` | **`fixed`** ← this is the "no_breadth" ablation | `linear` (what full `NGA-4` uses instead), `sigmoid`, `threshold`, `shuffled` (control) |
| `k_fixed` / `breadth_min` | **swept**: 1, 10, 25 (synced from `--k`) | — |
| `gate_kind` | `adaptive_topk` | `sparsemax`, `entmax` |
| `plasticity_scope` | `both` (input rows + output columns) | `disabled`, `input`, `output` |
| `plasticity_mode` | `linear` | `inverse`, `exponential` |
| `plasticity_p_min` | `0.1` (default, not swept) | — |

## Information flow, start to finish

```
x (fc1 output)
  │
  ▼
s = relu(x) ───────────────────────────────┐
  │                                        │ (feeds gate as "raw", step 5)
  ▼                                        │
c_raw = neuron_activation_counters         │
  ▼ (saturating normalize)                 │
c_hat ──────────────┐                      │
  │                 │ (feeds plasticity,   │
  ▼                 │  step 6)             │
nu_raw = f(s) ◄──────┘                     │
  ▼ (sigmoid-calibrate vs running stats)   │
nu                                         │
  ▼                                        │
s_adj = s + λ·nu·(1 - c_hat)  ◄── recruitment, uses nu AND c_hat
  ▼                                        │
b = k_fixed (constant; breadth OFF in 4c)  │
  ▼                                        │
h = relu(s_adj - inhib(s_adj, b)) ◄─────── s (as "raw", for completeness; unused by adaptive_topk)
  │
  ├──[train only]→ neuron_activation_counters += sum(h>0)   (feeds next batch's c_raw)
  ├──[train only]→ plasticity_i = p_min + (1-p_min)(1-c_hat) → scales fc1/purkinje_layer
  │                 gradients during backward, before clip/opt.step()
  ▼
logits = purkinje_layer(h)  →  cross-entropy loss (train only)
```

The only state that persists *across* batches is `neuron_activation_counters` (what commitment
reads) and the novelty running mean/var (what novelty calibration reads) — both updated causally
(read before this batch's update is applied), and both blind to task identity, labels, and test
data by construction: nothing in this pipeline ever branches on which task an example came from.
