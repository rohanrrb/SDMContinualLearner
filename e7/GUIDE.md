# E7 final results: running file B and adding your method

Thanks for taking half of this. You're running file B (switch loss + neurogenesis) and adding your method to
the same evaluation; Rohan's machine runs file A (SDMLP, maturation, joint-training bound). Since results from
two machines end up in one table, most of what's below is about keeping the numbers comparable. Full protocol
and the pre-registered metrics are in `EXPERIMENTS.md`, section "Final results: k × ρ sweep (E7)".

## 1. The evaluation

Split CIFAR-10 (5 tasks × 2 classes, class-incremental, one 10-way head) on frozen ConvMixer embeddings;
SDMLP with 1,000 neurons and the GABA switch, no pre-training, SGD lr 0.05, batch 128, 2,000 epochs per task,
seed 0. Grid: k ∈ {1, 10, 25} × ρ ∈ {0, 0.01, 0.2}, each on 5 task orderings (ordinal + random 3, 15, 27, 97).
We report mean ± sd over orderings and compare each method with SDMLP paired by ordering.

- **ρ** is how late the GABA switch happens, as a fraction of task 1 (explained below).
- **`--no_val`.** Upstream's per-epoch validation pass runs test images through the training forward, which
  increments the GABA counters, so test data would nudge the switch and any counter-based method. Instead,
  accuracy comes from the logger's read-only evaluation (the task-end matrix, plus `--eval_every 50` curves).
- **Metrics** come from `analysis/e7_results.py`: final accuracy A, forgetting F, plasticity, BWT, dead / died /
  near-dead neurons, Gini of usage, and read-k = 10·k as a secondary number.

### What ρ is

**The GABA switch.** SDMLP doesn't start as top-k. Each neuron i has a counter C_i of how many inputs it has
fired on (output > 0), and a coefficient

  λ_i = clip(−1 + 2·C_i / s, −1, 1),   output_i = ReLU(a_i − λ_i · a_(k+1))

where a_(k+1) is the (k+1)-th largest pre-activation for that input. So:
- λ = −1 at the start: the (k+1)-th value is *added*, every neuron fires on every input (dense, "excitatory").
- λ = 0 when C_i = s/2: plain ReLU.
- λ = 1 when C_i = s: the (k+1)-th value is subtracted, so only the top k stay positive (top-k, "inhibitory").

While dense, every neuron fires on every image, so C_i is just the number of images seen. **s** (the
`--gaba_T` flag, `num_binary_activations_for_gaba_switch`) therefore sets how many images the network sees
densely before top-k kicks in. In the paper it's 250k with pre-training (the repo uses 500k) and 5M without.

**Why ρ instead of s.** s is a raw count, so what it means depends on epochs per task and images per epoch
(and on whether the validation pass also counts). ρ puts it in units of task 1:

  ρ = s / (images the counters see during task 1)

In E7 that's 10,000 training images × 2,000 epochs = 20M, so **s = ρ × 20M**. A neuron that kept firing on
every image would be fully switched ρ of the way through task 1 (and at plain ReLU at ρ/2). In practice
neurons fire less once λ > 0, so ρ is a lower bound on when the switch finishes; some neurons are still not
fully switched at the end of task 1. ρ also doesn't depend on k during the dense phase, which keeps the k and
ρ axes separate.

**The three values:**

| ρ | s (`--gaba_T`) | what it means | what we've seen with SDMLP |
|---|---|---|---|
| 0 | 1 | no switch: each neuron is top-k after its first firing, so only the very first batch is dense | never run before E7; tests whether the switch matters at all |
| 0.01 | 200,000 | top-k after ~1% of task 1 (~20 epochs) | ≈ the paper's 250k; the good, early regime |
| 0.2 | 4,000,000 | dense for the first ~20% of task 1 (~400 epochs) | the bad regime: at k = 10 SDMLP drops to ~0.3 (the paper's no-pretrain s = 5M is ρ ≈ 0.21 here) |

Why late switches hurt (at k = 10): while dense, every neuron trains on task 1, so by the switch nearly all
addresses sit on task-1 classes and later tasks have to overwrite them. In an earlier full-length sweep,
accuracy fell from ρ 0.01 to a valley at ρ 0.1–0.25, then recovered at very late switches (ρ 0.8). E7 uses
0, 0.01 and 0.2: no switch, the paper's regime, and the failure case.

**On the tuning split** (9,000 training images per task) the same ρ gives s = ρ × 18M, so ρ 0.01 → `--gaba_T 180000`.

## 2. Setup (about 15 minutes)

1. Code: `git clone -b plasticity-experiments https://github.com/rohanrrb/SDMContinualLearner.git`.
   Data (not in git): download `e7_data.tar.gz` from the `e7-data` release (https://github.com/rohanrrb/SDMContinualLearner/releases/download/e7-data/e7_data.tar.gz) and unpack it in the repo root; it creates `data/ConvMixerEmbeddings/CIFAR10`
   and the seven `data/splits/ConvMixerEmbeddings/CIFAR10*` folders E7 uses.
   Env: `uv venv -p 3.9 .venv && uv pip install --python .venv/bin/python -r requirements.lock.txt`.
2. `.venv/bin/python scripts/env_lock.py` should say `env lock OK, lock sha256 403521dd23f91720`. It checks
   package versions and hashes of the shared code and data, so we know both machines run the same thing.
   If something's off, it's usually a package version; ping Rohan if it isn't obvious.
3. `.venv/bin/python scripts/golden_check.py` (about a minute) trains four tiny jobs and compares them with
   Rohan's machine. `PASS (exact)` means the machines are interchangeable. `PASS (close)` (likely on non-Apple
   hardware) is probably fine but worth a message before running.

Every job re-runs the env check before it starts, so a stray edit to shared code shows up as `ENVLOCK-FAIL`
in the queue output rather than as a silently different result.

## 3. Running file B

```bash
caffeinate -i scripts/queue.sh <P> scripts/ks_jobs_B.txt > runs/queue_B.out 2>&1 &
```
- P = performance cores − 1 (one thread per job). 90 runs at about 0.8–1.1 h each: about 6 h with P = 14.
- The queue skips finished runs, so restarting it is safe. If a run crashes, delete `runs/<id>/` and
  `runs/<id>.log`, remove the id from `scripts/ks_jobs_B.txt.started`, and restart the queue.
- Quick sanity check after ~15 min, in any run's first `"type": "epoch"` line of `metrics.jsonl`:
  `gaba_response_mean` should be −1 + 2 × 10,000 / s (−0.9 at ρ 0.01, −0.995 at ρ 0.2, 1.0 at ρ 0); that
  confirms only training images reach the counters. `"type": "eval"` lines should appear every 50 epochs.

## 4. Adding your method

The idea is that only the method differs between rows of the table. In practice:

- **Write it as a new runner**, e.g. `run_<name>.py`, in the style of `run_variant.py` (patch `Top_K.forward`,
  and `readonly_forward` if inference changes, then hand off to `run_logged.py`). The shared files are in the
  lock, so if you need a hook that doesn't exist, tell Rohan and he'll add it and re-lock.
- **Make the job file with** `scripts/make_ks_jobs.py --add <name> "run_<name>.py <your knobs>"`; it fills in
  seed, k, s, orderings and the logging flags exactly as for the other methods (→ `scripts/ks_jobs_C.txt`).
- **Keep per-neuron state in `register_buffer`s** on the Top-K module so it's saved in the checkpoints.
- **If inference differs from plain SDMLP**, the scorer needs to know how to reproduce it: add
  `analysis/e7_scorers/<name>.py` with `post_acts(ck, k, s, X)`. The scorer re-scores every final checkpoint
  and checks it matches the logged accuracy, so you'll know immediately if it's right.
- **Random draws inside the method** should use their own seeded `torch.Generator`; the global RNG drives
  minibatch order, and sharing it would make the paired comparison with SDMLP noisier.
- **Knobs that are absolute counts** probably want to scale with k (maturation uses U = 10⁶ · k/10).
- **Tuning**: on the tuning split (`--split_subdir CIFAR10_tune --no_val`, k = 10, `--gaba_T 180000`, scored
  by `overall_acc_seen` at task 4 on held-out training images). For reference, the switch loss got about 16
  tuning runs there; maturation and neurogenesis used defaults. Worth noting your budget next to the result.
- **A few protocol constraints** worth keeping in mind while designing: no task ids or schedules tied to the
  2,000-epoch task length (class-incremental, no task labels), and the logger's sanity checks expect that only
  neurons active in a batch get gradient and that idle neurons don't move. If your method needs either to be
  different, that's a real design point; let's talk about it rather than work around the check.
- It'd be great to add a short section to `EXPERIMENTS.md` before the big run: what it does, the knobs and
  how you picked them, and what you expect it to do across k and ρ.

## 5. If your agent asks...

- *Env lock or golden check fails*: usually environment drift; fix that rather than rewriting the lock
  (rewriting it would make the check meaningless for both machines). Ask Rohan if unclear.
- *A sanity assertion fires for your method*: that's informative about the method; worth a conversation.
- *Edit a shared file to fit the method in*: prefer a new file or a hook from Rohan, so B and A stay identical.
- *Shorter runs / fewer orderings to save time*: fine for tuning and smoke tests, not for the E7 runs.
- *Scorer rejects a run*: add or fix `analysis/e7_scorers/<name>.py`.

## 6. Timing and sending results back

- File B ≈ 6 h at P = 14; your method's 45 runs ≈ 3 h more if it costs about the same as SDMLP. You can run
  them after B, or Rohan can run them after A.
- `rsync` back the `runs/e7_*` directories with their `.log` and `.envcheck` files (about 11 MB per run),
  `runs/queue_*.out`, the golden-check output, your runner, scorer plugin and tuning notes. The final table
  gets built on one machine with `analysis/e7_results.py`.
